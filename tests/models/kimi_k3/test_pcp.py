# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi hybrid attention over two prefill context ranks."""

import pytest
import torch

from tests.utils import multi_gpu_test
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.attention.mla_attention import (
    build_mla_chunked_context_metadata,
)
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.models.kimi_k3.nvidia.kda import (
    _head_weight_loader,
    _KimiGDNMergedColumnParallelLinear,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.pcp_manager import PCPManager


def _check_kda_shards(rank, device):
    sizes = [16] * 4 + [4, 4]
    layer = _KimiGDNMergedColumnParallelLinear(
        16,
        sizes,
        replicated_shard_id=4,
        tp_size=2,
        tp_rank=rank,
        padding_size=10,
        bias=False,
    )
    proj = RowParallelLinear(
        16, 16, tp_size=2, tp_rank=rank, bias=False, reduce_results=False
    )
    weights = [
        torch.arange(n * 16, dtype=torch.float32).view(n, 16) + i * 1000
        for i, n in enumerate(sizes)
    ]
    for i, w in enumerate(weights):
        layer.weight.weight_loader(layer.weight, w, i)
    expected = torch.cat(
        [w if i == 4 else w.chunk(2)[rank] for i, w in enumerate(weights)]
    )
    torch.testing.assert_close(layer.weight[: len(expected)], expected)
    proj.weight.weight_loader(proj.weight, weights[0])
    torch.testing.assert_close(proj.weight, weights[0].chunk(2, dim=1)[rank])
    proj.to(device)
    proj.quant_method.process_weights_after_loading(proj)
    heads = torch.arange(4, dtype=torch.float32)
    for weight in (heads, heads.view(1, 1, 4, 1)):
        local = torch.empty(2)
        _head_weight_loader(rank)(local, weight)
        torch.testing.assert_close(local, heads.chunk(2)[rank])

    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=rank,
        device=device,
        shard_decode_requests=True,
        max_num_reqs=4,
        max_num_tokens=32,
    )
    buffers = InputBuffers(4, 32, device)
    for n, r, prefill in [(7, 1, True), (17, 2, True), (3, 3, False), (1, 1, False)]:
        batch = InputBatch.make_dummy(
            r, n, buffers, is_padding=False, is_prefill=prefill
        )
        batch.input_ids.copy_(torch.arange(n, device=device))
        desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=n, num_reqs=r
        )
        local_batch = manager.partition_batch(batch, desc)
        layout = local_batch.pcp.token_layout
        ordered = layout.gather(local_batch.input_ids.float().view(-1, 1))
        torch.testing.assert_close(ordered.flatten(), batch.input_ids.float())
        # Project disjoint head shards and compare with a full projection.
        features = torch.arange(16, device=device)
        hidden = ordered * 16 + features
        partial = proj(hidden.chunk(2, dim=1)[rank].contiguous())[0]
        actual = layout.reduce_scatter(partial)
        count = local_batch.num_tokens
        full = local_batch.input_ids[:count, None].float() * 16 + features
        torch.testing.assert_close(actual[:count], full @ weights[0].to(device).T)


def _check_packed_slots(rank, config, device):
    from vllm.models.kimi_k3.common.dsa_cache import KimiK3IndexerMetadataBuilder
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    BLOCK = 64
    ENTRY = 128 + 4
    builder = KimiK3IndexerMetadataBuilder(
        MLAAttentionSpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=ENTRY,
            dtype=torch.uint8,
        ),
        ["indexer"],
        config,
        device,
        block_table_width=2,
    )

    # Rank 0 straddles a page boundary. Rank 1 has one writable token
    # followed by a masked token, then participates again with no tokens.
    for idle_rank in (False, True):
        token_counts = [3, 0 if idle_rank else 2]
        seq_lens = [65, 0 if idle_rank else 72]
        rank_one_slot = -1 if idle_rank else 103
        starts = torch.tensor([0, token_counts[rank]], dtype=torch.int32)
        lengths = torch.tensor([seq_lens[rank]], dtype=torch.int32)
        metadata = builder.build(
            0,
            CommonAttentionMetadata(
                query_start_loc=starts.to(device),
                query_start_loc_cpu=starts,
                seq_lens=lengths.to(device),
                seq_lens_cpu_upper_bound=lengths,
                num_reqs=1,
                num_actual_tokens=token_counts[rank],
                max_query_len=token_counts[rank],
                max_seq_len=max(seq_lens),
                block_table_tensor=torch.tensor(
                    [[5, 7]], dtype=torch.int32, device=device
                ),
                slot_mapping=torch.tensor(
                    [100, 101, 102, rank_one_slot, -1, -1],
                    dtype=torch.int64,
                    device=device,
                ),
                causal=True,
                pcp_partitioned=True,
            ),
        )
        expected = torch.tensor(
            [
                5 * BLOCK + 62,
                5 * BLOCK + 63,
                7 * BLOCK,
                -1 if idle_rank else 7 * BLOCK + 6,
                -1,
                -1,
            ],
            dtype=torch.int64,
            device=device,
        )
        torch.testing.assert_close(metadata.slot_mapping, expected)


def _run_pcp(rank: int, rendezvous: str, packed: bool):
    backend = current_platform.dist_backend
    device = torch.device("cpu")
    if current_platform.is_cuda():
        device = torch.device("cuda", rank)
        torch.accelerator.set_device_index(device)
    if packed:
        from tests.v1.attention.utils import create_vllm_config

        config = create_vllm_config(block_size=64)
    else:
        config = VllmConfig()
    config.parallel_config.prefill_context_parallel_size = 2
    with torch.no_grad(), set_current_vllm_config(config):
        init_distributed_environment(2, rank, rendezvous, rank, backend)
        initialize_model_parallel(
            prefill_context_model_parallel_size=2, backend=backend
        )
        try:
            if packed:
                _check_packed_slots(rank, config, device)
            else:
                _check_kda_shards(rank, device)
        finally:
            destroy_model_parallel()
            torch.distributed.destroy_process_group()


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.parametrize("packed", [False, True], ids=["kda", "packed_slots"])
def test_pcp_with_idle_rank(tmp_path, packed):
    cpu_kda = current_platform.is_cpu() and not packed
    if not cpu_kda and not (
        current_platform.is_cuda() and current_platform.device_count() >= 2
    ):
        pytest.skip("Two NVIDIA GPUs required for packed slots or NCCL")
    torch.multiprocessing.spawn(
        _run_pcp, args=((tmp_path / "rdzv").as_uri(), packed), nprocs=2
    )


def _capture_routed_output(model):
    moe = model.language_model.model.layers[1].block_sparse_moe
    # Equal projection halves and no shared contribution expose a dropped shard.
    with torch.no_grad():
        moe.shared_experts.down_proj.weight.zero_()
        left, right = moe.routed_expert_up_proj.weight.chunk(2, dim=0)
        right.copy_(left)
    model.register_buffer("routed_output", None, persistent=False)

    def capture(module, inputs, output):
        model.routed_output = output.detach().clone()

    moe.register_forward_hook(capture)


def _check_routed_output(model):
    left, right = model.routed_output.chunk(2, dim=-1)
    return left.abs().amax().item(), (left - right).abs().amax().item()


def _pcp_runner(vllm_runner, max_model_len=4096, **kwargs):
    return vllm_runner(
        "vllm/Kimi-K3-8L-dummy",
        hf_overrides={"text_config": {"num_experts": 32}},
        trust_remote_code=True,
        language_model_only=True,
        load_format="dummy",
        prefill_context_parallel_size=2,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_model_len=max_model_len,
        max_num_batched_tokens=2048,
        max_num_seqs=2,
        kernel_config={"enable_flashinfer_autotune": False, "enable_jit_warmup": False},
        **kwargs,
    )


@multi_gpu_test(num_gpus=2)
def test_pcp_prefill_projects_all_moe_columns(vllm_runner, enable_pickle):
    with _pcp_runner(vllm_runner) as runner:
        runner.llm.apply_model(_capture_routed_output)
        runner.generate_greedy([list(range(1000, 3048))], max_tokens=1)
        for signal, error in runner.llm.apply_model(_check_routed_output):
            assert signal > 0
            assert error == 0


def _record_mla_rows(model):
    mla = model.language_model.model.layers[3].self_attn
    model.projected_rows = []

    def record(module, inputs):
        model.projected_rows.append(inputs[0].shape[0])

    mla.kv_b_proj.register_forward_pre_hook(record)


def _last_mla_rows(model):
    return model.projected_rows[-1]


@multi_gpu_test(num_gpus=2)
def test_pcp_projects_shared_mla_history_once(vllm_runner, enable_pickle):
    with _pcp_runner(
        vllm_runner, attention_config={"mla_prefill_backend": "FLASH_ATTN"}
    ) as runner:
        runner.llm.apply_model(_record_mla_rows)
        runner.generate_greedy([list(range(1000, 4072))], max_tokens=1)
        # The second step splits 1024 tokens into four 256-token chunks.
        # Ranks own chunks (0, 3) and (1, 2) after a 2048-token prefix.
        assert sorted(runner.llm.apply_model(_last_mla_rows)) == [2560, 2816]

        # A shorter last chunk leaves rank 0 on the original two-row path.
        runner.generate_greedy([list(range(1000, 4071))], max_tokens=1)
        assert sorted(runner.llm.apply_model(_last_mla_rows)) == [2560, 2048 + 2816]


@multi_gpu_test(num_gpus=2)
def test_pcp_reuses_mla_history_across_workspace_chunks(vllm_runner, enable_pickle):
    with _pcp_runner(
        vllm_runner,
        max_model_len=53248,
        attention_config={"mla_prefill_backend": "FLASH_ATTN"},
    ) as runner:
        runner.llm.apply_model(_record_mla_rows)
        # Each 48K history fits the workspace separately, but not packed together.
        prefix = 48 * 1024
        runner.generate_greedy([list(range(1000, 1000 + prefix + 2048))], max_tokens=1)
        assert sorted(runner.llm.apply_model(_last_mla_rows)) == [
            prefix + 1024,
            prefix + 1536,
        ]


@pytest.mark.parametrize("lengths", [(32, 40), (64, 72), (80, 96), (125, 130)])
def test_pcp_projection_preserves_attention_splits(lengths):
    from vllm.models.kimi_k3.nvidia.mla import _pcp_projection_windows

    context = build_mla_chunked_context_metadata(
        context_lens_cpu=torch.tensor(lengths, dtype=torch.int32),
        prefill_query_start_loc_cpu=torch.tensor([0, 4, 8], dtype=torch.int32),
        chunked_prefill_workspace=torch.empty(64, 1),
        chunked_prefill_workspace_size=64,
        block_size=16,
        align_chunk_to_block=True,
        device=torch.device("cpu"),
        dcp_world_size=1,
        dcp_local_block_size=1,
        dcp_virtual_block_size=1,
    )
    assert context is not None
    expected = [[], []]
    for chunk in context.chunks:
        for i, length in enumerate(chunk.seq_lens.tolist()):
            start = int(chunk.starts[i])
            expected[chunk.request_slice.start + i].append((start, start + length))

    actual = [[], []]
    projected = 0
    for start, stop, spans in _pcp_projection_windows(context):
        assert 0 < stop - start <= 64
        projected += stop - start
        for left, row, right in spans:
            assert start <= left < right <= stop
            actual[row].append((left, right))
    assert actual == expected
    assert projected < sum(lengths)
