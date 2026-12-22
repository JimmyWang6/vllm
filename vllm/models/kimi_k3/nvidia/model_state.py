# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3's model runner state: the hybrid (KDA + MLA) state, plus the lifecycle of
the specialized decode when `decode_backend=latency_specialized` selects it."""

from array import array
from dataclasses import replace

import torch

from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonMetadata,
    MLACommonPrefillMetadata,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState


class KimiK3ModelState(MambaHybridModelState):
    """Builds the specialized decode once the weights are loaded and the aux layers
    set, and prepares it for every bound KV cache (the profiling cache, then the
    real one)."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        parallel = vllm_config.parallel_config
        self.share_mla_context = (
            self.prefix_caching
            and parallel.prefill_context_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and vllm_config.lora_config is None
            and not envs.VLLM_BATCH_INVARIANT
        )
        self.admitted_blocks: dict[str, tuple[array, ...]] = {}
        if hasattr(model, "get_language_model"):
            model = model.get_language_model()
        self.language_model = model
        if model.specialized_decode_config is not None:
            model.build_specialized_decode()
            model.specialized_decode.bind_model_state(self)

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        decode = self.language_model.specialized_decode
        if decode is not None:
            decode.prepare_kv()

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        if self.share_mla_context and new_req_data.num_computed_tokens:
            self.admitted_blocks[new_req_data.req_id] = new_req_data.packed_block_ids

    def remove_request(self, req_id):
        self.admitted_blocks.pop(req_id, None)
        super().remove_request(req_id)

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        if not self.admitted_blocks:
            return metadata

        # Only admission has complete physical block IDs on the host.
        blocks, self.admitted_blocks = self.admitted_blocks, {}
        ids = input_batch.req_ids
        if (
            for_capture
            or cudagraph_mode == CUDAGraphMode.FULL
            or len(ids) < 2
            or any(r not in blocks for r in ids)
        ):
            return metadata

        for groups in attn_groups:
            for group in groups:
                spec = group.kv_cache_spec
                if (
                    not isinstance(spec, MLAAttentionSpec)
                    or spec.dtype != torch.bfloat16
                ):
                    continue
                # All layers in an attention group use the same metadata.
                meta = metadata.get(group.layer_names[0])
                if (
                    isinstance(meta, MLACommonMetadata)
                    and meta.num_prefills == len(ids)
                    and meta.num_decodes == 0
                    and not meta.pcp_partitioned
                    and meta.shardq is None
                    and meta.prefill is not None
                    and meta.prefill.q_data_type == torch.bfloat16
                    and meta.prefill.prefill_backend is not None
                    and meta.prefill.prefill_backend.get_name() == "FLASH_ATTN"
                ):
                    share_mla_prefix(
                        meta.prefill,
                        [blocks[r][group.kv_cache_group_id] for r in ids],
                        spec.block_size,
                        meta.num_actual_tokens,
                    )
        return metadata


def share_mla_prefix(
    prefill: MLACommonPrefillMetadata,
    block_rows: list[array],
    block_size: int,
    num_tokens: int,
) -> None:
    """Fold identical cached histories into one unmasked FlashAttention row."""
    context = prefill.chunked_context
    if context is None or len(block_rows) < 2 or context.empty_token_slices:
        return
    length = context.context_lens_list[0]
    num_blocks, tail = divmod(length, block_size)
    if (
        not num_blocks
        or tail
        or context.context_lens_list != [length] * len(block_rows)
        or context.chunks[0].max_seq_len != length
    ):
        return

    prefix = block_rows[0][:num_blocks]
    if (
        len(prefix) != num_blocks
        or NULL_BLOCK_ID in prefix
        or any(row[:num_blocks] != prefix for row in block_rows[1:])
    ):
        return

    # The first history fits in chunk zero. Only context attention can
    # flatten queries this way. The causal suffix keeps its request offsets.
    first = context.chunks[0]
    shared = replace(
        first,
        request_slice=slice(0, 1),
        token_slice=slice(0, num_tokens),
        continuation_token_end=num_tokens,
        num_context_tokens=length,
        query_start_loc=prefill.query_start_loc[:: len(block_rows)].contiguous(),
        max_query_len=num_tokens,
        cu_seq_lens=first.cu_seq_lens[:2],
        starts=first.starts[:1],
        max_seq_len=length,
        seq_lens=first.seq_lens[:1],
        token_to_seq=first.token_to_seq[:length],
        num_local_context_tokens=length,
    )
    context.chunks = [shared]
