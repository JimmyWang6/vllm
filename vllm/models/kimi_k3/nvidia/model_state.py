# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3's model runner state: the hybrid (KDA + MLA) state, plus the lifecycle of
the specialized decode when `decode_backend=latency_specialized` selects it."""

from vllm.v1.core.kv_cache_utils import is_mamba_group
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.utils import AttentionGroup


class KimiK3ModelState(MambaHybridModelState):
    """Builds the specialized decode once the weights are loaded and the aux layers
    set, and prepares it for every bound KV cache (the profiling cache, then the
    real one)."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        if hasattr(model, "get_language_model"):
            model = model.get_language_model()
        self.language_model = model
        if model.specialized_decode_config is not None:
            model.build_specialized_decode()
            model.specialized_decode.bind_model_state(self)

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        self.block_tables = block_tables
        self.kda_groups = [
            i
            for i, group in enumerate(kv_cache_config.kv_cache_groups)
            if is_mamba_group(group)
        ]
        decode = self.language_model.specialized_decode
        if decode is not None:
            decode.prepare_kv()

    def preprocess_state(
        self, input_batch, block_tables, kv_cache_config, num_computed_tokens
    ):
        pcp = input_batch.pcp
        if pcp is not None and pcp.global_batch is not None:
            input_batch = pcp.global_batch
        super().preprocess_state(
            input_batch, block_tables, kv_cache_config, num_computed_tokens
        )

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
        pcp = input_batch.pcp
        batch = pcp.global_batch if pcp is not None else None
        if batch is not None:
            # DualChunkSwap can split one request into two local rows. KDA
            # must advance its state once in the original request order.
            attn_groups = attn_groups.copy()
            kda_groups: list[list[AttentionGroup]] = [[] for _ in attn_groups]
            for i in self.kda_groups:
                kda_groups[i], attn_groups[i] = attn_groups[i], []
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
        if batch is not None and any(kda_groups):
            assert pcp is not None and pcp.token_layout is not None
            tables = self.block_tables.gather_block_tables(
                batch.idx_mapping, batch.num_reqs_after_padding
            )
            slots = slot_mappings.index_select(1, pcp.token_layout.restore_idx)
            kda = super().prepare_attn(
                batch, cudagraph_mode, tables, slots, kda_groups, kv_cache_config
            )
            for layer in kda.values():
                layer.pcp_layout = pcp.token_layout
            metadata.update(kda)
        return metadata
