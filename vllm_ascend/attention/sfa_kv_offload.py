"""SFA backend for sparse KV offload.

The NPU decode path keeps a per-layer hot cache and a shared Host KV pool.
Grouped Lookup publishes a shared miss plan; each layer fills its own KV
through SFA or an optional exact follower Gather. Hidden-state prediction fills
only the next group leader and uses a private ready plan for that leader.
The Prolog writes current KV into the hot cache. Dual prefetch uses separate
Gather and resident-only SFA for every layer. Other NPU C8/C16 paths use sfa_offload;
CPU Lookup keeps fused overlap SFA. Maintain updates shared slot metadata.
Prefill is available only with ``keep_device_kv_cache=True``.
"""

from __future__ import annotations

from typing import Any, NamedTuple, TypeVar

import torch
import torch_npu
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
)
from vllm.utils.math_utils import cdiv

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.sfa_v1 import (
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
    PreprocessType,
    custom_kv_rmsnorm_rope,
)
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    split_decodes_and_prefills,
)
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT,
    FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT,
    OFFLOAD_K_CACHE_NPU_INDEX,
    OFFLOAD_KV_CACHE_TUPLE_LEN,
    OFFLOAD_V_CACHE_NPU_INDEX,
    get_sparse_kv_offload_manager,
)
from vllm_ascend.ops.triton.sparse_offload_plan import legacy_overlap_membership, resident_plan_inputs
from vllm_ascend.utils import enable_dsa_cp

M = TypeVar("M", bound=AscendSFAMetadata)
_FSA_SELECTION_STATUS_ALIGNMENT = 8


class _FusedOverlapDecodeCommonInputs(NamedTuple):
    seq_len_thresholds: torch.Tensor
    current_req_ids: torch.Tensor
    stable_prefix_lens: torch.Tensor
    full_kv_block_table: torch.Tensor
    full_kv_actual_seq: torch.Tensor
    full_q_actual_seq: torch.Tensor


def _fsa_selection_status_stride(topk: int) -> int:
    return (
        (topk + 1 + _FSA_SELECTION_STATUS_ALIGNMENT - 1)
        // _FSA_SELECTION_STATUS_ALIGNMENT
        * _FSA_SELECTION_STATUS_ALIGNMENT
    )


def _check_device_kv_cache_exist() -> None:
    # prefill/mixed handling only exists for single-node PD-colocate debug;
    # a PD-disaggregated decode node never receives prefill batches.
    if not get_ascend_config().sparse_kv_offload_config.keep_device_kv_cache:
        raise RuntimeError(
            "Sparse KV offload received a prefill/mixed batch without "
            "keep_device_kv_cache=True; a PD-disaggregated decode node "
            "only accepts decode requests"
        )


class AscendSFAKVOffloadMetadataBuilder(AscendSFAMetadataBuilder):
    """Fills the offload-specific SFA metadata (decode split + request ids)."""

    def __init__(
        self,
        kv_cache_spec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        metadata_cls: type[AscendSFAMetadata] | None = None,
        supports_dcp_with_varlen: bool = False,
    ):
        super().__init__(
            kv_cache_spec,
            layer_names,
            vllm_config,
            device,
            metadata_cls,
            supports_dcp_with_varlen,
        )
        compilation_config = getattr(vllm_config, "compilation_config", None)
        static_context = getattr(compilation_config, "static_forward_context", {})
        layer = static_context.get(layer_names[0]) if layer_names else None
        self._offload_impl = getattr(layer, "impl", None)
        kv_transfer_config = vllm_config.kv_transfer_config
        self.is_pd_decode_consumer = (
            kv_transfer_config is not None
            and kv_transfer_config.is_kv_consumer
            and not kv_transfer_config.is_kv_producer
        )

    def _populate_offload_metadata(
        self,
        metadata: AscendSFAMetadata,
        common_attn_metadata: AscendCommonAttentionMetadata,
        draft_index: int | None = None,
    ) -> AscendSFAMetadata:
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=self.decode_threshold,
            # The D node has already loaded the prompt KV from P. vLLM still
            # marks the one-token boundary step as prefilling because its
            # computed-token count is N - 1, but SFA must execute it through
            # the decode-offload path. Keep colocated producer/debug behavior
            # unchanged so genuine short prefills still populate the cache.
            treat_short_extends_as_decodes=self.is_pd_decode_consumer,
        )
        metadata.num_decodes = num_decodes
        metadata.num_prefills = num_prefills
        metadata.num_decode_tokens = num_decode_tokens
        metadata.req_ids_tensor = common_attn_metadata.req_ids_tensor
        metadata.token_to_req = common_attn_metadata.token_to_req
        impl = getattr(self, "_offload_impl", None)
        backend = getattr(impl, "lookup_backend", None)
        if (
            backend in ("turbo_lookup", "fused_lookup_update")
            and common_attn_metadata.attn_state in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
            and (
                getattr(impl, "preprocess_type", None) == PreprocessType.PROLOG_V3
                or getattr(impl, "enable_sparse_sfa_c8", False)
            )
        ):
            slots = common_attn_metadata.offload_prolog_slot_mapping
            if slots is None or slots.numel() < metadata.num_input_tokens:
                manager = get_sparse_kv_offload_manager()
                phase = 0 if draft_index is None and getattr(impl, "_is_mtp_layer", False) else draft_index
                if backend == "turbo_lookup":
                    slots = manager.prepare_turbo_host_slots(common_attn_metadata, metadata.num_input_tokens, phase)
                else:
                    # Capture/dummy and nonstandard input paths have no position
                    # update to fuse. Normal decode prepares slots with positions.
                    slots = manager.prepare_fused_positions(
                        common_attn_metadata,
                        common_attn_metadata.positions,
                        common_attn_metadata.positions,
                        metadata.num_input_tokens,
                        phase,
                    )
            metadata.prolog_slot_mapping = slots[: metadata.num_input_tokens] if slots is not None else None
        return metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
        **kwargs: Any,
    ) -> AscendSFAMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)
        return self._populate_offload_metadata(metadata, common_attn_metadata)

    def build_for_drafting(
        self,
        common_attn_metadata: AscendCommonAttentionMetadata,
        draft_index: int,
        **kwargs: Any,
    ) -> AscendSFAMetadata:
        metadata = super().build_for_drafting(
            common_attn_metadata,
            draft_index,
            **kwargs,
        )
        return self._populate_offload_metadata(metadata, common_attn_metadata, draft_index)


class AscendSFAKVOffloadImpl(AscendSFAImpl):
    """SFA implementation that routes main MLA K/V through the CPU pool."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        **kwargs,
    ):
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            **kwargs,
        )
        if enable_dsa_cp():
            raise NotImplementedError("Sparse KV offload currently requires TP without context parallelism")
        if self.enable_sparse_sfa_c8 and (
            self.vllm_config.cache_config.cache_dtype not in ("int8", "fp8")
            or self.c8_k_cache_dtype
            != (torch.int8 if self.vllm_config.cache_config.cache_dtype == "int8" else torch.float8_e4m3fn)
        ):
            raise NotImplementedError("Sparse C8 offload requires matching INT8 or FP8 cache layouts")
        self._current_layer_name: str | None = None
        self._current_attn_metadata: M | None = None
        self._current_num_input_tokens = 0
        self.block_size = self.vllm_config.cache_config.block_size
        offload_cfg = get_ascend_config().sparse_kv_offload_config
        self.lookup_backend = offload_cfg.lookup_backend
        self.offload_attention_backend = offload_cfg.attention_backend
        self.use_gather_sfa = offload_cfg.use_gather_sfa
        if (
            self.offload_attention_backend == "sfa_offload_opt"
            and not self.use_gather_sfa
            and not self.enable_sparse_sfa_c8
        ):
            raise NotImplementedError("sfa_offload_opt requires packed sparse C8 attention")
        if (
            self.offload_attention_backend == "npu_fused_sparse_attention_overlap"
            and not self.use_gather_sfa
            and self.enable_sparse_sfa_c8
        ):
            raise NotImplementedError("Legacy overlap requires FP16/BF16 KV")
        self.supports_returned_output = (
            self.lookup_backend in ("turbo_lookup", "fused_lookup_update") and self.qk_rope_head_dim > 0
        )
        self.enable_hidden_state_prefetch = offload_cfg.enable_prefetch_with_hidden_states
        self.lru_resident_capacity = offload_cfg.topk_buffer_size
        self.sfa_sparse_topk = offload_cfg.topk

        if self.lru_resident_capacity % self.block_size != 0:
            raise ValueError(
                "sparse_kv_offload_config.topk_buffer_size must be divisible by "
                f"block_size ({self.block_size}); got {self.lru_resident_capacity}"
            )
        decode_width = 1
        if self.vllm_config.speculative_config is not None:
            decode_width += self.vllm_config.speculative_config.num_speculative_tokens
        self.max_num_topk_rows = min(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            self.vllm_config.scheduler_config.max_num_seqs * decode_width,
        )
        self.selection_kv_block_table: torch.Tensor | None = None
        self.selection_kv_block_status: torch.Tensor | None = None
        self.selection_membership_map: torch.Tensor | None = None
        self.fused_overlap_last_req_ids: torch.Tensor | None = None
        self._fused_overlap_selection_capacity: tuple[int, int, int, int] | None = None

    def _compose_sfa_kv_cache(self, kv_cache):
        # Only device tensors from the manager's six-tensor registration are
        # attention inputs. Preserve the base class's indexer composition.
        if (
            kv_cache is not None
            and len(kv_cache) == OFFLOAD_KV_CACHE_TUPLE_LEN
            and self.runtime_has_indexer
            and self.qk_rope_head_dim != 0
        ):
            kv_cache = (
                (kv_cache[OFFLOAD_K_CACHE_NPU_INDEX],)
                if self.enable_sparse_sfa_c8
                else (kv_cache[OFFLOAD_K_CACHE_NPU_INDEX], kv_cache[OFFLOAD_V_CACHE_NPU_INDEX])
            )
        return super()._compose_sfa_kv_cache(kv_cache)

    def _resolve_preprocess_type(self, act_dtype: torch.dtype) -> PreprocessType:
        if self.lookup_backend in ("turbo_lookup", "fused_lookup_update"):
            # Reuse the base class's quantization checks and weight preparation.
            if super()._fused_preprocess_type() == PreprocessType.PROLOG_V3:
                return super()._resolve_preprocess_type(act_dtype)
        return PreprocessType.NATIVE

    def _get_sfa_kv_slot_mapping(self, attn_metadata):
        if self.preprocess_type == PreprocessType.PROLOG_V3 and self._is_decode_only(attn_metadata):
            return get_sparse_kv_offload_manager().get_npu_prolog_slots(attn_metadata, self._current_num_input_tokens)
        return super()._get_sfa_kv_slot_mapping(attn_metadata)

    def _sfa_preprocess_prolog_v3(self, hidden_states, kv_cache, cos, sin, slot_mapping):
        manager = get_sparse_kv_offload_manager()
        metadata = self._current_attn_metadata
        layer_name = self._offload_layer_name()
        if self._is_decode_only(metadata):
            # The parent has joined the connector's per-layer load fence.
            manager.prepare_npu_tail_pages(layer_name, metadata)
            layer = manager._get_offload_layer_id(layer_name)
            k, v = manager.topk_buffers_k[layer], manager.topk_buffers_v[layer]
            hot_cache = (k.view(-1, self.block_size, 1, k.shape[-1]),)
            if not self.enable_sparse_sfa_c8:
                hot_cache += (v.view(-1, self.block_size, 1, v.shape[-1]),)
            result = super()._sfa_preprocess_prolog_v3(hidden_states, hot_cache, cos, sin, slot_mapping)
        else:
            _check_device_kv_cache_exist()
            result = super()._sfa_preprocess_prolog_v3(hidden_states, kv_cache, cos, sin, slot_mapping)
            host_k, host_v = self._cpu_cache_pair(manager, layer_name)
            manager.offload_new_kv(
                layer_name=layer_name,
                slot_mapping=metadata.slot_mapping,
                k_cache_cpu=host_k,
                v_cache_cpu=host_v,
                k_cache_npu=kv_cache[0],
                v_cache_npu=None if self.enable_sparse_sfa_c8 else kv_cache[1],
                k=None,
                v=None,
                has_prefill=True,
                capturing=self._in_graph_runtime(),
            )
        return result

    @staticmethod
    def _cpu_cache_pair(manager, layer_name: str):
        layer_id = manager._get_offload_layer_id(layer_name)
        if manager.tp_rank != 0:
            return None, None
        return manager.k_caches_cpu[layer_id], manager.v_caches_cpu[layer_id]

    def _offload_layer_name(self) -> str:
        layer_name = self.layer_name or self._current_layer_name
        if layer_name is None:
            raise RuntimeError("Sparse KV offload requires a bound attention layer name")
        return layer_name

    @staticmethod
    def _is_decode_only(attn_metadata: M) -> bool:
        return (
            attn_metadata.attn_state in (AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding)
            and int(getattr(attn_metadata, "num_prefills", 0) or 0) == 0
            and int(getattr(attn_metadata, "num_decodes", 0) or 0) > 0
        )

    @staticmethod
    def _pad_to_input_tokens(
        attn_output: torch.Tensor,
        num_input_tokens: int,
    ) -> torch.Tensor:
        if attn_output.shape[0] >= num_input_tokens:
            return attn_output
        padded = attn_output.new_zeros(num_input_tokens, *attn_output.shape[1:])
        padded[: attn_output.shape[0]] = attn_output
        return padded

    @staticmethod
    def _in_graph_runtime() -> bool:
        if not is_forward_context_available():
            return False
        forward_context = get_forward_context()
        runtime_mode = getattr(
            forward_context,
            "cudagraph_runtime_mode",
            CUDAGraphMode.NONE,
        )
        return forward_context.capturing or runtime_mode not in (
            None,
            CUDAGraphMode.NONE,
        )

    def forward(
        self,
        layer_name,
        hidden_states: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: M,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._current_layer_name = layer_name
        self._current_attn_metadata = attn_metadata
        self._current_num_input_tokens = hidden_states.shape[0]
        try:
            if self.enable_hidden_state_prefetch and attn_metadata is not None:
                prediction = get_sparse_kv_offload_manager().hidden_state_prefetch
                prediction.before_layer(layer_name)
                if self._is_decode_only(attn_metadata):
                    prediction.start(layer_name, hidden_states)
            return super().forward(layer_name, hidden_states, kv_cache, attn_metadata, output)
        finally:
            self._current_layer_name = None
            self._current_attn_metadata = None
            self._current_num_input_tokens = 0

    def _compute_kv_only(
        self,
        kv_no_split: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode-only KV generation that never touches an NPU paged cache."""
        B = kv_no_split.shape[0]
        N = self.num_kv_heads
        S = 1
        assert self.kv_a_layernorm is not None, "kv_a_layernorm must be initialized"
        kv_no_split = kv_no_split.view(B, N, S, self.kv_lora_rank + self.qk_rope_head_dim)
        rms_in, rope_in = kv_no_split.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_nope_flat, _ = torch_npu.npu_rms_norm(
            rms_in.view(-1, self.kv_lora_rank),
            self.kv_a_layernorm.weight,
            epsilon=self.kv_a_layernorm.variance_epsilon,
        )
        k_nope = k_nope_flat.view(B, N, S, self.kv_lora_rank)
        k_pe = torch_npu.npu_interleave_rope(
            rope_in,
            cos,
            sin,
        )
        return k_nope, k_pe

    def exec_kv(
        self,
        kv_no_split: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple,
        slots: torch.Tensor,
        attn_metadata: M,
    ):
        if self.lookup_backend in ("turbo_lookup", "fused_lookup_update") and self._is_decode_only(attn_metadata):
            get_sparse_kv_offload_manager().prepare_npu_tail_pages(self._offload_layer_name(), attn_metadata)
        if self.enable_sparse_sfa_c8:
            if not self._is_decode_only(attn_metadata):
                _check_device_kv_cache_exist()
            manager = get_sparse_kv_offload_manager()
            layer_name = self._offload_layer_name()
            layer_id = manager._get_offload_layer_id(layer_name)
            tokens = kv_no_split.shape[0]
            k_pe, k_nope, scales = custom_kv_rmsnorm_rope(
                kv_no_split.view(tokens, 1, 1, -1),
                self.kv_a_layernorm.weight,
                cos,
                sin,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                epsilon=self.kv_a_layernorm.variance_epsilon,
                dst_type=self.c8_k_cache_dtype,
                tile_size=self.sfa_qsfa_tile_size,
            )
            packed = torch.cat([x.reshape(tokens, -1) for x in (k_nope, k_pe, scales)], dim=-1)
            if self._is_decode_only(attn_metadata):
                hot_slots = manager.get_npu_prolog_slots(attn_metadata, tokens)
                torch_npu.npu_scatter_nd_update_(
                    manager.topk_buffers_k[layer_id].view(-1, packed.shape[-1]), hot_slots.view(-1, 1), packed
                )
            else:
                # Use the regular C8 byte layout in paged HBM for Prefill,
                # then publish the complete row, including RoPE and scales.
                torch_npu.npu_scatter_nd_update_(kv_cache[0].view(-1, packed.shape[-1]), slots.view(-1, 1), packed)
                host_k, host_v = self._cpu_cache_pair(manager, layer_name)
                manager.offload_new_kv(
                    layer_name=layer_name,
                    slot_mapping=slots,
                    k_cache_cpu=host_k,
                    v_cache_cpu=host_v,
                    k_cache_npu=kv_cache[0],
                    v_cache_npu=None,
                    k=None,
                    v=None,
                    has_prefill=True,
                    capturing=self._in_graph_runtime(),
                )
            return k_pe, k_nope
        if self._is_decode_only(attn_metadata):
            manager = get_sparse_kv_offload_manager()
            layer_name = self._offload_layer_name()
            if self.lookup_backend in ("turbo_lookup", "fused_lookup_update"):
                if self.num_kv_heads != 1 or self.kv_a_layernorm is None:
                    raise ValueError("Fused offload KV generation requires one KV head and RMSNorm")
                tokens = kv_no_split.shape[0]
                k_nope = torch.empty(
                    (tokens, 1, 1, self.kv_lora_rank), dtype=kv_no_split.dtype, device=kv_no_split.device
                )
                k_pe = torch.empty(
                    (tokens, 1, 1, self.qk_rope_head_dim), dtype=kv_no_split.dtype, device=kv_no_split.device
                )
                manager.store_npu_current_kv(
                    layer_name,
                    k_nope,
                    k_pe,
                    attn_metadata,
                    norm_rope=(
                        kv_no_split.view(tokens, -1),
                        self.kv_a_layernorm.weight,
                        cos,
                        sin,
                        self.kv_a_layernorm.variance_epsilon,
                    ),
                )
                return k_pe, k_nope
            k_nope, k_pe = self._compute_kv_only(kv_no_split, cos, sin)
            k_cache_cpu, v_cache_cpu = self._cpu_cache_pair(manager, layer_name)
            manager.offload_new_kv(
                layer_name=layer_name,
                slot_mapping=slots,
                k_cache_cpu=k_cache_cpu,
                v_cache_cpu=v_cache_cpu,
                k_cache_npu=None,
                v_cache_npu=None,
                k=k_nope,
                v=k_pe,
                has_prefill=False,
                capturing=self._in_graph_runtime(),
            )
            return k_pe, k_nope

        # Prefill / mixed batch (colocate debug only): stage in the NPU paged
        # main cache as usual, then commit the written rows D2H into the
        # shared CPU pool.
        _check_device_kv_cache_exist()
        result = super().exec_kv(kv_no_split, cos, sin, kv_cache, slots, attn_metadata)
        manager = get_sparse_kv_offload_manager()
        layer_name = self._offload_layer_name()
        k_cache_cpu, v_cache_cpu = self._cpu_cache_pair(manager, layer_name)
        manager.offload_new_kv(
            layer_name=layer_name,
            slot_mapping=slots,
            k_cache_cpu=k_cache_cpu,
            v_cache_cpu=v_cache_cpu,
            k_cache_npu=kv_cache[0],
            v_cache_npu=None if self.enable_sparse_sfa_c8 else kv_cache[1],
            k=None,
            v=None,
            has_prefill=True,
            capturing=self._in_graph_runtime(),
        )
        return result

    def _store_parallel_kv(self, k_pe, k_nope, *args, **kwargs):
        if self.enable_sparse_sfa_c8:
            # exec_kv already published the packed payload and its scales.
            return k_pe, k_nope
        return super()._store_parallel_kv(k_pe, k_nope, *args, **kwargs)

    @staticmethod
    def _flatten_pa_cache(cache: torch.Tensor) -> torch.Tensor:
        if cache.dim() == 3:
            return cache
        if cache.dim() == 4:
            return cache.reshape(cache.shape[0], cache.shape[1], cache.shape[2] * cache.shape[3])
        raise RuntimeError(f"PA cache must be 3D or 4D, got shape={tuple(cache.shape)}")

    @staticmethod
    def _to_int32_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        if tensor.dtype == torch.int32 and tensor.device == device:
            return tensor
        return tensor.to(device=device, dtype=torch.int32)

    @staticmethod
    def _get_optional_custom_op(op_name: str):
        for namespace in (
            getattr(torch.ops, "_C_ascend", None),
            getattr(torch.ops, "custom", None),
            torch_npu,
        ):
            if namespace is None:
                continue
            op = getattr(namespace, op_name, None)
            if op is not None:
                return op
        return None

    def _require_custom_op(self, op_name: str):
        op = self._get_optional_custom_op(op_name)
        if op is None:
            raise RuntimeError(
                f"fused_overlap offload requires custom op {op_name}, but it is not registered "
                "in torch.ops._C_ascend, torch.ops.custom, or torch_npu."
            )
        return op

    def _normalize_fused_overlap_topk_indices(
        self,
        topk_indices: torch.Tensor,
        num_tokens: int,
        device: torch.device,
    ) -> torch.Tensor:
        topk_indices = self._to_int32_device(topk_indices, device)
        if topk_indices.dim() == 2:
            topk_indices = topk_indices.unsqueeze(1)
        elif topk_indices.dim() == 4:
            if topk_indices.shape[0] * topk_indices.shape[1] != num_tokens:
                raise RuntimeError(
                    "fused_overlap BSND topk token dimension mismatch: "
                    f"topk_shape={tuple(topk_indices.shape)} num_tokens={num_tokens}"
                )
            topk_indices = topk_indices.reshape(num_tokens, topk_indices.shape[2], topk_indices.shape[3])
        elif topk_indices.dim() != 3:
            raise RuntimeError(
                f"fused_overlap offload expects topk_indices with dim 2/3/4, got shape={tuple(topk_indices.shape)}"
            )
        if topk_indices.shape[0] != num_tokens:
            raise RuntimeError(
                "fused_overlap topk token dimension mismatch: "
                f"topk_shape={tuple(topk_indices.shape)} num_tokens={num_tokens}"
            )
        if topk_indices.shape[1] <= 0 or topk_indices.shape[2] <= 0:
            raise RuntimeError(f"fused_overlap topk shape is invalid: {tuple(topk_indices.shape)}")
        if self.local_num_heads < topk_indices.shape[1] or self.local_num_heads % topk_indices.shape[1] != 0:
            raise RuntimeError(
                "fused_overlap query heads must be a positive multiple of topk heads: "
                f"query_heads={self.local_num_heads} topk_heads={topk_indices.shape[1]}"
            )
        if topk_indices.shape[2] > self.sfa_sparse_topk:
            raise RuntimeError(
                "fused_overlap topk exceeds configured topk: "
                f"topk={topk_indices.shape[2]} configured={self.sfa_sparse_topk}"
            )
        return topk_indices.contiguous()

    def _flatten_selection_buffer(
        self,
        buffer: torch.Tensor,
        *,
        row_count: int,
        blocks_per_row: int,
        name: str,
    ) -> torch.Tensor:
        if buffer.shape[0] < row_count:
            raise RuntimeError(
                f"fused_overlap {name} row capacity is too small: "
                f"required_rows={row_count} buffer_shape={tuple(buffer.shape)}"
            )
        view = buffer[:row_count]
        if view.dim() == 4:
            if view.shape[1] != self.lru_resident_capacity or view.shape[2] != 1:
                raise RuntimeError(
                    f"fused_overlap {name} expects [row, resident_capacity, 1, dim], got shape={tuple(view.shape)}"
                )
            return view.reshape(row_count * blocks_per_row, self.block_size, view.shape[3])
        if view.dim() == 3:
            if view.shape[1] != self.lru_resident_capacity:
                raise RuntimeError(
                    f"fused_overlap {name} expects resident_capacity in dim1, got shape={tuple(view.shape)}"
                )
            return view.reshape(row_count * blocks_per_row, self.block_size, view.shape[2])
        raise RuntimeError(f"fused_overlap {name} must be 3D or 4D, got shape={tuple(view.shape)}")

    def _ensure_fused_overlap_selection_state(
        self,
        *,
        token_count: int,
        topk_head_count: int,
        topk: int,
        cache_blocks_per_row: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cache_token_capacity = max(self.max_num_topk_rows, token_count)
        cache_topk_head_capacity = max(topk_head_count, 1)
        cache_topk_capacity = max(self.sfa_sparse_topk, topk)
        row_capacity = cache_token_capacity * cache_topk_head_capacity
        selection_block_count = row_capacity * cache_blocks_per_row
        capacity = (
            cache_token_capacity,
            cache_topk_head_capacity,
            cache_topk_capacity,
            cache_blocks_per_row,
        )
        needs_realloc = (
            self.selection_kv_block_table is None
            or self.selection_kv_block_status is None
            or self.selection_membership_map is None
            or self.fused_overlap_last_req_ids is None
            or self._fused_overlap_selection_capacity is None
            or self._fused_overlap_selection_capacity[0] < cache_token_capacity
            or self._fused_overlap_selection_capacity[1] < cache_topk_head_capacity
            or self._fused_overlap_selection_capacity[2] < cache_topk_capacity
            or self._fused_overlap_selection_capacity[3] < cache_blocks_per_row
            or self.selection_kv_block_table.device != device
            or self.selection_kv_block_status.device != device
            or self.selection_membership_map.device.type != "cpu"
            or self.fused_overlap_last_req_ids.device != device
        )
        if needs_realloc:
            if get_forward_context().capturing:
                raise RuntimeError(
                    "fused_overlap selection state must be preallocated before "
                    "NPUGraph capture: "
                    f"required_capacity={capacity} "
                    f"current_capacity={self._fused_overlap_selection_capacity}"
                )
            self.selection_kv_block_table = torch.arange(
                selection_block_count,
                dtype=torch.int32,
                device=device,
            ).reshape(row_capacity, cache_blocks_per_row)
            self.selection_kv_block_status = torch.full(
                (
                    cache_token_capacity,
                    cache_topk_head_capacity,
                    _fsa_selection_status_stride(cache_topk_capacity),
                ),
                -1,
                dtype=torch.int32,
                device=device,
            )
            self.selection_membership_map = get_sparse_kv_offload_manager().allocate_fused_overlap_membership_map(
                row_capacity
            )
            self.fused_overlap_last_req_ids = torch.full(
                (cache_token_capacity,),
                -1,
                dtype=torch.int64,
                device=device,
            )
            self._fused_overlap_selection_capacity = capacity
        assert self.selection_kv_block_table is not None
        assert self.selection_kv_block_status is not None
        assert self.selection_membership_map is not None
        assert self.fused_overlap_last_req_ids is not None
        return (
            self.selection_kv_block_table[:, :cache_blocks_per_row],
            self.selection_kv_block_status[
                :,
                :cache_topk_head_capacity,
                : _fsa_selection_status_stride(topk),
            ],
            self.selection_membership_map,
            self.fused_overlap_last_req_ids[:token_count],
        )

    def _invalidate_fused_overlap_selection_rows(
        self,
        selection_kv_block_status: torch.Tensor,
        selection_membership_map: torch.Tensor,
        last_req_ids: torch.Tensor,
        attn_metadata: M,
        *,
        num_tokens: int,
        num_reqs: int,
        topk_count: int,
        seq_lens: torch.Tensor,
        cum_query_lens: torch.Tensor,
    ) -> None:
        if attn_metadata.token_to_req is None:
            raise RuntimeError("fused_overlap offload requires token_to_req metadata for selection invalidation")
        if attn_metadata.req_ids_tensor is None:
            raise RuntimeError("fused_overlap offload requires req_ids_tensor metadata for selection invalidation")
        device = last_req_ids.device
        token_to_req = attn_metadata.token_to_req[:num_tokens].to(device=device, dtype=torch.long)
        if not get_forward_context().capturing:
            invalid_req_mapping = (token_to_req < 0) | (token_to_req >= num_reqs)
            if bool(invalid_req_mapping.any().item()):
                raise RuntimeError(
                    "fused_overlap token_to_req contains request indices outside decode request range: "
                    f"num_tokens={num_tokens} num_reqs={num_reqs}"
                )
        req_ids = attn_metadata.req_ids_tensor[:num_reqs].to(device=device, dtype=torch.long)
        current_req_ids = req_ids[token_to_req]
        # Row reuse by a different request: drop the whole selection status row.
        changed_rows = last_req_ids != current_req_ids
        selection_kv_block_status.masked_fill_(changed_rows.view(num_tokens, 1, 1), -1)
        membership_rows = selection_membership_map.reshape(num_tokens, -1, selection_membership_map.shape[-1])
        membership_control = membership_rows[
            ...,
            FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT
            + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT,
        ]
        membership_control.view(torch.int32).masked_fill_(
            changed_rows.view(num_tokens, 1, 1),
            -1,
        )
        last_req_ids.copy_(current_req_ids)

        # Selection status stores absolute topk token indices. History hits can
        # still be reused under MTP; clear entries that:
        # 1) fall in this step's rewritten window [seq_len - q_len, seq_len)
        #    (newly written / spec-reject rewritable tokens), or
        # 2) are out of range for the current seq_len (>= seq_len).
        # The trailing status slot is actual_seq metadata, not a topk index.
        seq_lens = seq_lens[:num_reqs].to(device=device, dtype=torch.long)
        cum_query_lens = cum_query_lens[:num_reqs].to(device=device, dtype=torch.long)
        query_lens = torch.diff(cum_query_lens, prepend=cum_query_lens.new_zeros(1))
        rewrite_start = (seq_lens - query_lens)[token_to_req].view(num_tokens, 1, 1)
        rewrite_end = seq_lens[token_to_req].view(num_tokens, 1, 1)
        topk_status = selection_kv_block_status[..., :topk_count]
        rewritten_hits = (topk_status >= 0) & (topk_status >= rewrite_start) & (topk_status < rewrite_end)
        oob_hits = (topk_status >= 0) & (topk_status >= rewrite_end)
        invalidated_status = rewritten_hits | oob_hits
        topk_status.masked_fill_(invalidated_status, -1)
        membership_control.view(torch.int32).masked_fill_(
            changed_rows.view(num_tokens, 1, 1) | invalidated_status.any(dim=-1, keepdim=True),
            -1,
        )

    def _validate_fused_overlap_mtp_decode_metadata(
        self,
        attn_metadata: M,
        *,
        num_tokens: int,
        num_reqs: int,
        full_q_actual_seq: torch.Tensor,
        full_kv_actual_seq: torch.Tensor,
    ) -> None:
        if attn_metadata.token_to_req is None:
            raise RuntimeError(
                "fused_overlap offload decode requires token_to_req metadata "
                f"(num_tokens={num_tokens} num_reqs={num_reqs})"
            )
        if full_q_actual_seq.numel() != num_reqs:
            raise RuntimeError(
                "fused_overlap full_q_actual_seq must have one entry per decode "
                f"request: got {full_q_actual_seq.numel()} for num_reqs={num_reqs}"
            )
        if full_kv_actual_seq.numel() != num_reqs:
            raise RuntimeError(
                "fused_overlap full_kv_actual_seq must have one entry per decode "
                f"request: got {full_kv_actual_seq.numel()} for num_reqs={num_reqs}"
            )
        if get_forward_context().capturing or self.lookup_backend in ("turbo_lookup", "fused_lookup_update"):
            return
        token_to_req = attn_metadata.token_to_req[:num_tokens]
        if token_to_req.numel() != num_tokens:
            raise RuntimeError(
                f"fused_overlap token_to_req length mismatch: got {token_to_req.numel()} for num_tokens={num_tokens}"
            )
        invalid_req_mapping = (token_to_req < 0) | (token_to_req >= num_reqs)
        if bool(invalid_req_mapping.any().item()):
            raise RuntimeError(
                "fused_overlap token_to_req contains request indices outside "
                f"decode request range: num_tokens={num_tokens} num_reqs={num_reqs}"
            )
        q_cum_last = int(full_q_actual_seq[-1].item())
        if q_cum_last != num_tokens:
            raise RuntimeError(
                "fused_overlap TND full_q_actual_seq must end at num_tokens: "
                f"full_q_actual_seq[-1]={q_cum_last} num_tokens={num_tokens} "
                f"num_reqs={num_reqs}"
            )

    def _flatten_fused_overlap_mtp_to_token_batch(
        self,
        attn_metadata: M,
        *,
        num_tokens: int,
        num_reqs: int,
        full_q_actual_seq: torch.Tensor,
        full_kv_actual_seq: torch.Tensor,
        full_kv_block_table: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert attn_metadata.token_to_req is not None
        device = full_q_actual_seq.device
        token_to_req = attn_metadata.token_to_req[:num_tokens].to(device=device, dtype=torch.long)
        req_cum_q = full_q_actual_seq.to(device=device, dtype=torch.long)
        req_seq_lens = full_kv_actual_seq.to(device=device, dtype=torch.long)
        req_q_lens = torch.diff(req_cum_q, prepend=req_cum_q.new_zeros(1))
        token_starts = torch.zeros(num_reqs, dtype=torch.long, device=device)
        if num_reqs > 1:
            token_starts[1:] = req_cum_q[:-1]
        local_offsets = torch.arange(num_tokens, device=device, dtype=torch.long) - token_starts[token_to_req]
        token_kv_lens = (
            (req_seq_lens[token_to_req] - req_q_lens[token_to_req] + local_offsets + 1)
            .to(dtype=torch.int32)
            .contiguous()
        )
        if (
            self.lookup_backend not in ("turbo_lookup", "fused_lookup_update")
            and not get_forward_context().capturing
            and bool((token_kv_lens <= 0).any().item())
        ):
            raise RuntimeError(
                "fused_overlap MTP flatten produced non-positive per-token kv lenses: "
                f"token_kv_lens={token_kv_lens.detach().cpu().tolist()}"
            )
        token_q_cum = torch.arange(1, num_tokens + 1, device=device, dtype=torch.int32).contiguous()
        token_block_table = full_kv_block_table[token_to_req].contiguous()
        return token_q_cum, token_kv_lens, token_block_table

    def _prepare_fused_overlap_decode_common_inputs(
        self,
        attn_metadata: M,
        *,
        num_tokens: int,
        num_reqs: int,
        topk_indices_decode: torch.Tensor,
        actual_seq_lengths_query_decode: torch.Tensor,
        actual_seq_lengths_key_decode: torch.Tensor,
        reuse_cached_inputs: bool = True,
    ) -> _FusedOverlapDecodeCommonInputs:
        if attn_metadata.token_to_req is None:
            raise RuntimeError("fused_overlap offload requires token_to_req metadata for topk masking")
        if attn_metadata.req_ids_tensor is None:
            raise RuntimeError("fused_overlap offload requires req_ids_tensor metadata")

        forward_context = get_forward_context()
        cache_key = (
            num_tokens,
            num_reqs,
            topk_indices_decode.ndim,
            topk_indices_decode.dtype,
            topk_indices_decode.device,
            attn_metadata.token_to_req.data_ptr(),
            attn_metadata.req_ids_tensor.data_ptr(),
            attn_metadata.block_table.data_ptr(),
            actual_seq_lengths_query_decode.data_ptr(),
            actual_seq_lengths_key_decode.data_ptr(),
        )
        cache = getattr(
            forward_context,
            "_fsa_offload_decode_common_inputs",
            None,
        )
        if cache is None:
            cache = {}
            forward_context._fsa_offload_decode_common_inputs = cache
        cached_inputs = cache.get(cache_key)
        if reuse_cached_inputs and cached_inputs is not None:
            return cached_inputs

        device = topk_indices_decode.device
        token_to_req = attn_metadata.token_to_req[:num_tokens].to(
            device=device,
            dtype=torch.long,
        )
        decode_seq_lens = torch.index_select(
            actual_seq_lengths_key_decode[:num_reqs].to(
                device=device,
                dtype=topk_indices_decode.dtype,
            ),
            0,
            token_to_req,
        )
        seq_len_thresholds = decode_seq_lens.view(
            num_tokens,
            *([1] * (topk_indices_decode.ndim - 1)),
        )
        current_req_ids = torch.index_select(
            attn_metadata.req_ids_tensor[:num_reqs].to(
                device=device,
                dtype=torch.int64,
            ),
            0,
            token_to_req,
        )
        decode_cum_query_lens = actual_seq_lengths_query_decode[:num_reqs].to(
            device=device,
            dtype=torch.int32,
        )
        decode_query_lens = torch.diff(
            decode_cum_query_lens,
            prepend=decode_cum_query_lens.new_zeros(1),
        )
        stable_prefix_lens = (
            actual_seq_lengths_key_decode[:num_reqs].to(
                device=device,
                dtype=torch.int32,
            )
            - decode_query_lens
        ).clamp_min_(0)
        decode_stable_prefix_lens = torch.index_select(
            stable_prefix_lens,
            0,
            token_to_req,
        )
        host_table = attn_metadata.block_table[:num_reqs]
        storage = getattr(get_sparse_kv_offload_manager(), "urma_storage", None)
        layout = getattr(storage, "shared_layout", None)
        if layout is not None:
            host_table = layout.table(host_table, attn_metadata.req_ids_tensor)
        full_kv_block_table = self._to_int32_device(
            host_table,
            device,
        ).contiguous()
        full_kv_actual_seq = self._to_int32_device(
            actual_seq_lengths_key_decode,
            device,
        )
        full_q_actual_seq = self._to_int32_device(
            actual_seq_lengths_query_decode,
            device,
        )
        self._validate_fused_overlap_mtp_decode_metadata(
            attn_metadata,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            full_q_actual_seq=full_q_actual_seq,
            full_kv_actual_seq=full_kv_actual_seq,
        )
        # Equal tensor extents do not imply one query per request: a padded
        # request can coexist with two queries belonging to a real request.
        if self.lookup_backend in ("turbo_lookup", "fused_lookup_update") or num_tokens != num_reqs:
            full_q_actual_seq, full_kv_actual_seq, full_kv_block_table = self._flatten_fused_overlap_mtp_to_token_batch(
                attn_metadata,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                full_q_actual_seq=full_q_actual_seq,
                full_kv_actual_seq=full_kv_actual_seq,
                full_kv_block_table=full_kv_block_table,
            )
            if full_kv_block_table.size(0) != full_q_actual_seq.numel():
                raise RuntimeError(
                    "fused_overlap native-TND block_table batch mismatch: "
                    f"block_table.size(0)={full_kv_block_table.size(0)} "
                    f"full_q_actual_seq.numel()={full_q_actual_seq.numel()} "
                    f"num_tokens={num_tokens} num_reqs={num_reqs}"
                )
        if full_q_actual_seq.numel() != full_kv_actual_seq.numel():
            raise RuntimeError(
                "fused_overlap native-TND Q/KV actual_seq batch mismatch: "
                f"full_q_actual_seq.numel()={full_q_actual_seq.numel()} "
                f"full_kv_actual_seq.numel()={full_kv_actual_seq.numel()} "
                f"num_tokens={num_tokens} num_reqs={num_reqs}"
            )

        common_inputs = _FusedOverlapDecodeCommonInputs(
            seq_len_thresholds=seq_len_thresholds,
            current_req_ids=current_req_ids,
            stable_prefix_lens=decode_stable_prefix_lens,
            full_kv_block_table=full_kv_block_table,
            full_kv_actual_seq=full_kv_actual_seq,
            full_q_actual_seq=full_q_actual_seq,
        )
        if reuse_cached_inputs:
            cache[cache_key] = common_inputs
        return common_inputs

    def _execute_npu_fused_overlap_offload_decode(
        self,
        ql_nope_decode: torch.Tensor,
        q_pe_decode: torch.Tensor,
        topk_indices_decode: torch.Tensor,
        attn_metadata: M,
        actual_seq_lengths_query_decode: torch.Tensor,
        actual_seq_lengths_key_decode: torch.Tensor,
        layer_name: str,
        output_tokens: int = 0,
    ) -> torch.Tensor:
        """Consume either NPU Lookup plan through the same Host-capable SFA."""
        num_tokens = ql_nope_decode.shape[0]
        num_reqs = int(getattr(attn_metadata, "num_decodes", 0) or 0)
        if self._is_mtp_layer:
            num_reqs = min(num_reqs, num_tokens)
            actual_seq_lengths_query_decode = actual_seq_lengths_query_decode[:num_reqs]
            actual_seq_lengths_key_decode = actual_seq_lengths_key_decode[:num_reqs]
        if num_tokens <= 0 or num_reqs <= 0:
            raise RuntimeError("NPU lookup offload requires positive decode rows")
        manager = get_sparse_kv_offload_manager()
        if attn_metadata.num_prefills:
            manager.prepare_npu_tail_pages(layer_name, attn_metadata)
        topk = self._normalize_fused_overlap_topk_indices(topk_indices_decode, num_tokens, ql_nope_decode.device)
        if topk.shape[1] != 1:
            raise ValueError("NPU lookup offload requires one TopK head")
        assert attn_metadata.token_to_req is not None
        host_table = attn_metadata.block_table[:num_reqs]
        layout = getattr(manager.urma_storage, "shared_layout", None)
        if layout is not None:
            host_table = layout.table(host_table, attn_metadata.req_ids_tensor[:num_reqs])
        if self.lookup_backend == "fused_lookup_update":
            plan = manager.prepare_fused_lookup_update_plan(
                layer_name,
                topk.squeeze(1),
                actual_seq_lengths_query_decode[:num_reqs],
                attn_metadata.req_ids_tensor[:num_reqs],
                actual_seq_lengths_key_decode[:num_reqs],
                attn_metadata.token_to_req[:num_tokens],
                host_table,
            )
        else:
            plan = manager.prepare_npu_fused_plan(
                layer_name=layer_name,
                topk_token_positions=topk.squeeze(1),
                cum_query_lens=actual_seq_lengths_query_decode[:num_reqs],
                request_ids=attn_metadata.req_ids_tensor[:num_reqs],
                sequence_lengths=actual_seq_lengths_key_decode[:num_reqs],
                block_table=host_table,
            )
        assert plan.common_inputs is not None
        common = _FusedOverlapDecodeCommonInputs(*plan.common_inputs)
        layer_id = manager._get_offload_layer_id(layer_name)
        selection_k = manager.topk_buffers_k[layer_id]
        selection_v = manager.topk_buffers_v[layer_id]
        selection_k = selection_k.view(-1, self.block_size, selection_k.shape[-1])
        # Decode-only Prolog/native generation has already written the hot tail.
        # Mixed batches produce main KV and need this one tail copy.
        if attn_metadata.num_prefills:
            manager.inject_npu_current_kv(layer_name, plan, num_tokens)
        host_k, host_v = manager.get_fused_overlap_cpu_kv_inputs(layer_name)
        prefetch = getattr(manager, "indexshare_prefetch", None)
        membership = plan.membership if prefetch is None else prefetch.consume(layer_name, plan)
        prediction = manager.hidden_state_prefetch
        if prediction is not None and layer_name == plan.group[0]:
            membership = prediction.consume(layer_name, plan)
        if getattr(self, "use_gather_sfa", False):
            if prefetch is None:
                raise RuntimeError("gather_sfa requires Gather state")
            if not prefetch.prefetch_enabled:
                membership = prefetch.gather_layer(layer_name, plan, membership)
            elif layer_name == plan.group[0]:
                membership = prefetch.gather_leader(layer_name, plan, membership)
            elif membership is plan.membership:
                raise RuntimeError("IndexShare follower requires a completed prefetch plan")
            if prefetch.lookahead_one:
                prefetch.submit_next(layer_name, plan)
            indices, block_table, query_lengths, key_lengths = resident_plan_inputs(
                plan.topk, membership, plan.block_table, plan.control_offset
            )
            attn_output = DeviceOperator.execute_sparse_flash_attention_process(
                self,
                ql_nope_decode,
                q_pe_decode,
                (
                    selection_k.unsqueeze(2),
                    selection_v.view(selection_k.shape[0], self.block_size, selection_v.shape[-1]).unsqueeze(2),
                ),
                indices,
                attn_metadata,
                query_lengths,
                key_lengths,
                block_table=block_table,
                sparse_mode=0,
            )
            followers_ready = None if prefetch.lookahead_one else prefetch.submit_group(layer_name, plan)
            if prediction is not None:
                prediction.submit_transfer(layer_name, followers_ready)
            manager.finish_npu_fused_layer(layer_name, plan)
            if getattr(manager, "urma_storage", None) is not None:
                attn_output = manager.urma_storage.guard(attn_output)
            return self._pad_to_input_tokens(attn_output, output_tokens)
        if (
            self.lookup_backend == "turbo_lookup"
            and self.enable_sparse_sfa_c8
            and prefetch is not None
            and layer_name != plan.group[0]
        ):
            if membership is plan.membership:
                raise RuntimeError("IndexShare follower requires a completed prefetch plan")
            # The completed Gather publishes positive slot+1 routes;
            # Completed routes already select visible KV for each query row.
            indices, block_table, query_lengths, key_lengths = resident_plan_inputs(
                plan.topk, membership, plan.block_table, plan.control_offset
            )
            attn_output = DeviceOperator._execute_kv_quant_sparse_flash_attention(
                self,
                ql_nope_decode,
                q_pe_decode,
                selection_k.unsqueeze(2),
                block_table,
                indices,
                query_lengths,
                key_lengths,
                sparse_mode=0,
            )
            if isinstance(attn_output, tuple):
                attn_output = attn_output[0]
            manager.finish_npu_fused_layer(layer_name, plan)
            if getattr(manager, "urma_storage", None) is not None:
                attn_output = manager.urma_storage.guard(attn_output)
            return self._pad_to_input_tokens(attn_output, output_tokens)
        if getattr(self, "offload_attention_backend", "sfa_offload") == "npu_fused_sparse_attention_overlap":
            private_plan = legacy_overlap_membership(
                membership,
                plan.topk.shape[1],
                plan.control_offset,
                out=manager.legacy_overlap_plan[:num_tokens],
            )
            attn_output = self._require_custom_op("npu_fused_sparse_attention_overlap")(
                query=torch.cat((ql_nope_decode, q_pe_decode), dim=-1).contiguous(),
                selection_k_rope=selection_v.view(-1, self.block_size, selection_v.shape[-1]),
                selection_kv_cache=selection_k,
                selection_kv_block_table=plan.block_table[:num_tokens],
                selection_kv_block_status=plan.block_status,
                selection_membership_map=private_plan,
                selection_topk_indices=plan.topk.unsqueeze(1),
                full_k_rope=self._flatten_pa_cache(host_v),
                full_kv_cache=self._flatten_pa_cache(host_k),
                full_kv_block_table=common.full_kv_block_table,
                full_kv_actual_seq=common.full_kv_actual_seq,
                full_q_actual_seq=common.full_q_actual_seq,
                scale_value=self.scale,
                sparse_block_size=1,
                selection_topk_block_size=1,
                layout_query="TND",
                layout_kv="PA_BSND",
                sparse_mode=3,
            )
        else:
            offload_inputs = {}
            if self.enable_sparse_sfa_c8:
                assert plan.resident_layout is not None
                indices, block_table, lengths = plan.resident_layout
                query = torch.cat((ql_nope_decode, q_pe_decode), dim=-1)
                offload_inputs.update(resident_indices=indices, resident_seq_lengths=lengths)
            else:
                query = ql_nope_decode
                block_table = plan.block_table
                offload_inputs.update(
                    query_rope=q_pe_decode,
                    kv_cache_rope=selection_v.view(-1, self.block_size, selection_v.shape[-1]),
                    host_kv_cache_rope=self._flatten_pa_cache(host_v),
                )
            attn_output = self._require_custom_op(getattr(self, "offload_attention_backend", "sfa_offload"))(
                query=query,
                kv_cache=selection_k,
                host_kv_cache=self._flatten_pa_cache(host_k),
                topk_indices=plan.topk,
                membership=membership,
                block_table=block_table,
                block_status=plan.block_status,
                host_block_table=common.full_kv_block_table,
                actual_seq_lengths_query=common.full_q_actual_seq,
                actual_seq_lengths_kv=common.full_kv_actual_seq,
                stable_prefix_lens=common.stable_prefix_lens,
                scale_value=self.scale,
                membership_control_offset=plan.control_offset,
                output_tokens=output_tokens,
                **offload_inputs,
            )
        followers_ready = None if prefetch is None else prefetch.submit_group(layer_name, plan)
        if prediction is not None:
            prediction.submit_transfer(layer_name, followers_ready)
        manager.finish_npu_fused_layer(layer_name, plan)
        return self._pad_to_input_tokens(attn_output, output_tokens)

    def _execute_fused_overlap_offload_decode(
        self,
        ql_nope_decode: torch.Tensor,
        q_pe_decode: torch.Tensor,
        topk_indices_decode: torch.Tensor,
        attn_metadata: M,
        actual_seq_lengths_query_decode: torch.Tensor,
        actual_seq_lengths_key_decode: torch.Tensor,
        layer_name: str,
        output_tokens: int = 0,
    ) -> torch.Tensor:
        if self.lookup_backend in ("turbo_lookup", "fused_lookup_update"):
            return self._execute_npu_fused_overlap_offload_decode(
                ql_nope_decode,
                q_pe_decode,
                topk_indices_decode,
                attn_metadata,
                actual_seq_lengths_query_decode,
                actual_seq_lengths_key_decode,
                layer_name,
                output_tokens=output_tokens,
            )
        num_tokens = ql_nope_decode.shape[0]
        num_reqs = int(getattr(attn_metadata, "num_decodes", 0) or 0)
        if num_tokens <= 0 or num_reqs <= 0:
            raise RuntimeError(
                "fused_overlap decode requires positive num_tokens and num_reqs: "
                f"num_tokens={num_tokens} num_reqs={num_reqs}"
            )

        manager = get_sparse_kv_offload_manager()
        fused_op = self._require_custom_op("npu_fused_sparse_attention_overlap")
        topk_indices_decode = self._normalize_fused_overlap_topk_indices(
            topk_indices_decode,
            num_tokens,
            ql_nope_decode.device,
        )
        common_inputs = self._prepare_fused_overlap_decode_common_inputs(
            attn_metadata,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            topk_indices_decode=topk_indices_decode,
            actual_seq_lengths_query_decode=actual_seq_lengths_query_decode,
            actual_seq_lengths_key_decode=actual_seq_lengths_key_decode,
        )
        topk_head_count = topk_indices_decode.shape[1]
        topk = topk_indices_decode.shape[2]
        if topk_head_count != 1:
            raise ValueError(f"external fused_overlap planner requires one TopK head, got {topk_head_count}")
        runtime_blocks_per_row = max(cdiv(topk, self.block_size), 1)
        cache_blocks_per_row = self.lru_resident_capacity // self.block_size
        if runtime_blocks_per_row > cache_blocks_per_row:
            raise RuntimeError(
                "fused_overlap topk exceeds selection buffer capacity: "
                f"topk={topk} runtime_blocks_per_row={runtime_blocks_per_row} "
                f"resident_capacity={self.lru_resident_capacity} block_size={self.block_size}"
            )

        full_kv_cache_cpu, full_k_rope_cpu = manager.get_fused_overlap_cpu_kv_inputs(layer_name)
        full_kv_cache = self._flatten_pa_cache(full_kv_cache_cpu).contiguous()
        full_k_rope = self._flatten_pa_cache(full_k_rope_cpu).contiguous()
        full_kv_block_table = common_inputs.full_kv_block_table
        full_kv_actual_seq = common_inputs.full_kv_actual_seq
        full_q_actual_seq = common_inputs.full_q_actual_seq

        layer_id = manager._get_offload_layer_id(layer_name)
        selection_row_count = max(self.max_num_topk_rows, num_tokens) * topk_head_count
        selection_kv_cache = self._flatten_selection_buffer(
            manager.topk_buffers_k[layer_id],
            row_count=selection_row_count,
            blocks_per_row=cache_blocks_per_row,
            name="selection_kv_cache",
        )
        selection_k_rope = self._flatten_selection_buffer(
            manager.topk_buffers_v[layer_id],
            row_count=selection_row_count,
            blocks_per_row=cache_blocks_per_row,
            name="selection_k_rope",
        )
        (
            selection_block_table,
            selection_block_status,
            selection_membership_map,
            last_req_ids,
        ) = self._ensure_fused_overlap_selection_state(
            token_count=num_tokens,
            topk_head_count=topk_head_count,
            topk=topk,
            cache_blocks_per_row=cache_blocks_per_row,
            device=ql_nope_decode.device,
        )
        external_plan_prepared = manager.prepare_fused_overlap_external_plan(
            layer_name=layer_name,
            num_tokens=num_tokens,
            topk_indices_npu=topk_indices_decode.squeeze(1),
            req_ids_npu=common_inputs.current_req_ids,
            stable_prefix_lens_npu=common_inputs.stable_prefix_lens,
            visible_seq_lens_npu=full_kv_actual_seq,
            selection_membership_map=selection_membership_map,
            capturing=get_forward_context().capturing,
            skip_topk=self.skip_topk,
        )
        if not external_plan_prepared:
            self._invalidate_fused_overlap_selection_rows(
                selection_block_status,
                selection_membership_map,
                last_req_ids,
                attn_metadata,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                topk_count=topk,
                seq_lens=actual_seq_lengths_key_decode,
                cum_query_lens=actual_seq_lengths_query_decode,
            )

        fused_query = torch.cat([ql_nope_decode, q_pe_decode], dim=-1).contiguous()
        fused_inputs = {
            "query": fused_query,
            "selection_k_rope": selection_k_rope,
            "selection_kv_cache": selection_kv_cache,
            "selection_kv_block_table": selection_block_table,
            "selection_kv_block_status": selection_block_status,
            "selection_membership_map": selection_membership_map,
            "selection_topk_indices": topk_indices_decode,
            "full_k_rope": full_k_rope,
            "full_kv_cache": full_kv_cache,
            "full_kv_block_table": full_kv_block_table,
            "full_kv_actual_seq": full_kv_actual_seq,
            "full_q_actual_seq": full_q_actual_seq,
            "scale_value": self.scale,
            "sparse_block_size": 1,
            "selection_topk_block_size": 1,
            "layout_query": "TND",
            "layout_kv": "PA_BSND",
            "sparse_mode": 3,
        }
        manager.inject_current_kv_into_selection(
            layer_name=layer_name,
            num_tokens=num_tokens,
            selection_kv_cache=selection_kv_cache,
            selection_k_rope=selection_k_rope,
            capturing=get_forward_context().capturing,
        )
        attn_output = fused_op(**fused_inputs)
        attn_output = attn_output[..., : ql_nope_decode.shape[-1]].contiguous()
        manager.wait_for_current_kv_writeback(get_forward_context().capturing)
        return attn_output

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        num_decodes = int(getattr(attn_metadata, "num_decodes", 0) or 0)
        num_decode_tokens = int(getattr(attn_metadata, "num_decode_tokens", 0) or 0)
        num_prefills = int(getattr(attn_metadata, "num_prefills", 0) or 0)
        layer_name = self._offload_layer_name()

        if num_decode_tokens == 0:
            # Pure prefill batch (colocate debug only).
            _check_device_kv_cache_exist()
            return super()._execute_sparse_flash_attention_process(
                ql_nope,
                q_pe,
                kv_cache,
                topk_indices,
                attn_metadata,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table=block_table,
            )

        if attn_metadata.req_ids_tensor is None or attn_metadata.token_to_req is None:
            raise RuntimeError("Sparse KV offload requires req_ids_tensor/token_to_req metadata")

        decode_attn_output = self._execute_fused_overlap_offload_decode(
            ql_nope[:num_decode_tokens],
            q_pe[:num_decode_tokens],
            topk_indices[:num_decode_tokens],
            attn_metadata,
            actual_seq_lengths_query[:num_decodes],
            actual_seq_lengths_key[:num_decodes],
            layer_name,
            output_tokens=(
                ql_nope.shape[0]
                if num_prefills == 0 and self.lookup_backend in ("turbo_lookup", "fused_lookup_update")
                else 0
            ),
        )
        if num_prefills == 0:
            return self._pad_to_input_tokens(decode_attn_output, ql_nope.shape[0])
        _check_device_kv_cache_exist()
        prefill_query_offset = actual_seq_lengths_query[num_decodes - 1]
        prefill_query_lens = actual_seq_lengths_query[num_decodes:] - prefill_query_offset
        prefill_block_table = attn_metadata.block_table[num_decodes : num_decodes + num_prefills]
        prefill_attn_output = super()._execute_sparse_flash_attention_process(
            ql_nope[num_decode_tokens:],
            q_pe[num_decode_tokens:],
            kv_cache,
            topk_indices[num_decode_tokens:],
            attn_metadata,
            prefill_query_lens,
            actual_seq_lengths_key[num_decodes:],
            block_table=prefill_block_table,
        )
        attn_output = torch.cat([decode_attn_output, prefill_attn_output], dim=0)
        return self._pad_to_input_tokens(attn_output, ql_nope.shape[0])
