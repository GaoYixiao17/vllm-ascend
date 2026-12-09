import typing
from dataclasses import dataclass
from math import gcd
from zlib import adler32

import numpy as np
import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.utils import CpuGpuBuffer

from vllm_ascend.ascend_config import SparseKVOffloadConfig, get_ascend_config
from vllm_ascend.attention.utils import get_sfa_qsfa_packed_head_dim
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import (
    DSA_FREE_HEAD_SEGMENT_STRIDE,
    DsaPlanBackend,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import (
    DSA_RESIDENT_SLOTS as DSA_RESIDENT_SLOTS,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import (
    DSA_TOPK as DSA_TOPK,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import (
    DsaPlan as _NpuFusedPlan,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import (
    _npu_cache_geometry as _npu_cache_geometry,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import (
    _npu_index_capacity as _npu_index_capacity,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import (
    _npu_layer_groups as _npu_layer_groups,
)
from vllm_ascend.utils import AscendDeviceType, enable_sparse_kv_offload_custom_op, get_ascend_device_type

# Main BF16 or packed C8 cache:
# [k_cache, v_cache, k_cache_cpu, v_cache_cpu, topk_buffer_k, topk_buffer_v].
# Packed C8 stores the complete main KV row in K and uses an empty V tensor.
# Sparse LI C8 indexer caches remain device-resident and are registered separately.
_MEMFABRIC_COPY_ALIGNMENT_BYTES = 32

OFFLOAD_KV_CACHE_TUPLE_LEN = 6
OFFLOAD_K_CACHE_NPU_INDEX = 0
OFFLOAD_V_CACHE_NPU_INDEX = 1
OFFLOAD_K_CACHE_CPU_INDEX = 2
OFFLOAD_V_CACHE_CPU_INDEX = 3
OFFLOAD_TOPK_BUFFER_K_INDEX = 4
OFFLOAD_TOPK_BUFFER_V_INDEX = 5

_COMPACT_READY_WIDTH = 2096
_FULL_READY_WIDTH = 16400

FSA_EXTERNAL_PLAN_READY_MARKER = 0x5A45
FSA_PAIRED_SELECTION_COPY_MARKER = 0x5A56
FSA_SELECTION_MEMBERSHIP_MAP_INT16_COUNT = 16376
FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT = 16
FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT = 8
FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT = (
    (FSA_SELECTION_MEMBERSHIP_MAP_INT16_COUNT + FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT - 1)
    // FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
    * FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
)
FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT = (
    (
        FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT
        + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT
        + FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
        - 1
    )
    // FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
    * FSA_SELECTION_MEMBERSHIP_ALIGNMENT_INT16_COUNT
)
FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS = (
    FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT
)


FSA_MEMBERSHIP_READY_MARKER = 0x5A4D
FSA_DIRECT_SELECTION_MARKER = 0x5A44
FSA_EXTERNAL_PLAN_OFFSET = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - DSA_TOPK


_SUBSCRIBED_COMPUTE_STREAMS: set[object] = set()
_SPARSE_KV_OFFLOAD_OPS = None
_SPARSE_KV_OFFLOAD_OP_NAMES = (
    "sparse_kv_warmup_lru_resident_threads",
    "sparse_kv_lru_resident_compact",
    "sparse_kv_lru_resident_compact_with_plan_stable_rows",
    "sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows",
    "sparse_kv_compute_lru_resident_addrs",
    "sparse_kv_restore_bfloat16_tensor",
    "sparse_kv_restore_int16_tensor",
)


def get_subscribed_compute_streams() -> set:
    return _SUBSCRIBED_COMPUTE_STREAMS


def _sparse_kv_ops():
    global _SPARSE_KV_OFFLOAD_OPS
    if _SPARSE_KV_OFFLOAD_OPS is not None:
        return _SPARSE_KV_OFFLOAD_OPS
    if not enable_sparse_kv_offload_custom_op():
        raise RuntimeError("Sparse KV offload requires custom ops to be enabled.")

    missing_ops = [name for name in _SPARSE_KV_OFFLOAD_OP_NAMES if not hasattr(torch.ops._C_ascend, name)]
    if missing_ops:
        raise RuntimeError(
            "Sparse KV offload requires _C_ascend sparse KV ops, "
            f"missing={missing_ops}. Rebuild vllm_ascend_C with Atlas A3 support."
        )
    _SPARSE_KV_OFFLOAD_OPS = torch.ops._C_ascend
    return _SPARSE_KV_OFFLOAD_OPS


def allocate_kv_offload_topk_buffer_pair(
    vllm_config: VllmConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    decode_width = 1
    if vllm_config.speculative_config is not None:
        decode_width += vllm_config.speculative_config.num_speculative_tokens

    topk_buffer_size = sparse_kv_offload_config.topk_buffer_size
    num_kv_heads = 1  # sparse kv offload only support sfa(mla) now.
    k_dim = vllm_config.model_config.hf_text_config.kv_lora_rank
    v_dim = vllm_config.model_config.hf_text_config.qk_rope_head_dim
    max_num_topk_rows = min(
        vllm_config.scheduler_config.max_num_batched_tokens,
        vllm_config.scheduler_config.max_num_seqs * decode_width,
    )
    if sparse_kv_offload_config.lookup_backend in ("turbo_lookup", "fused_lookup_update"):
        _, _, topk_buffer_size = _npu_cache_geometry(
            vllm_config, vllm_config.cache_config.block_size, sparse_kv_offload_config.lookup_backend
        )
        max_num_topk_rows = vllm_config.scheduler_config.max_num_seqs
    cache_dtype = torch.bfloat16
    if vllm_config.cache_config.cache_dtype in ("int8", "fp8"):
        k_dim = get_sfa_qsfa_packed_head_dim(k_dim, v_dim)
        v_dim = 0
        cache_dtype = torch.int8 if vllm_config.cache_config.cache_dtype == "int8" else torch.float8_e4m3fn
    topk_buffer_k_size_bytes = max_num_topk_rows * topk_buffer_size * num_kv_heads * k_dim * cache_dtype.itemsize
    topk_buffer_v_size_bytes = max_num_topk_rows * topk_buffer_size * num_kv_heads * v_dim * cache_dtype.itemsize
    # NOTE make sure to allocate k+v together and split them after allocate.
    # Refer to the comment in empty_aligned_int8_cpu_tensors for reason.
    topk_buffer_raw = torch.empty([topk_buffer_k_size_bytes + topk_buffer_v_size_bytes], dtype=torch.int8, device="npu")
    topk_buffer_k = (
        topk_buffer_raw[:topk_buffer_k_size_bytes]
        .view(cache_dtype)
        .view([max_num_topk_rows, topk_buffer_size, num_kv_heads, k_dim])
    )
    topk_buffer_v = (
        topk_buffer_raw[topk_buffer_k_size_bytes : topk_buffer_k_size_bytes + topk_buffer_v_size_bytes]
        .view(cache_dtype)
        .view([max_num_topk_rows, topk_buffer_size, num_kv_heads, v_dim])
    )
    return (topk_buffer_k, topk_buffer_v)


def allocate_kv_offload_topk_profile_buffers(
    kv_cache_spec: dict[str, KVCacheSpec],
    vllm_config: VllmConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    num_offload_layers = sum(bool(getattr(spec, "store_on_host", False)) for spec in kv_cache_spec.values())
    if num_offload_layers == 0:
        raise RuntimeError("Sparse KV offload profile did not find any host-resident SFA KV cache layers.")

    buffers = [
        allocate_kv_offload_topk_buffer_pair(vllm_config, sparse_kv_offload_config) for _ in range(num_offload_layers)
    ]
    if getattr(sparse_kv_offload_config, "transfer_backend", "memfabric") == "urma_fused":
        # Native SQ/CQ storage is outside the torch allocator. Reserve its
        # equivalent during profiling, together with persistent IO metadata.
        pools = vllm_config.scheduler_config.max_num_seqs
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        capacity = 1 << (max(max_tokens, 4 * num_offload_layers * pools, 2) - 1).bit_length()
        aivs = sparse_kv_offload_config.urma_config.get("aivs", 8)
        transport_bytes = aivs * 3 * 1024 * 1024 + capacity * 8 * 7 + 65536
        buffers.append((torch.empty(transport_bytes, dtype=torch.uint8, device="npu"), buffers[0][1].new_empty(0)))
    if sparse_kv_offload_config.lookup_backend in ("turbo_lookup", "fused_lookup_update"):
        names = [name for name, spec in kv_cache_spec.items() if getattr(spec, "store_on_host", False)]
        groups = set(_npu_layer_groups(names, vllm_config.model_config).values())
        width, slots, _ = _npu_cache_geometry(
            vllm_config, vllm_config.cache_config.block_size, sparse_kv_offload_config.lookup_backend
        )
        pools = vllm_config.scheduler_config.max_num_seqs
        fused = sparse_kv_offload_config.lookup_backend == "fused_lookup_update"
        state_bytes = (
            len(groups)
            * pools
            * (
                _npu_index_capacity(vllm_config.model_config.max_model_len, sparse_kv_offload_config.lookup_backend)
                + slots
                + (DSA_TOPK if fused else width * DSA_TOPK)
                + (DSA_FREE_HEAD_SEGMENT_STRIDE if fused else width * 2 * DSA_FREE_HEAD_SEGMENT_STRIDE)
            )
            * torch.int32.itemsize
        )
        # Lookup outputs, padded inputs and the external plan coexist through
        # all followers. Account a conservative full-size workspace per group.
        rows = min(vllm_config.scheduler_config.max_num_batched_tokens, pools * width)
        workspace_bytes = len(groups) * (
            pools * width * (DSA_TOPK * 4 + 8) * torch.int32.itemsize
            + rows
            * (
                FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT * torch.int16.itemsize
                + (DSA_TOPK * 2 + 32) * torch.int32.itemsize
            )
        )
        buffers.append(
            (
                torch.empty(state_bytes, dtype=torch.int8, device="npu"),
                torch.empty(workspace_bytes, dtype=torch.int8, device="npu"),
            )
        )
        if getattr(sparse_kv_offload_config, "transfer_backend", "memfabric") == "kvio":
            from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import estimate_workspace_bytes

            # Reserve fixed descriptors/ready/MR metadata during profiling.
            # The remote segment itself is variable-sized and charged once
            # per block by plan_sparse_kv_offload_memory, not allocated here.
            # Fixed native SQ + two CQ rings, plus bounded ingress staging.
            native_overhead = sparse_kv_offload_config.kvio_urma_aivs * 3 * (1 << 20)
            native_overhead += 4096 * max(spec.head_size * spec.dtype.itemsize for spec in kv_cache_spec.values())
            buffers.append(
                (
                    torch.empty(
                        estimate_workspace_bytes(rows, num_offload_layers, pools) + native_overhead,
                        dtype=torch.int8,
                        device="npu",
                    ),
                    torch.empty(0, device="npu"),
                )
            )
        if getattr(
            sparse_kv_offload_config, "attention_backend", "sfa_offload"
        ) == "npu_fused_sparse_attention_overlap" and not getattr(sparse_kv_offload_config, "use_gather_sfa", False):
            legacy_bytes = rows * FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT * torch.int16.itemsize
            buffers.append((torch.empty(legacy_bytes, dtype=torch.int8, device="npu"), torch.empty(0, device="npu")))
        if sparse_kv_offload_config.prefetch_indexshare_kv or sparse_kv_offload_config.use_gather_sfa:
            from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_prefetch import indexshare_plan_width

            followers = (
                max(len(group) - 1 for group in groups) if sparse_kv_offload_config.prefetch_indexshare_kv else 0
            )
            ready_plans = followers + int(sparse_kv_offload_config.use_gather_sfa)
            workspace = (
                ready_plans
                * rows
                * indexshare_plan_width(sparse_kv_offload_config.lookup_backend)
                * torch.int16.itemsize
            )
            buffers.append((torch.empty(workspace, dtype=torch.int8, device="npu"), torch.empty(0, device="npu")))
        if sparse_kv_offload_config.enable_prefetch_with_hidden_states:
            # Prediction and exact plans coexist until the target leader joins.
            prediction_bytes = (
                len(groups)
                * rows
                * (
                    (DSA_TOPK + 48) * torch.int16.itemsize * 2
                    + DSA_TOPK * torch.int32.itemsize
                    + vllm_config.model_config.hf_text_config.hidden_size * torch.bfloat16.itemsize * 8
                )
            )
            buffers.append(
                (torch.empty(prediction_bytes, dtype=torch.int8, device="npu"), torch.empty(0, device="npu"))
            )
    buffer_bytes = sum(tensor.numel() * tensor.element_size() for buffer_pair in buffers for tensor in buffer_pair)
    logger.info_once(
        "Sparse KV offload reserved %.2f GiB of KV offload topk buffers across %d layers for profile run.",
        buffer_bytes / (1 << 30),
        num_offload_layers,
    )
    return buffers


_CPU_CACHE_ALIGNMENT = 2 * 1024 * 1024
# Worst-case 2 MiB-alignment waste per host layer (see empty_aligned_int8_cpu_tensors):
# 1x for rounding the raw buffer base address up to the alignment boundary, plus 1x tail
# padding for each of the two aligned tensors (k_cache_cpu, v_cache_cpu) whose sizes are
# rounded up to whole alignment chunks.
_CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER = 3 * _CPU_CACHE_ALIGNMENT
_VLLM_NULL_BLOCK_COUNT = 1


def _memfabric_offload():
    # MemFabric may provision AICPU kernels when imported. Load only for an
    # enabled local offload path and preserve its original failure as the cause.
    try:
        from memfabric_hybrid import offload
    except Exception as exc:
        raise RuntimeError("Sparse KV offload requires a working memfabric_hybrid.offload installation") from exc
    return offload


def empty_aligned_int8_cpu_tensors(
    sizes: list[int],
    alignment: int = _CPU_CACHE_ALIGNMENT,
    *,
    allocator: typing.Callable | None = None,
) -> list[torch.Tensor]:
    """
    Allocate multiple int8 tensors with specified sizes,
    each aligned to specified alignment,
    and minimize the gap between each tensor's data_ptr.
    This is used for GLM-5.2 indexer reuse optimize:
    make sure that delta_k_cache_addrs and delta_v_cache_addrs
    between each two layers are the same,
    so we only need to add one delta_addr to the addr tensor of sparse_copy
    without need to mask k and v separately.
    Same reason that we allocate topk_buffer_k & topk_buffer_v together.
    """
    chunk_nums = [cdiv(size, alignment) for size in sizes]
    total_chunk_num = 1 + sum(chunk_nums)
    allocate = _memfabric_offload().empty if allocator is None else allocator
    raw_tensor = allocate([total_chunk_num * alignment], dtype=torch.int8, pin_memory=True)
    base_addr = raw_tensor.data_ptr()
    if base_addr % alignment:
        base_addr = (base_addr // alignment + 1) * alignment
    base_offset = base_addr - raw_tensor.data_ptr()
    allocate_tensors = []
    for size, chunk_num in zip(sizes, chunk_nums):
        allocate_tensors.append(raw_tensor[base_offset : base_offset + size])
        base_offset += chunk_num * alignment
    return allocate_tensors


@dataclass(frozen=True)
class SparseKVOffloadMemoryBudget:
    npu_limit_blocks: int
    dram_limit_blocks: int
    workload_limit_blocks: int
    final_num_blocks: int
    final_planner_bytes: int
    planned_host_bytes: int
    planned_device_bytes: int
    host_alignment_reserve_bytes: int
    limiting_factor: str


def _split_host_device_kv_specs(
    kv_cache_spec: dict[str, KVCacheSpec],
) -> tuple[list[KVCacheSpec], list[KVCacheSpec]]:
    if not kv_cache_spec:
        raise ValueError("Sparse KV offload requires a non-empty kv_cache_spec")
    host_specs: list[KVCacheSpec] = []
    device_specs: list[KVCacheSpec] = []
    for spec in kv_cache_spec.values():
        if getattr(spec, "store_on_host", False):
            host_specs.append(spec)
        else:
            device_specs.append(spec)
    if not host_specs:
        raise ValueError("Sparse KV offload requires at least one host KV cache spec")
    if not device_specs:
        raise ValueError("Sparse KV offload requires at least one device KV cache spec")
    block_sizes = {spec.block_size for spec in host_specs + device_specs}
    if len(block_sizes) != 1:
        raise ValueError(f"Sparse KV offload memory planning requires one shared block size, got {sorted(block_sizes)}")
    return host_specs, device_specs


def plan_sparse_kv_offload_memory(
    kv_cache_spec: dict[str, KVCacheSpec],
    vllm_config: VllmConfig,
    available_device_memory_bytes: int,
    dram_limit_bytes: int,
    keep_device_kv_cache: bool,
    sparse_kv_offload_config=None,
) -> SparseKVOffloadMemoryBudget:
    """Bound sparse KV offload blocks by NPU, DRAM, and active demand."""
    host_specs, device_specs = _split_host_device_kv_specs(kv_cache_spec)
    host_page_size_bytes = sum(spec.page_size_bytes for spec in host_specs)
    device_page_size_bytes = sum(spec.page_size_bytes for spec in device_specs)
    total_page_size_bytes = host_page_size_bytes + device_page_size_bytes
    # Compact UBC addressing retains offset and size for every remote plane
    # block. Reserve both MLA planes (packed C8 uses only one) before profiling
    # turns the remaining HBM into the final number of model blocks.
    if (
        getattr(sparse_kv_offload_config, "transfer_backend", "memfabric") == "kvio"
        and getattr(sparse_kv_offload_config, "kvio_runtime", "ubc") == "ubc"
    ):
        device_page_size_bytes += len(host_specs) * 2 * 2 * torch.int64.itemsize

    host_alignment_reserve_bytes = len(host_specs) * _CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER
    usable_dram_bytes = max(dram_limit_bytes - host_alignment_reserve_bytes, 0)
    dram_limit_blocks = usable_dram_bytes // host_page_size_bytes

    npu_page_size_bytes = total_page_size_bytes if keep_device_kv_cache else device_page_size_bytes
    npu_limit_blocks = max(available_device_memory_bytes, 0) // npu_page_size_bytes

    max_blocks_per_request = max(
        cdiv(
            spec.max_memory_usage_bytes(vllm_config),
            spec.page_size_bytes,
        )
        for spec in host_specs + device_specs
    )
    workload_limit_blocks = max_blocks_per_request * vllm_config.scheduler_config.max_num_seqs + _VLLM_NULL_BLOCK_COUNT

    limits = {
        "npu": npu_limit_blocks,
        "dram": dram_limit_blocks,
        "workload": workload_limit_blocks,
    }
    if dram_limit_blocks < npu_limit_blocks:
        logger.warning_once(
            "Sparse KV offload: host DRAM budget allows only %d KV blocks while NPU "
            "memory could hold %d, so batch size / max_model_len capacity is limited "
            "by host memory. Consider increasing sparse_kv_offload_config."
            "dram_size_per_dp_GB (current budget %.2f GiB) to use more of the NPU "
            "capacity.",
            dram_limit_blocks,
            npu_limit_blocks,
            dram_limit_bytes / (1 << 30),
        )
    limiting_factor = min(limits, key=lambda name: limits[name])
    final_num_blocks = limits[limiting_factor]
    final_planner_bytes = final_num_blocks * total_page_size_bytes
    planned_host_bytes = final_num_blocks * host_page_size_bytes
    planned_device_bytes = final_num_blocks * npu_page_size_bytes
    return SparseKVOffloadMemoryBudget(
        npu_limit_blocks=npu_limit_blocks,
        dram_limit_blocks=dram_limit_blocks,
        workload_limit_blocks=workload_limit_blocks,
        final_num_blocks=final_num_blocks,
        final_planner_bytes=final_planner_bytes,
        planned_host_bytes=planned_host_bytes,
        planned_device_bytes=planned_device_bytes,
        host_alignment_reserve_bytes=host_alignment_reserve_bytes,
        limiting_factor=limiting_factor,
    )


def get_sparse_kv_offload_cpu_pool_size_bytes(
    kv_cache_config: KVCacheConfig,
) -> int:
    """Return a safe upper bound for aligned host KV allocations."""
    layer_specs: dict[str, KVCacheSpec] = {}
    for group in kv_cache_config.kv_cache_groups:
        if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs):
            layer_specs.update(group.kv_cache_spec.kv_cache_specs)
        else:
            layer_specs.update((layer_name, group.kv_cache_spec) for layer_name in group.layer_names)
    host_specs = [spec for spec in layer_specs.values() if getattr(spec, "store_on_host", False)]
    if not host_specs:
        raise ValueError("Sparse KV offload requires host-resident KV cache specs")
    raw_host_bytes = kv_cache_config.num_blocks * sum(spec.page_size_bytes for spec in host_specs)
    alignment_reserve_bytes = len(host_specs) * _CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER
    return raw_host_bytes + alignment_reserve_bytes


def allocate_kv_cache_tensors_for_sparse_kv_offload(
    k_tensor_size: int,
    v_tensor_size: int,
    alignment: int,
    tp_rank: int,
    keep_device_kv_cache: bool,
    npu_kv_cache_allocate_func: typing.Callable,
    transfer_backend: str = "memfabric",
):
    sparse_config = get_ascend_config().sparse_kv_offload_config
    if transfer_backend == "urma_fused":
        k_tensor_cpu = torch.empty(k_tensor_size, dtype=torch.int8, device="meta")
        v_tensor_cpu = torch.empty(v_tensor_size, dtype=torch.int8, device="meta")
    elif tp_rank == 0 and sparse_config.transfer_backend == "kvio":
        # Geometry only: real KV storage lives in the exported remote MR.
        k_tensor_cpu = torch.empty(k_tensor_size, dtype=torch.int8, device="meta")
        v_tensor_cpu = torch.empty(v_tensor_size, dtype=torch.int8, device="meta")
    elif tp_rank == 0:
        [k_tensor_cpu, v_tensor_cpu] = empty_aligned_int8_cpu_tensors(
            [k_tensor_size, v_tensor_size],
            alignment,
        )
    else:
        k_tensor_cpu = None
        v_tensor_cpu = None

    if keep_device_kv_cache:
        k_tensor = npu_kv_cache_allocate_func(
            k_tensor_size,
            alignment,
        )
        # Packed C8 stores KV in K and has no separate V allocation.
        v_tensor = npu_kv_cache_allocate_func(v_tensor_size, alignment) if v_tensor_size else k_tensor.new_empty((0,))
    else:
        k_tensor = None
        v_tensor = None

    return (k_tensor, v_tensor, k_tensor_cpu, v_tensor_cpu, k_tensor_size + v_tensor_size)


def reshape_kv_cache_tensors_for_sparse_kv_offload(
    raw_cache_tensors: tuple,
    current_kv_cache_spec: AttentionSpec,
    attn_backend: type[AttentionBackend],
    tp_rank: int,
    vllm_config: VllmConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
):
    raw_k_tensor, raw_v_tensor, raw_k_tensor_cpu, raw_v_tensor_cpu, sum_page_size_bytes = raw_cache_tensors
    assert sum_page_size_bytes % current_kv_cache_spec.page_size_bytes == 0
    num_blocks = sum_page_size_bytes // current_kv_cache_spec.page_size_bytes
    kv_cache_shape = attn_backend.get_kv_cache_shape(
        num_blocks,
        current_kv_cache_spec.block_size,
        current_kv_cache_spec.num_kv_heads,
        current_kv_cache_spec.head_size,
    )
    mla_num_blocks, mla_block_size, num_kv_heads, _ = kv_cache_shape
    k_dim = vllm_config.model_config.hf_text_config.kv_lora_rank
    v_dim = vllm_config.model_config.hf_text_config.qk_rope_head_dim
    if getattr(current_kv_cache_spec, "cache_sparse_sfa_c8", False):
        k_dim, v_dim = current_kv_cache_spec.head_size, 0
    k_shape = (
        mla_num_blocks,
        mla_block_size,
        num_kv_heads,
        k_dim,
    )
    v_shape = (
        mla_num_blocks,
        mla_block_size,
        num_kv_heads,
        v_dim,
    )
    k_cache_dtype = v_cache_dtype = current_kv_cache_spec.dtype

    k_cache = raw_k_tensor.view(k_cache_dtype).view(k_shape) if raw_k_tensor is not None else None
    v_cache = raw_v_tensor.view(v_cache_dtype).view(v_shape) if raw_v_tensor is not None else None

    if tp_rank == 0 or getattr(sparse_kv_offload_config, "transfer_backend", "memfabric") == "urma_fused":
        k_cache_cpu = raw_k_tensor_cpu.view(k_cache_dtype).view(k_shape)
        v_cache_cpu = raw_v_tensor_cpu.view(v_cache_dtype).view(v_shape)
    else:
        k_cache_cpu = None
        v_cache_cpu = None

    topk_buffer_k, topk_buffer_v = allocate_kv_offload_topk_buffer_pair(vllm_config, sparse_kv_offload_config)
    return (k_cache, v_cache, k_cache_cpu, v_cache_cpu, topk_buffer_k, topk_buffer_v)


def update_sparse_kv_offload_metadata(
    num_tokens: int,
    num_reqs: int,
    num_tokens_padded: int,
    num_reqs_padded: int,
    req_ids: list[str],
    query_start_loc: CpuGpuBuffer,
    offload_req_ids_tensor: CpuGpuBuffer,
    offload_token_to_req: CpuGpuBuffer,
) -> torch.Tensor:
    """Populate per-request identity tensors for the Sparse KV offload LRU.

    Request ids are adler32 hashes of the scheduler request id,
    rows are reset whenever the occupying request changes.
    """
    offload_req_ids_tensor.np[:num_reqs_padded].fill(0)
    effective_num_reqs = min(num_reqs, len(req_ids))
    req_id_values = np.asarray(
        [
            adler32(req_id.encode("utf-8")) if isinstance(req_id, str) else row + 1
            for row, req_id in enumerate(req_ids[:effective_num_reqs])
        ],
        dtype=np.int64,
    )
    manager = _SPARSE_KV_OFFLOAD_MANAGER
    if manager is not None and manager.lookup_backend in ("turbo_lookup", "fused_lookup_update"):
        req_id_values = np.asarray(manager.assign_npu_request_pools(req_ids[:effective_num_reqs]), dtype=np.int64)
    offload_req_ids_tensor.np[:effective_num_reqs] = req_id_values
    offload_req_ids_tensor.copy_to_gpu(num_reqs_padded)

    query_start_loc_cpu = query_start_loc.cpu[: num_reqs + 1]
    query_lens = np.diff(query_start_loc_cpu.numpy()).astype(np.int32, copy=False)
    token_to_req = np.repeat(np.arange(num_reqs, dtype=np.int32), query_lens)
    if token_to_req.shape[0] < num_tokens:
        raise RuntimeError(
            "KV offload token_to_req metadata is shorter than the scheduled token batch: "
            f"metadata={token_to_req.shape[0]}, tokens={num_tokens}"
        )
    offload_token_to_req.np[:num_tokens] = token_to_req[:num_tokens]
    if num_tokens_padded > num_tokens:
        offload_token_to_req.np[num_tokens:num_tokens_padded].fill(0)
    offload_token_to_req.copy_to_gpu(num_tokens_padded)
    # Keep a per-batch snapshot; the reusable pinned request buffer can be
    # overwritten by asynchronous preparation of the next batch.
    return torch.from_numpy(req_id_values)


def prepare_sparse_kv_offload_mtp_dummy_metadata(
    num_tokens: int,
    num_reqs: int,
    query_start_loc_cpu: torch.Tensor,
    req_ids_buffer: CpuGpuBuffer,
    token_to_req_buffer: CpuGpuBuffer,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not get_ascend_config().sparse_kv_offload_config.enabled:
        return None, None
    if req_ids_buffer is None or token_to_req_buffer is None:
        raise RuntimeError("Sparse KV offload metadata buffers are not initialized")

    query_lens = np.diff(query_start_loc_cpu[: num_reqs + 1].numpy()).astype(np.int32, copy=False)
    token_to_req = np.repeat(np.arange(num_reqs, dtype=np.int32), query_lens)
    if token_to_req.shape[0] < num_tokens:
        token_to_req = np.pad(token_to_req, (0, num_tokens - token_to_req.shape[0]))

    req_ids_buffer.np[:num_reqs] = np.arange(1, num_reqs + 1, dtype=np.int64)
    req_ids_buffer.copy_to_gpu(num_reqs)
    token_to_req_buffer.np[:num_tokens] = token_to_req[:num_tokens]
    token_to_req_buffer.copy_to_gpu(num_tokens)
    return (
        req_ids_buffer.gpu[:num_reqs],
        token_to_req_buffer.gpu[:num_tokens],
    )


class SparseKVOffloadManager:
    """
    Manage sparse KV offload without changing scheduler allocation rules.

    Host storage extends the available KV capacity for longer contexts or
    larger decode batches. Block tables and slot mappings remain scheduler-owned.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        sparse_kv_offload_config: SparseKVOffloadConfig,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.sparse_kv_offload_config = sparse_kv_offload_config
        self.urma_storage = None

        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config

        self.num_target_layers = model_config.get_num_layers(parallel_config)
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_group = get_tp_group()
        self.block_size = self._infer_group_block_sizes(self.kv_cache_config)
        self.topk_buffer_size = sparse_kv_offload_config.topk_buffer_size
        self.topk = sparse_kv_offload_config.topk
        self.lookup_backend = sparse_kv_offload_config.lookup_backend
        self.native_storage = None
        self.storage_backend = None
        self.transfer_backend = getattr(sparse_kv_offload_config, "transfer_backend", "memfabric")
        self.indexshare_prefetch = None
        self.hidden_state_prefetch = None
        self.npu_width, self.npu_slot_count, self.npu_cache_stride = _npu_cache_geometry(
            vllm_config, self.block_size, self.lookup_backend
        )
        self.npu_pool_capacity = vllm_config.scheduler_config.max_num_seqs

        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        decode_width = 1
        if vllm_config.speculative_config is not None:
            decode_width += vllm_config.speculative_config.num_speculative_tokens
        self.max_num_topk_rows = min(
            self.max_num_tokens,
            self.max_num_reqs * decode_width,
        )
        self.fused_overlap_membership_map: torch.Tensor | None = None
        self.fused_overlap_membership_map_rows = 0
        self.fused_overlap_plan_owner_layer_id: int | None = None
        self.fused_overlap_plan_topk: int | None = None
        self.fused_overlap_plan_num_tokens = 0
        self.fused_overlap_plan_membership_map: torch.Tensor | None = None
        max_block_num = cdiv(self.max_model_len, self.block_size)
        self.block_table_cpu = torch.zeros(
            [self.max_num_reqs, max_block_num],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.block_table_expanded_cpu = torch.empty(
            [self.max_num_topk_rows, max_block_num],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self._npu_runtime = torch_npu.npu

        if self.lookup_backend in ("turbo_lookup", "fused_lookup_update"):
            if not enable_sparse_kv_offload_custom_op():
                raise RuntimeError("NPU sparse offload requires custom ops to be enabled")
            if sparse_kv_offload_config.use_gather_sfa:
                logger.info_once(
                    "Using independent Gather and resident SFA: attention_backend=%s.",
                    sparse_kv_offload_config.attention_backend,
                )
                DsaPlanBackend.validate_operators(
                    self.lookup_backend,
                    use_gather_sfa=True,
                    cache_dtype=vllm_config.cache_config.cache_dtype,
                )
            else:
                DsaPlanBackend.validate_operators(self.lookup_backend, sparse_kv_offload_config.attention_backend)
        else:
            _sparse_kv_ops()

        dram_limit_bytes = int(sparse_kv_offload_config.dram_size_per_dp_GB * (1 << 30))
        planned_pool_size_bytes = get_sparse_kv_offload_cpu_pool_size_bytes(kv_cache_config)
        if planned_pool_size_bytes > dram_limit_bytes:
            raise ValueError(
                "Sparse KV offload planned CPU pool exceeds DRAM limit after "
                "alignment: "
                f"planned={planned_pool_size_bytes / (1 << 30):.2f} GiB, "
                f"limit={sparse_kv_offload_config.dram_size_per_dp_GB} GiB, "
                f"num_blocks={kv_cache_config.num_blocks}"
            )
        actual_pool_size_bytes = min(planned_pool_size_bytes, dram_limit_bytes)
        logger.info(
            "SparseKVOffloadManager starts CPU KV pool initialization: "
            "planned=%.2f GiB, configured_limit=%s GiB, num_blocks=%s.",
            actual_pool_size_bytes / (1 << 30),
            sparse_kv_offload_config.dram_size_per_dp_GB,
            kv_cache_config.num_blocks,
        )
        if getattr(self, "transfer_backend", "memfabric") == "kvio":
            if self.tp_size not in (1, 2, 4, 8):
                raise ValueError("Remote KV storage supports TP sizes 1, 2, 4 or 8")
            self.offload = None
            return
        if getattr(sparse_kv_offload_config, "transfer_backend", "memfabric") == "urma_fused":
            self.offload = None
            return
        self.offload = _memfabric_offload()
        config = self.offload.OffloadConfig()
        config.device_id = torch_npu.npu.current_device()
        config.reserve_size = actual_pool_size_bytes
        config.alloc_size = actual_pool_size_bytes if self.tp_rank == 0 else 0
        config.world_size = self.tp_size
        config.rank_id = self.tp_rank
        config.scene = self.offload.Scene.SHARED
        assert self.offload.initialize(config) == 0, "Sparse KV offload offload.initialize failed."
        self.tp_group.barrier()

    def _warmup_external_lru_planner_threads(self) -> int:
        if self.tp_rank != 0:
            return 0
        warmed_threads = _sparse_kv_ops().sparse_kv_warmup_lru_resident_threads(self.lru_workspace_threads)
        logger.info(
            "Warmed external LRU planner OpenMP team with %s threads",
            warmed_threads,
        )
        return warmed_threads

    def _infer_group_block_sizes(
        self,
        kv_cache_config: KVCacheConfig,
    ) -> int:
        assert len(kv_cache_config.kv_cache_groups) == 1, "Hybrid KV is not supported."
        kv_cache_spec = kv_cache_config.kv_cache_groups[0].kv_cache_spec
        if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
            kv_cache_spec = next(iter(kv_cache_spec.kv_cache_specs.values()))
        return kv_cache_spec.block_size

    @staticmethod
    def _as_cache_tuple(cache_or_caches) -> tuple[torch.Tensor, ...]:
        if isinstance(cache_or_caches, torch.Tensor):
            return (cache_or_caches,)
        return tuple(cache_or_caches)

    def _register_offload_layers(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self.offload_layer_names = [layer_name for layer_name in kv_caches if "indexer" not in layer_name]
        if not self.offload_layer_names:
            raise ValueError("Sparse KV offload did not find SFA KV cache layers.")

        self.num_layers = len(self.offload_layer_names)
        self.layer_name_to_offload_id = {
            layer_name: layer_id for layer_id, layer_name in enumerate(self.offload_layer_names)
        }

        logger.info_once(
            "Sparse KV offload registered %s layers (%s target layers).",
            self.num_layers,
            self.num_target_layers,
        )
        self.mtp_layer_id = self.num_layers - 1 if self.num_layers != self.num_target_layers else -1
        if self.tp_rank == 0:
            preview_layer_names = self.offload_layer_names[:4]
            if len(self.offload_layer_names) > 4:
                preview_layer_names += ["..."] + self.offload_layer_names[-4:]
            logger.info("Sparse KV offload layer names: %s", preview_layer_names)

    def _get_offload_layer_id(self, layer_name: str) -> int:
        layer_id = self.layer_name_to_offload_id.get(layer_name)
        if layer_id is None:
            registered_layers = ", ".join(self.offload_layer_names[:8])
            if len(self.offload_layer_names) > 8:
                registered_layers += ", ..."
            raise KeyError(
                "Sparse KV offload layer is not registered, "
                f"layer_name={layer_name}, registered_layers=[{registered_layers}]"
            )
        return layer_id

    def _restore_offload_tensor(self, ptr, shape, dtype):
        if shape[-1] == 0:
            return torch.empty(shape, dtype=dtype, device="cpu")
        if dtype.itemsize == 1:
            if shape[-1] % 2:
                raise ValueError("Packed C8 row must have an even byte size")
            return self._restore_bfloat16_tensor(ptr, [*shape[:-1], shape[-1] // 2]).view(dtype)
        return self._restore_bfloat16_tensor(ptr, shape)

    def _restore_bfloat16_tensor(self, ptr: int, shape: list[int]) -> torch.Tensor:
        view = _sparse_kv_ops().sparse_kv_restore_bfloat16_tensor(ptr, shape)
        if int(view.data_ptr()) != int(ptr):
            raise RuntimeError(
                "restore_bfloat16_tensor returned a tensor with unexpected data_ptr: "
                f"expected={ptr}, got={view.data_ptr()}"
            )
        if list(view.shape) != list(shape):
            raise RuntimeError(
                f"restore_bfloat16_tensor returned unexpected shape: expected={shape}, got={list(view.shape)}"
            )
        if view.dtype != torch.bfloat16:
            raise RuntimeError(f"restore_bfloat16_tensor returned unexpected dtype: {view.dtype}")
        if not view.is_contiguous():
            raise RuntimeError("restore_bfloat16_tensor requires a contiguous view")
        return view

    def _restore_int16_tensor(self, ptr: int, shape: list[int]) -> torch.Tensor:
        view = _sparse_kv_ops().sparse_kv_restore_int16_tensor(ptr, shape)
        if int(view.data_ptr()) != int(ptr):
            raise RuntimeError(
                "restore_int16_tensor returned a tensor with an unexpected data_ptr: "
                f"expected={ptr}, got={view.data_ptr()}"
            )
        if list(view.shape) != list(shape):
            raise RuntimeError(
                f"restore_int16_tensor returned an unexpected shape: expected={shape}, got={list(view.shape)}"
            )
        if view.dtype != torch.int16:
            raise RuntimeError(f"restore_int16_tensor returned an unexpected dtype: {view.dtype}")
        if not view.is_contiguous():
            raise RuntimeError("restore_int16_tensor requires a contiguous view")
        return view

    def allocate_fused_overlap_membership_map(
        self,
        row_capacity: int,
    ) -> torch.Tensor:
        if row_capacity <= 0:
            raise ValueError(f"mapped membership row capacity must be positive, got {row_capacity}")
        if self.topk >= FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT:
            raise ValueError(
                "SFA sparse topk exceeds external plan storage: "
                f"topk={self.topk} "
                f"control_offset={FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT}"
            )

        if getattr(self, "fused_overlap_membership_map", None) is not None:
            if row_capacity > self.fused_overlap_membership_map_rows:
                raise RuntimeError(
                    "fused_overlap membership storage was allocated for fewer "
                    f"rows: allocated={self.fused_overlap_membership_map_rows}, "
                    f"required={row_capacity}"
                )
            return self.fused_overlap_membership_map

        shape = [row_capacity, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT]
        owner_ptr = torch.zeros(1, dtype=torch.int64, device="npu")
        membership_map = None
        if self.tp_rank == 0:
            membership_map = self.offload.empty(
                [row_capacity * FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT],
                dtype=torch.int16,
                pin_memory=True,
            ).view(shape)
            membership_map.fill_(-1)
            control = membership_map[
                :,
                FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT
                + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT,
            ]
            control[:, 1] = FSA_EXTERNAL_PLAN_READY_MARKER
            control[:, 2] = self.topk
            control[:, 3] = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - self.topk
            control[:, 7] = FSA_PAIRED_SELECTION_COPY_MARKER
            owner_ptr[0] = membership_map.data_ptr()
        self.tp_group.broadcast(owner_ptr, src=0)
        shared_ptr = int(owner_ptr.item())
        if self.tp_rank != 0:
            membership_map = self._restore_int16_tensor(shared_ptr, shape)
        if membership_map is None:
            raise RuntimeError("mapped membership storage was not initialized")
        self.tp_group.barrier()
        self.fused_overlap_membership_map = membership_map
        self.fused_overlap_membership_map_rows = row_capacity
        return membership_map

    def get_fused_overlap_cpu_kv_inputs(
        self,
        layer_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return CPU full KV tensors used by fused_overlap decode.

        On TP0 these are the owned CPU pools; on other ranks they are non-owning
        GVA views restored after broadcast.
        """
        layer_id = self._get_offload_layer_id(layer_name)
        if layer_id >= len(self.k_caches_cpu) or layer_id >= len(self.v_caches_cpu):
            raise RuntimeError(
                "fused_overlap CPU KV views are not registered: "
                f"layer_id={layer_id}, k_len={len(self.k_caches_cpu)}, "
                f"v_len={len(self.v_caches_cpu)}"
            )
        return self.k_caches_cpu[layer_id], self.v_caches_cpu[layer_id]

    def _get_storage_backend(self):
        if getattr(self, "storage_backend", None) is None:
            from .storage_submission import create_backend

            # Allocate stable workspace before Graph capture and backend registration.
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("Storage backend must be initialized before Graph capture")
            width = _COMPACT_READY_WIDTH if self.lookup_backend == "turbo_lookup" else _FULL_READY_WIDTH
            ready = torch.empty(
                (self.max_num_topk_rows, 1, width), dtype=torch.int16, device=self.topk_buffers_k[0].device
            )
            backend = create_backend(self)
            self.storage_ready_plan = ready
            self.storage_backend = backend
        return self.storage_backend

    def gather_kv(self, layer_name, plan, membership, *, consumer_plan=None, purpose="demand"):
        backend = self._get_storage_backend()
        ready = self.storage_ready_plan[: membership.shape[0]] if consumer_plan is None else consumer_plan
        result = backend.gather_async(plan, layer_name, membership, ready, purpose=purpose)
        return result.wait_on(torch_npu.npu.current_stream())

    def gather_kv_async(self, layer_name, plan, membership, *, consumer_plan, purpose="demand"):
        if consumer_plan is None:
            raise ValueError("Async Gather requires a private consumer plan")
        result = self._get_storage_backend().gather_async(plan, layer_name, membership, consumer_plan, purpose=purpose)
        return result.ready_plan, result.completed

    def _initialize_npu_prefetch(self) -> None:
        self._get_storage_backend()
        if self.sparse_kv_offload_config.prefetch_indexshare_kv:
            from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_prefetch import DsaIndexSharePrefetch

            self.indexshare_prefetch = DsaIndexSharePrefetch(self)
        if self.sparse_kv_offload_config.enable_prefetch_with_hidden_states:
            from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_prefetch import DsaHiddenStatePrefetch

            self.hidden_state_prefetch = DsaHiddenStatePrefetch(self)
            self.plan_backend.prediction_targets = frozenset(self.hidden_state_prefetch.targets)

    def close_storage_backend(self) -> None:
        """Drain device submissions before releasing registered storage views."""
        backend = getattr(self, "storage_backend", None)
        if backend is not None:
            backend.close()
        elif self.native_storage is not None:
            self.native_storage.close(unlink=False)
        if self.native_storage is not None:
            self.k_caches_cpu.clear()
            self.v_caches_cpu.clear()

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
    ):
        self._register_offload_layers(kv_caches)

        # register topk_buffer and cpu kv_cache
        self.topk_buffers_k: list[torch.Tensor] = []
        self.topk_buffers_v: list[torch.Tensor] = []
        self.k_caches_cpu: list[torch.Tensor] = []
        self.v_caches_cpu: list[torch.Tensor] = []
        for layer_name in self.offload_layer_names:
            cache_or_caches = self._as_cache_tuple(kv_caches[layer_name])
            tuple_len = len(cache_or_caches)
            if tuple_len not in [OFFLOAD_KV_CACHE_TUPLE_LEN]:
                raise ValueError(
                    f"Sparse KV offload layer {layer_name}: expected tuple length "
                    f"{OFFLOAD_KV_CACHE_TUPLE_LEN}, got {tuple_len}"
                )
            self.topk_buffers_k.append(cache_or_caches[OFFLOAD_TOPK_BUFFER_K_INDEX])
            self.topk_buffers_v.append(cache_or_caches[OFFLOAD_TOPK_BUFFER_V_INDEX])
            if (
                self.tp_rank == 0
                or getattr(self.sparse_kv_offload_config, "transfer_backend", "memfabric") == "urma_fused"
            ):
                self.k_caches_cpu.append(cache_or_caches[OFFLOAD_K_CACHE_CPU_INDEX])
                self.v_caches_cpu.append(cache_or_caches[OFFLOAD_V_CACHE_CPU_INDEX])

        kv_head_num = self.topk_buffers_k[0].size(-2)
        head_dim_k = self.topk_buffers_k[0].size(-1)
        head_dim_v = self.topk_buffers_v[0].size(-1)
        dtype = self.topk_buffers_k[0].dtype
        assert kv_head_num == 1, "Sparse KV offload only support sfa(mla)"
        if dtype not in (torch.bfloat16, torch.int8, torch.float8_e4m3fn):
            raise ValueError("Sparse offload requires BF16 or packed INT8 main KV")
        if dtype in (torch.int8, torch.float8_e4m3fn) and (
            self.lookup_backend not in ("turbo_lookup", "fused_lookup_update") or head_dim_v != 0
        ):
            raise ValueError("Packed C8 offload requires NPU Lookup and one packed main tensor")
        self.token_size_bytes_k = kv_head_num * head_dim_k * dtype.itemsize
        self.token_size_bytes_v = kv_head_num * head_dim_v * dtype.itemsize
        if self.topk_buffer_size % self.block_size != 0:
            raise ValueError(
                "Sparse KV offload topk_buffer_size must be divisible by "
                f"block_size, got {self.topk_buffer_size} and {self.block_size}"
            )

        # D2H uses a separate descriptor set from the shared H2D buffers below.
        # Both prefill (colocate debug only, gated by keep_device_kv_cache)
        # and decode can produce up to max_num_tokens rows.
        d2h_descriptor_rows = self.max_num_tokens * 2
        device = self.topk_buffers_k[0].device
        self.d2h_src_ptrs_npu = torch.empty(d2h_descriptor_rows, dtype=torch.int64, device=device)
        self.d2h_dst_ptrs_npu = torch.empty(d2h_descriptor_rows, dtype=torch.int64, device=device)
        self.d2h_lengths_npu = torch.empty(d2h_descriptor_rows, dtype=torch.int32, device=device)
        self.current_kv_save_stream = torch_npu.npu.Stream()
        self.fused_plan_stream = torch_npu.npu.Stream()
        self.fused_plan_metadata_npu = torch.zeros(
            1 + self.max_num_topk_rows,
            dtype=torch.int32,
            device=device,
        )
        self.fused_plan_status_npu = self.fused_plan_metadata_npu[:1]
        self.fused_plan_current_linear_slots_npu = self.fused_plan_metadata_npu[1:]
        self.current_kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.d2h_size_npu = torch.empty(1, dtype=torch.int32, device=device)
        self.d2h_token_indices_npu = torch.arange(self.max_num_tokens, dtype=torch.int64, device=device)

        pages_per_row = self.topk_buffer_size // self.block_size
        self.current_slots_npu = torch.empty(
            (self.max_num_topk_rows, self.topk),
            dtype=torch.int32,
            device=device,
        )
        self.resident_block_table_npu = torch.arange(
            self.max_num_topk_rows * pages_per_row,
            dtype=torch.int32,
            device=device,
        ).view(self.max_num_topk_rows, pages_per_row)
        self.resident_query_lens_npu = torch.arange(1, self.max_num_topk_rows + 1, dtype=torch.int32, device=device)
        self.resident_seq_lens_npu = torch.full(
            (self.max_num_topk_rows,),
            self.topk_buffer_size,
            dtype=torch.int32,
            device=device,
        )

        # sparse_copy related addrs and buffers
        self.addr_k_bases: list[int] = [t.data_ptr() for t in self.topk_buffers_k]
        self.addr_v_bases: list[int] = [t.data_ptr() for t in self.topk_buffers_v]
        self.gvas_k_bases: list[int] = []
        self.gvas_v_bases: list[int] = []
        self.cpu_block_lens: list[tuple[int, int]] = []
        if getattr(self, "transfer_backend", "memfabric") == "kvio":
            from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import NativeUrmaStorage

            if self.tp_size > 1:
                # Broadcast geometry, never a process-local Host pointer. Each
                # rank registers its own resident HBM against the same remote layout.
                layout = torch.empty((self.num_layers, 2, 4), dtype=torch.int64, device=device)
                if self.tp_rank == 0:
                    layout.copy_(
                        torch.tensor(
                            [[list(k.shape), list(v.shape)] for k, v in zip(self.k_caches_cpu, self.v_caches_cpu)],
                            dtype=torch.int64,
                            device=device,
                        )
                    )
                self.tp_group.broadcast(layout, src=0)
                if self.tp_rank != 0:
                    shapes = layout.cpu().tolist()
                    self.k_caches_cpu = [
                        torch.empty(row[0], dtype=t.dtype, device="meta") for row, t in zip(shapes, self.topk_buffers_k)
                    ]
                    self.v_caches_cpu = [
                        torch.empty(row[1], dtype=t.dtype, device="meta") for row, t in zip(shapes, self.topk_buffers_v)
                    ]
            self.native_storage = NativeUrmaStorage(
                self.offload_layer_names,
                self.topk_buffers_k,
                self.topk_buffers_v,
                self.k_caches_cpu,
                self.v_caches_cpu,
                self.max_num_topk_rows,
                native_config=self.sparse_kv_offload_config,
            )
            self.kvio_stream = torch_npu.npu.Stream()
            for layer_name in self.offload_layer_names:
                remote_k, remote_v = self.native_storage.remote_caches(layer_name)
                # Tail bookkeeping uses this rank's device address: TP1 HBM
                # or the independently registered TP-shared Host mapping.
                addresses = tuple(self.native_storage.remote_address(layer_name, plane) for plane in (0, 1))
                self.gvas_k_bases.append(addresses[0])
                self.gvas_v_bases.append(addresses[1])
                self.cpu_block_lens.append(
                    tuple(t.numel() * t.element_size() // self.kv_cache_config.num_blocks for t in (remote_k, remote_v))
                )
            logger.info(
                "KVIO cold segment: %.3f GiB, storage=%s.",
                self.native_storage.remote_pool_bytes / (1 << 30),
                "remote URMA Host DRAM",
            )
            if self.lookup_backend in ("turbo_lookup", "fused_lookup_update"):
                self._initialize_npu_lookup_states(device)
                self._initialize_tail_pages(device)
                self._initialize_npu_prefetch()
                self._validate_npu_maintain_capability(device)
            return
        if getattr(self.sparse_kv_offload_config, "transfer_backend", "memfabric") == "urma_fused":
            # Remote planes have byte offsets, never process-local Host VAs.
            self.gvas_k_bases = [0] * self.num_layers
            self.gvas_v_bases = [0] * self.num_layers
            self.cpu_block_lens = [
                (self.block_size * self.token_size_bytes_k, self.block_size * self.token_size_bytes_v)
            ] * self.num_layers
        else:
            gvas_k_tensor = torch.zeros([self.num_layers], dtype=torch.int64, device="npu")
            gvas_v_tensor = torch.zeros([self.num_layers], dtype=torch.int64, device="npu")
            cpu_block_lens_tensor = torch.zeros([self.num_layers, 2], dtype=torch.int64, device="npu")
            shape_k_tensor = torch.zeros([4], dtype=torch.int64, device="npu")
            shape_v_tensor = torch.zeros([4], dtype=torch.int64, device="npu")
            if self.tp_rank == 0:
                for layer_id in range(self.num_layers):
                    k_cpu = self.k_caches_cpu[layer_id]
                    v_cpu = self.v_caches_cpu[layer_id]
                    gvas_k_tensor[layer_id] = k_cpu.data_ptr()
                    gvas_v_tensor[layer_id] = v_cpu.data_ptr()
                    cpu_block_lens_tensor[layer_id, 0] = (
                        k_cpu.numel() * k_cpu.element_size() // self.kv_cache_config.num_blocks
                    )
                    cpu_block_lens_tensor[layer_id, 1] = (
                        v_cpu.numel() * v_cpu.element_size() // self.kv_cache_config.num_blocks
                    )
                shape_k_tensor.copy_(torch.tensor(self.k_caches_cpu[0].shape, dtype=torch.int64, device="npu"))
                shape_v_tensor.copy_(torch.tensor(self.v_caches_cpu[0].shape, dtype=torch.int64, device="npu"))
            self.tp_group.broadcast(gvas_k_tensor, src=0)
            self.tp_group.broadcast(gvas_v_tensor, src=0)
            self.tp_group.broadcast(cpu_block_lens_tensor, src=0)
            self.tp_group.broadcast(shape_k_tensor, src=0)
            self.tp_group.broadcast(shape_v_tensor, src=0)
            for layer_id in range(self.num_layers):
                self.gvas_k_bases.append(gvas_k_tensor[layer_id].item())
                self.gvas_v_bases.append(gvas_v_tensor[layer_id].item())
                self.cpu_block_lens.append(
                    (
                        cpu_block_lens_tensor[layer_id, 0].item(),
                        cpu_block_lens_tensor[layer_id, 1].item(),
                    )
                )

            if self.tp_rank != 0:
                cpu_k_shape = [int(x) for x in shape_k_tensor.tolist()]
                cpu_v_shape = [int(x) for x in shape_v_tensor.tolist()]
                self.k_caches_cpu = [self._restore_offload_tensor(ptr, cpu_k_shape, dtype) for ptr in self.gvas_k_bases]
                self.v_caches_cpu = [self._restore_offload_tensor(ptr, cpu_v_shape, dtype) for ptr in self.gvas_v_bases]
                logger.info(
                    "[fused_overlap_offload][init] restored shared CPU KV views on "
                    "tp_rank=%s layer_count=%s k_shape=%s v_shape=%s",
                    self.tp_rank,
                    self.num_layers,
                    cpu_k_shape,
                    cpu_v_shape,
                )

        if self.lookup_backend in ("turbo_lookup", "fused_lookup_update"):
            self._initialize_npu_lookup_states(device)
            self._initialize_tail_pages(device)
            if getattr(self.sparse_kv_offload_config, "transfer_backend", "memfabric") == "urma_fused":
                from .urma_model import UrmaModelStorage

                self.urma_storage = UrmaModelStorage(self, kv_caches)
            self.legacy_overlap_plan = (
                torch.empty(
                    (self.max_num_topk_rows, 1, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT),
                    dtype=torch.int16,
                    device=device,
                )
                if self.sparse_kv_offload_config.attention_backend == "npu_fused_sparse_attention_overlap"
                and not self.sparse_kv_offload_config.use_gather_sfa
                else None
            )
            if self.sparse_kv_offload_config.prefetch_indexshare_kv or self.sparse_kv_offload_config.use_gather_sfa:
                from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_prefetch import DsaIndexSharePrefetch

                self.indexshare_prefetch = DsaIndexSharePrefetch(self)
            if self.sparse_kv_offload_config.enable_prefetch_with_hidden_states:
                from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_prefetch import DsaHiddenStatePrefetch

                self.hidden_state_prefetch = DsaHiddenStatePrefetch(self)
                self.plan_backend.prediction_targets = frozenset(self.hidden_state_prefetch.targets)
            if self.lookup_backend == "turbo_lookup":
                self._validate_npu_maintain_capability(device)
            return

        gvas_buffer_offset = 0
        gvas_buffer_size_bytes = self.max_num_topk_rows * self.topk * 2 * 8  # 2: k+v, 8: int64
        addr_buffer_offset = gvas_buffer_offset + gvas_buffer_size_bytes
        addr_buffer_size_bytes = self.max_num_topk_rows * self.topk * 2 * 8
        size_buffer_offset = addr_buffer_offset + addr_buffer_size_bytes
        size_buffer_size_bytes = self.max_num_topk_rows * self.topk * 2 * 4  # 2: k+v, 4: int32
        num_tokens_buffer_offset = size_buffer_offset + size_buffer_size_bytes
        num_tokens_buffer_size_bytes = 4  # 1 * int32
        sparse_copy_args_buffer_size_bytes = (
            gvas_buffer_size_bytes + addr_buffer_size_bytes + size_buffer_size_bytes + num_tokens_buffer_size_bytes
        )
        self.sparse_copy_args_buffer_cpu = torch.zeros(
            [sparse_copy_args_buffer_size_bytes], dtype=torch.int8, device="cpu", pin_memory=True
        )
        self.sparse_copy_args_buffer_npu = torch.zeros(
            [sparse_copy_args_buffer_size_bytes], dtype=torch.int8, device="npu"
        )

        self.gvas_buffer_cpu = self.sparse_copy_args_buffer_cpu[
            gvas_buffer_offset : gvas_buffer_offset + gvas_buffer_size_bytes
        ].view(torch.int64)
        self.addr_buffer_cpu = self.sparse_copy_args_buffer_cpu[
            addr_buffer_offset : addr_buffer_offset + addr_buffer_size_bytes
        ].view(torch.int64)
        self.size_buffer_cpu = self.sparse_copy_args_buffer_cpu[
            size_buffer_offset : size_buffer_offset + size_buffer_size_bytes
        ].view(torch.int32)
        self.num_tokens_buffer_cpu = self.sparse_copy_args_buffer_cpu[
            num_tokens_buffer_offset : num_tokens_buffer_offset + num_tokens_buffer_size_bytes
        ].view(torch.int32)
        assert self.gvas_buffer_cpu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.addr_buffer_cpu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.size_buffer_cpu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.num_tokens_buffer_cpu.shape == torch.Size([1])

        self.gvas_buffer_npu = self.sparse_copy_args_buffer_npu[
            gvas_buffer_offset : gvas_buffer_offset + gvas_buffer_size_bytes
        ].view(torch.int64)
        self.addr_buffer_npu = self.sparse_copy_args_buffer_npu[
            addr_buffer_offset : addr_buffer_offset + addr_buffer_size_bytes
        ].view(torch.int64)
        self.size_buffer_npu = self.sparse_copy_args_buffer_npu[
            size_buffer_offset : size_buffer_offset + size_buffer_size_bytes
        ].view(torch.int32)
        self.num_tokens_buffer_npu = self.sparse_copy_args_buffer_npu[
            num_tokens_buffer_offset : num_tokens_buffer_offset + num_tokens_buffer_size_bytes
        ].view(torch.int32)
        assert self.gvas_buffer_npu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.addr_buffer_npu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.size_buffer_npu.shape == torch.Size([self.max_num_topk_rows * self.topk * 2])
        assert self.num_tokens_buffer_npu.shape == torch.Size([1])

        # topk cache reuse related
        self.lru_workspace_threads = 8
        self._warmup_external_lru_planner_threads()
        self.lru_topk_indices_cpu = torch.empty(
            [self.max_num_topk_rows, self.topk],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_token_to_req_cpu = torch.empty(
            [self.max_num_topk_rows],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_slot_to_token_cpu_list = [
            torch.full(
                [self.max_num_topk_rows, self.topk_buffer_size],
                -1,
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_slots_cpu_list = [
            torch.arange(
                self.topk_buffer_size,
                dtype=torch.int32,
                device="cpu",
            )
            .view(1, -1)
            .repeat(self.max_num_topk_rows, 1)
            .pin_memory()
            for _ in range(self.num_layers)
        ]
        self.lru_current_slots_cpu = torch.empty(
            [self.max_num_topk_rows, self.topk],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_miss_count_cpu_list = [
            torch.empty(
                [self.max_num_topk_rows],
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_miss_tokens_cpu_list = [
            torch.empty(
                [self.max_num_topk_rows, self.topk],
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_miss_slots_cpu_list = [
            torch.empty(
                [self.max_num_topk_rows, self.topk],
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_req_ids_cpu = torch.empty([self.max_num_topk_rows], dtype=torch.int64, device="cpu", pin_memory=True)
        self.lru_stable_prefix_lens_cpu = torch.empty(
            [self.max_num_topk_rows],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_last_req_ids_cpu_list = [
            torch.full(
                [self.max_num_topk_rows],
                -1,
                dtype=torch.int64,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(self.num_layers)
        ]
        self.lru_visible_seq_lens_cpu = torch.empty(
            [self.max_num_topk_rows],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )

        self.lru_token_mark_workspace = torch.zeros(
            [self.lru_workspace_threads, self.max_model_len],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_token_pos_workspace = torch.full(
            [self.lru_workspace_threads, self.max_model_len],
            -1,
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_slot_workspace = torch.empty(
            [self.lru_workspace_threads, self.topk_buffer_size * 3],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_miss_position_workspace = torch.empty(
            [self.lru_workspace_threads, self.topk],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_epochs = torch.zeros(
            [self.lru_workspace_threads],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        self.lru_physical_row_workspace = torch.empty(
            [self.max_num_topk_rows * 3],
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )

        self.lru_req_ids_ptr = self.lru_req_ids_cpu.data_ptr()
        self.lru_stable_prefix_lens_ptr = self.lru_stable_prefix_lens_cpu.data_ptr()
        self.lru_last_req_ids_ptrs = [
            lru_last_req_ids_cpu.data_ptr() for lru_last_req_ids_cpu in self.lru_last_req_ids_cpu_list
        ]
        self.lru_visible_seq_lens_ptr = self.lru_visible_seq_lens_cpu.data_ptr()
        self.lru_topk_indices_ptr = self.lru_topk_indices_cpu.data_ptr()
        self.lru_token_to_req_ptr = self.lru_token_to_req_cpu.data_ptr()
        self.lru_slot_to_token_ptrs = [
            lru_slot_to_token_cpu.data_ptr() for lru_slot_to_token_cpu in self.lru_slot_to_token_cpu_list
        ]
        self.lru_slots_ptrs = [lru_slots_cpu.data_ptr() for lru_slots_cpu in self.lru_slots_cpu_list]
        self.lru_current_slots_ptr = self.lru_current_slots_cpu.data_ptr()
        self.lru_miss_count_ptrs = [
            lru_miss_count_cpu.data_ptr() for lru_miss_count_cpu in self.lru_miss_count_cpu_list
        ]
        self.lru_miss_tokens_ptrs = [
            lru_miss_tokens_cpu.data_ptr() for lru_miss_tokens_cpu in self.lru_miss_tokens_cpu_list
        ]
        self.lru_miss_slots_ptrs = [
            lru_miss_slots_cpu.data_ptr() for lru_miss_slots_cpu in self.lru_miss_slots_cpu_list
        ]
        self.lru_token_mark_workspace_ptr = self.lru_token_mark_workspace.data_ptr()
        self.lru_token_pos_workspace_ptr = self.lru_token_pos_workspace.data_ptr()
        self.lru_slot_workspace_ptr = self.lru_slot_workspace.data_ptr()
        self.lru_miss_position_workspace_ptr = self.lru_miss_position_workspace.data_ptr()
        self.lru_epochs_ptr = self.lru_epochs.data_ptr()
        self.lru_physical_row_workspace_ptr = self.lru_physical_row_workspace.data_ptr()

    def _initialize_npu_lookup_states(self, device: torch.device) -> None:
        self.plan_backend = DsaPlanBackend(
            model_config=self.vllm_config.model_config,
            lookup_backend=self.lookup_backend,
            block_size=self.block_size,
            geometry=(self.npu_width, self.npu_slot_count, self.npu_cache_stride),
            pool_capacity=self.npu_pool_capacity,
            max_num_topk_rows=self.max_num_topk_rows,
            layer_names=self.offload_layer_names,
            topk_buffers_k=self.topk_buffers_k,
            topk_buffers_v=self.topk_buffers_v,
            tp_rank=self.tp_rank,
            async_maintain=self.sparse_kv_offload_config.async_maintain,
            kvio_miss_export=getattr(self, "transfer_backend", "memfabric") == "kvio",
            device=device,
        )

    def _initialize_tail_pages(self, device: torch.device) -> None:
        shape = (2, self.num_layers, self.npu_pool_capacity, 2)
        self.tail_tags = torch.full(shape, -1, dtype=torch.int32, device=device)
        self.tail_dirty = torch.zeros(shape, dtype=torch.int32, device=device)
        self.tail_valid = torch.zeros((*shape, self.block_size), dtype=torch.uint8, device=device)
        self.tail_errors = torch.zeros((self.num_layers, self.npu_pool_capacity), dtype=torch.int32, device=device)
        # Private device routes outlive borrowed input-preparation buffers.
        self.tail_request_pools = torch.full((self.npu_pool_capacity,), -1, dtype=torch.int32, device=device)
        self.tail_host_blocks = torch.full((self.npu_pool_capacity, 2), -1, dtype=torch.int32, device=device)
        self.tail_confirmed = torch.zeros(self.npu_pool_capacity, dtype=torch.int32, device=device)
        self.tail_origin = torch.full((self.npu_pool_capacity,), -1, dtype=torch.int32, device=device)
        self.tail_addresses = torch.tensor(
            [self.addr_k_bases, self.addr_v_bases, self.gvas_k_bases, self.gvas_v_bases],
            dtype=torch.int64,
            device=device,
        )
        self.tail_visibility = torch.zeros(1, device=device)
        self.tail_writeback_done = None
        if getattr(self, "native_storage", None) is not None:
            self.native_storage.configure_writeback(self.npu_pool_capacity, self.block_size)

    def prepare_npu_tail_pages(self, layer_name, metadata) -> None:
        if getattr(self, "urma_storage", None) is not None:
            self.urma_storage.prepare_tail(layer_name, metadata)
            return
        from vllm_ascend.ops.triton.sparse_offload_plan import prepare_tail_pages

        layer = self._get_offload_layer_id(layer_name)
        host_k, host_v = self.get_fused_overlap_cpu_kv_inputs(layer_name)
        for plane, (cache, host) in enumerate(
            ((self.topk_buffers_k[layer], host_k), (self.topk_buffers_v[layer], host_v))
        ):
            if cache.numel():
                # Track both C16 planes independently: neither may reuse a
                # dirty page before its complete payload has reached Host.
                prepare_tail_pages(
                    cache,
                    host,
                    metadata,
                    self.tail_tags[plane, layer],
                    self.tail_valid[plane, layer],
                    self.tail_dirty[plane, layer],
                    self.tail_errors[layer],
                    self.tail_confirmed,
                    self.tail_origin,
                    self.tail_request_pools,
                    self.tail_host_blocks,
                    self.block_size,
                    layer_name == self.offload_layer_names[0],
                    host_address=self.tail_addresses[plane + 2, layer : layer + 1],
                )

    def writeback_completed_blocks(self, common, sampled_token_ids) -> None:
        if getattr(self, "urma_storage", None) is not None:
            self.urma_storage.writeback(common, sampled_token_ids)
            return
        # A native backend can fail asynchronously at any point in the step. Ask
        # before building the commit: once the context is poisoned,
        # commit_completed_tail_blocks would publish accepted-page PUT
        # descriptors for a step that never completed. Reading
        # sampled_token_ids here would also turn that failure into an
        # unrelated AttributeError/IndexError on the way.
        native = getattr(self, "native_storage", None)
        if native is not None:
            native.check_step()
        from vllm_ascend.ops.triton.sparse_offload_plan import commit_completed_tail_blocks

        num_decodes = min(common.num_decodes, sampled_token_ids.shape[0])
        commit_completed_tail_blocks(
            self.tail_addresses,
            self.tail_tags,
            self.tail_valid,
            self.tail_dirty,
            self.tail_request_pools,
            self.tail_host_blocks,
            self.tail_confirmed,
            sampled_token_ids,
            num_decodes,
            self.topk_buffers_k[0],
            self.topk_buffers_v[0].shape[-1],
            self.block_size,
            self.tp_rank == 0,
        )
        if self.tp_size > 1:
            # HCCL orders TP0's mapped Host stores before any peer's Graph
            # reads. This is one visibility join per step, independent of layers.
            self.tp_group.all_reduce(self.tail_visibility)
        self.tail_writeback_done = torch_npu.npu.current_stream().record_event()

    def _validate_npu_maintain_capability(self, device: torch.device) -> None:
        # Older kernels silently ignore mode 3. Probe once at initialization,
        # where a host synchronization is safe, rather than corrupting replay.
        return self.plan_backend._validate_npu_maintain_capability(device)

    def assign_npu_request_pools(self, request_ids: list[str]) -> list[int]:
        if self.indexshare_prefetch is not None and self.indexshare_prefetch.pending:
            # An interrupted forward can leave a follower payload incomplete.
            self.indexshare_prefetch.drain()
            self.plan_backend.npu_capture_needs_reset = True
        if self.hidden_state_prefetch is not None and self.hidden_state_prefetch.pending:
            self.hidden_state_prefetch.drain()
            self.plan_backend.npu_capture_needs_reset = True
        previous = dict(self.plan_backend.npu_request_pools)
        reset = self.plan_backend.npu_capture_needs_reset
        if (reset or any(request not in previous for request in request_ids)) and self.tail_writeback_done is not None:
            # A new owner may reuse Host pages as well as HBM tails. Wait only
            # for the previous stores, recorded outside Graph after sampling.
            self.tail_writeback_done.synchronize()
        pools = self.plan_backend.assign_npu_request_pools(request_ids)
        if hasattr(self, "tail_tags"):
            if reset:
                self.tail_tags.fill_(-1)
                self.tail_dirty.zero_()
                self.tail_valid.zero_()
                self.tail_errors.zero_()
                self.tail_origin.fill_(-1)
                self.tail_confirmed.zero_()
            for request, pool_id in zip(request_ids, pools):
                pool = pool_id - 1
                if reset or previous.get(request) != pool:
                    self.tail_tags[:, :, pool].fill_(-1)
                    self.tail_dirty[:, :, pool].zero_()
                    self.tail_valid[:, :, pool].zero_()
                    self.tail_errors[:, pool].zero_()
                    self.tail_origin[pool] = -1
                    self.tail_confirmed[pool] = 0
        return pools

    def prepare_npu_fused_plan(
        self,
        layer_name: str,
        topk_token_positions: torch.Tensor,
        cum_query_lens: torch.Tensor,
        request_ids: torch.Tensor,
        sequence_lengths: torch.Tensor,
        block_table: torch.Tensor,
    ) -> _NpuFusedPlan:
        return self.plan_backend.prepare_npu_fused_plan(
            layer_name, topk_token_positions, cum_query_lens, request_ids, sequence_lengths, block_table
        )

    def prepare_fused_lookup_update_plan(
        self,
        layer_name: str,
        topk: torch.Tensor,
        cumulative: torch.Tensor,
        request_ids: torch.Tensor,
        sequence_lengths: torch.Tensor,
        token_to_req: torch.Tensor,
        host_block_table: torch.Tensor,
    ) -> _NpuFusedPlan:
        return self.plan_backend.prepare_fused_lookup_update_plan(
            layer_name, topk, cumulative, request_ids, sequence_lengths, token_to_req, host_block_table
        )

    def prepare_npu_prolog_slot_buffer(self, common, tokens, draft_index):
        # Metadata builders run before replay: output addresses must survive
        # repeated builds, including transitions between capture batch sizes.
        if not hasattr(self, "plan_backend"):
            return None
        return self.plan_backend.prepare_npu_prolog_slot_buffer(common, tokens, draft_index)

    def prepare_fused_positions(self, *args, **kwargs):
        return self.plan_backend.prepare_fused_positions(*args, **kwargs)

    def prepare_turbo_host_slots(self, common, tokens, draft_index):
        return self.plan_backend.prepare_turbo_host_slots(common, tokens, draft_index)

    def get_npu_prolog_slots(self, metadata, tokens):
        return self.plan_backend.get_npu_prolog_slots(metadata, tokens)

    def store_npu_current_kv(self, layer_name, k, v, metadata, norm_rope=None) -> None:
        from vllm_ascend.ops.triton.sparse_offload_plan import store_current

        layer = self._get_offload_layer_id(layer_name)
        if metadata.token_to_req is None or metadata.req_ids_tensor is None:
            raise ValueError("Direct current KV stores require request mapping")
        store_current(
            k,
            v,
            metadata.token_to_req,
            metadata.req_ids_tensor,
            metadata.cum_query_lens,
            self.topk_buffers_k[layer],
            self.topk_buffers_v[layer],
            self.npu_width,
            self.npu_slot_count,
            norm_rope=norm_rope,
            sequence_lengths=metadata.seq_lens,
            fused_layout=True,
            page_size=self.block_size,
        )

    def inject_npu_current_kv(self, layer_name: str, plan: _NpuFusedPlan, num_tokens: int) -> None:
        layer = self._get_offload_layer_id(layer_name)
        if layer not in self.current_kv_by_layer:
            raise RuntimeError(f"NPU sparse offload current KV is missing for {layer_name}")
        k, v = self.current_kv_by_layer[layer]
        if self.lookup_backend == "fused_lookup_update":
            from vllm_ascend.ops.triton.sparse_offload_plan import write_fused_current_kv

            assert plan.query_count is not None
            write_fused_current_kv(
                k,
                v,
                self.topk_buffers_k[layer],
                self.topk_buffers_v[layer],
                plan.current_slots[:num_tokens],
                plan.query_count,
            )
            return
        slots = plan.current_slots[:num_tokens].view(-1, 1)
        for current, cache in ((k, self.topk_buffers_k[layer]), (v, self.topk_buffers_v[layer])):
            if cache.numel():
                torch_npu.npu_scatter_nd_update_(
                    cache.view(-1, cache.shape[-1]), slots, current.reshape(-1, cache.shape[-1])[:num_tokens]
                )

    def finish_npu_fused_layer(self, layer_name: str, plan: _NpuFusedPlan) -> None:
        return self.plan_backend.finish_npu_fused_layer(layer_name, plan)

    def offload_new_kv(
        self,
        layer_name: str,
        slot_mapping: torch.Tensor,
        k_cache_cpu: torch.Tensor | None,
        v_cache_cpu: torch.Tensor | None,
        k_cache_npu: torch.Tensor | None,
        v_cache_npu: torch.Tensor | None,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        has_prefill: bool = False,
        capturing: bool = False,
    ) -> None:
        if has_prefill and self.lookup_backend in ("turbo_lookup", "fused_lookup_update"):
            if k_cache_npu is None or (self.token_size_bytes_v and v_cache_npu is None):
                raise ValueError("NPU mixed/prefill offload requires device KV caches")
            layer_id = self._get_offload_layer_id(layer_name)
            # Decode rows are the leading rows of a mixed batch. Refresh them
            # from this invocation's main cache rather than a previous decode.
            slots = slot_mapping.reshape(-1)[: self.max_num_topk_rows].to(torch.long).clamp_min(0)
            if self.token_size_bytes_v == 0:
                packed = k_cache_npu.view(torch.int8).view(-1, self.token_size_bytes_k)
                current = packed.index_select(0, slots).view(k_cache_npu.dtype)
                self.current_kv_by_layer[layer_id] = (current, current.new_empty((slots.numel(), 0)))
            else:
                self.current_kv_by_layer[layer_id] = tuple(
                    cache.view(-1, cache.shape[-1]).index_select(0, slots) for cache in (k_cache_npu, v_cache_npu)
                )
        if not has_prefill and k is not None and v is not None:
            layer_id = self._get_offload_layer_id(layer_name)
            self.current_kv_by_layer[layer_id] = (k, v)
        if getattr(self, "urma_storage", None) is not None:
            if has_prefill:
                self.urma_storage.prefill(layer_name, slot_mapping)
            return
        use_side_stream = self.tp_rank == 0 and capturing and not has_prefill
        if not use_side_stream:
            self._offload_new_kv_on_current_stream(
                slot_mapping,
                k_cache_cpu,
                v_cache_cpu,
                k_cache_npu,
                v_cache_npu,
                k,
                v,
                has_prefill,
            )
            return

        current_kv_ready = torch_npu.npu.current_stream().record_event()
        with torch_npu.npu.stream(self.current_kv_save_stream):
            self.current_kv_save_stream.wait_event(current_kv_ready)
            self._offload_new_kv_on_current_stream(
                slot_mapping,
                k_cache_cpu,
                v_cache_cpu,
                k_cache_npu,
                v_cache_npu,
                k,
                v,
                has_prefill,
            )

    def _offload_new_kv_on_current_stream(
        self,
        slot_mapping: torch.Tensor,
        k_cache_cpu: torch.Tensor | None,
        v_cache_cpu: torch.Tensor | None,
        k_cache_npu: torch.Tensor | None,  # prefill (colocate debug only): cache_npu[slot] -> cache_cpu[slot]
        v_cache_npu: torch.Tensor | None,  # prefill (colocate debug only): cache_npu[slot] -> cache_cpu[slot]
        k: torch.Tensor | None,  # decode: k/v -> cache_cpu[slot]
        v: torch.Tensor | None,  # decode: k/v -> cache_cpu[slot]
        has_prefill: bool = False,
        capturing: bool = False,
    ) -> None:
        if getattr(self, "native_storage", None) is not None:
            raise RuntimeError("Native KVIO uses accepted tail-page writeback; local prefill is unsupported")
        # the has_prefill path (NPU paged cache -> CPU pool D2H) only exists
        # for single-node PD-colocate debug.
        if self.tp_rank != 0:
            # Decode-produced K/V is replicated across TP ranks, so TP0 alone
            # writes new decode tokens. PD pull fills disjoint parts of this
            # shared pool from all TP ranks through the broadcast GVA.
            return
        if self.token_size_bytes_v == 0:
            self._offload_packed_prefill(slot_mapping, k_cache_cpu, k_cache_npu, has_prefill)
            return
        if k_cache_cpu is None or v_cache_cpu is None:
            raise RuntimeError("Sparse KV offload TP0 CPU cache is not registered")
        if has_prefill and not self.sparse_kv_offload_config.keep_device_kv_cache:
            raise RuntimeError(
                "Sparse KV offload prefill offload requires "
                "keep_device_kv_cache=True; a PD-disaggregated decode node "
                "never stages prefill KV in an NPU paged cache"
            )

        if has_prefill:
            if k_cache_npu is None or v_cache_npu is None:
                raise ValueError("prefill offload requires NPU paged K/V caches")
            device = k_cache_npu.device
        else:
            if k is None or v is None:
                raise ValueError("decode offload requires current-token K/V")
            device = k.device

        slots = slot_mapping.reshape(-1).to(device=device, dtype=torch.int64)
        token_count = slots.numel()
        if token_count > self.max_num_tokens:
            raise ValueError(
                "Sparse KV offload rows exceed D2H descriptor capacity, "
                f"got {token_count}, capacity={self.max_num_tokens}"
            )

        num_k_slots = k_cache_cpu.numel() * k_cache_cpu.element_size() // self.token_size_bytes_k
        num_v_slots = (
            v_cache_cpu.numel() * v_cache_cpu.element_size() // self.token_size_bytes_v
            if self.token_size_bytes_v
            else num_k_slots
        )
        if num_k_slots != num_v_slots or num_k_slots <= 0:
            raise ValueError(
                f"Sparse KV offload CPU K/V pools have incompatible token capacities: k={num_k_slots}, v={num_v_slots}"
            )
        valid = (slots >= 0) & (slots < num_k_slots)
        safe_slots = slots.clamp(min=0, max=num_k_slots - 1)

        if has_prefill:
            assert k_cache_npu is not None and v_cache_npu is not None
            src_k = int(k_cache_npu.data_ptr()) + safe_slots * self.token_size_bytes_k
            src_v = int(v_cache_npu.data_ptr()) + safe_slots * self.token_size_bytes_v
        else:
            assert k is not None and v is not None
            k_rows = k.reshape(-1, self.token_size_bytes_k // k.element_size())
            v_rows = v.reshape(-1, self.token_size_bytes_v // v.element_size()) if self.token_size_bytes_v else k_rows
            if k_rows.shape[0] != token_count or v_rows.shape[0] != token_count:
                raise ValueError("decode K/V row counts must match slot_mapping")
            if not k_rows.is_contiguous():
                k_rows = k_rows.contiguous()
            if not v_rows.is_contiguous():
                v_rows = v_rows.contiguous()
            token_indices = self.d2h_token_indices_npu[:token_count]
            src_k = int(k_rows.data_ptr()) + token_indices * self.token_size_bytes_k
            src_v = int(v_rows.data_ptr()) + token_indices * self.token_size_bytes_v

        dst_k = int(k_cache_cpu.data_ptr()) + safe_slots * self.token_size_bytes_k
        dst_v = int(v_cache_cpu.data_ptr()) + safe_slots * self.token_size_bytes_v
        self.d2h_src_ptrs_npu[:token_count].copy_(src_k)
        self.d2h_src_ptrs_npu[token_count : 2 * token_count].copy_(src_v)
        self.d2h_dst_ptrs_npu[:token_count].copy_(dst_k)
        self.d2h_dst_ptrs_npu[token_count : 2 * token_count].copy_(dst_v)
        self.d2h_lengths_npu[:token_count].fill_(self.token_size_bytes_k)
        self.d2h_lengths_npu[token_count : 2 * token_count].fill_(self.token_size_bytes_v)
        self.d2h_lengths_npu[:token_count].masked_fill_(~valid, 0)
        self.d2h_lengths_npu[token_count : 2 * token_count].masked_fill_(~valid, 0)
        self.d2h_size_npu.fill_((2 if self.token_size_bytes_v else 1) * token_count)

        result = self.offload.sparse_copy(
            self.d2h_src_ptrs_npu,
            self.d2h_dst_ptrs_npu,
            self.d2h_lengths_npu,
            self.d2h_size_npu,
            device,
        )
        if result not in (None, 0):
            raise RuntimeError(f"memfabric D2H sparse_copy failed with result={result}")

    def _offload_packed_prefill(self, slot_mapping, host_cache, device_cache, has_prefill) -> None:
        """Copy packed C8 Prefill rows without interpreting their payload bytes."""
        if not has_prefill or not self.sparse_kv_offload_config.keep_device_kv_cache:
            raise RuntimeError("Packed C8 Prefill requires keep_device_kv_cache=True")
        if host_cache is None or device_cache is None:
            raise ValueError("Packed C8 Prefill requires host and device main caches")
        row_bytes = self.token_size_bytes_k
        if (
            row_bytes <= 0
            or host_cache.dtype != device_cache.dtype
            or host_cache.element_size() != 1
            or host_cache.shape != device_cache.shape
            or not host_cache.is_contiguous()
            or not device_cache.is_contiguous()
        ):
            raise ValueError("Packed C8 Prefill requires matching contiguous byte-layout caches")
        slots = slot_mapping.reshape(-1).to(device=device_cache.device, dtype=torch.int64)
        count = slots.numel()
        if count > self.max_num_tokens:
            raise ValueError("Packed C8 Prefill rows exceed D2H descriptor capacity")
        capacity = host_cache.numel() // row_bytes
        if capacity <= 0:
            raise ValueError("Packed C8 Prefill cache is empty")
        # SparseCopy requires aligned addresses and lengths. Packed C8 has
        # 656-byte rows, so copy adjacent selected pairs together. An unselected
        # neighbor may contain accepted Decode history absent from the main HBM
        # cache; never overwrite it just to align a Prefill transfer.
        copy_rows = _MEMFABRIC_COPY_ALIGNMENT_BYTES // gcd(row_bytes, _MEMFABRIC_COPY_ALIGNMENT_BYTES)
        valid = (slots >= 0) & (slots < capacity)
        safe_slots = slots.clamp(0, capacity - 1)
        bulk = valid
        partial = torch.zeros_like(valid)
        if copy_rows != 1:
            paired = torch.zeros_like(valid)
            if copy_rows == 2 and count > 1:
                neighbors = valid[1:] & valid[:-1] & ((safe_slots[1:] ^ safe_slots[:-1]) == 1)
                paired[1:] |= neighbors
                paired[:-1] |= neighbors
            bulk = valid & paired & (safe_slots % copy_rows == 0)
            partial = valid & ~paired
        offsets = (safe_slots // copy_rows) * (copy_rows * row_bytes)
        self.d2h_src_ptrs_npu[:count].copy_(offsets + device_cache.data_ptr())
        self.d2h_dst_ptrs_npu[:count].copy_(offsets + host_cache.data_ptr())
        self.d2h_lengths_npu[:count].fill_(copy_rows * row_bytes).masked_fill_(~bulk, 0)
        self.d2h_size_npu.fill_(count)
        result = self.offload.sparse_copy(
            self.d2h_src_ptrs_npu,
            self.d2h_dst_ptrs_npu,
            self.d2h_lengths_npu,
            self.d2h_size_npu,
            device_cache.device,
        )
        if result not in (None, 0):
            raise RuntimeError(f"memfabric packed C8 D2H failed with result={result}")
        if copy_rows != 1:
            boundary_slots = slots[partial]
            if boundary_slots.numel():
                # Colocated Prefill only: use an exact-byte Host copy for the
                # few unpaired boundary rows unsupported by SparseCopy. Main
                # Decode and fully paired transfers remain on their native path.
                source_rows = device_cache.view(torch.int8).view(-1, row_bytes)
                host_rows = host_cache.view(torch.int8).view(-1, row_bytes)
                payload = source_rows.index_select(0, boundary_slots).cpu()
                host_rows.index_copy_(0, boundary_slots.cpu(), payload)

    def onload_topk_kv(
        self,
        layer_name: str,
        num_tokens: int,
        num_reqs: int,
        block_table: torch.Tensor,
        topk_indices_npu: torch.Tensor,
        current_slots_npu: torch.Tensor,
        req_ids_npu: torch.Tensor,
        stable_prefix_lens_npu: torch.Tensor,
        token_to_req_npu: torch.Tensor | None = None,
        capturing: bool = False,
        skip_topk: bool = False,
    ):
        layer_id = self._get_offload_layer_id(layer_name)
        if num_tokens > self.max_num_topk_rows:
            raise ValueError(
                "Sparse KV offload topk rows exceed configured workspace, "
                f"num_tokens={num_tokens}, max_num_topk_rows={self.max_num_topk_rows}"
            )
        if layer_id in [0, self.mtp_layer_id]:
            # metadata which are same across all layers, only compute/copy once in first layer.
            # last layer (mtp layer) may have different metadata, do not skip.
            if token_to_req_npu is not None:
                # spec decode case, expand block_table to actual num decode tokens.
                token_to_req_cpu = self.lru_token_to_req_cpu[:num_tokens]
                token_to_req_cpu.copy_(token_to_req_npu[:num_tokens], non_blocking=capturing)
                block_table_expanded = torch.index_select(block_table, 0, token_to_req_npu[:num_tokens].to(torch.int64))
                self.block_table_expanded_cpu[:num_tokens].copy_(block_table_expanded, non_blocking=capturing)
            else:
                self.block_table_cpu[:num_reqs].copy_(block_table, non_blocking=capturing)
            self.lru_req_ids_cpu[:num_tokens].copy_(req_ids_npu[:num_tokens], non_blocking=capturing)
            self.lru_stable_prefix_lens_cpu[:num_tokens].copy_(
                stable_prefix_lens_npu[:num_tokens],
                non_blocking=capturing,
            )

        if skip_topk:
            assert layer_id > 0, "No previous layer to reuse."
            gvas_offset = self.gvas_k_bases[layer_id] - self.gvas_k_bases[layer_id - 1]
            addr_offset = self.addr_k_bases[layer_id] - self.addr_k_bases[layer_id - 1]
            assert self.gvas_v_bases[layer_id] - self.gvas_v_bases[layer_id - 1] == gvas_offset, (
                "k/v gvas base delta mismatch."
            )
            assert self.addr_v_bases[layer_id] - self.addr_v_bases[layer_id - 1] == addr_offset, (
                "k/v addr base delta mismatch."
            )
            self.gvas_buffer_npu += gvas_offset
            self.addr_buffer_npu += addr_offset
        else:
            if token_to_req_npu is not None:
                block_table_cpu = self.block_table_expanded_cpu[:num_tokens]
            else:
                block_table_cpu = self.block_table_cpu[:num_reqs]
            topk_indices_cpu = self.lru_topk_indices_cpu[:num_tokens]
            topk_indices_cpu.copy_(topk_indices_npu[:num_tokens], non_blocking=capturing)

            args = (
                num_tokens,
                self.lru_miss_count_cpu_list[layer_id][:num_tokens],
                self.lru_miss_tokens_cpu_list[layer_id][:num_tokens],
                self.lru_miss_slots_cpu_list[layer_id][:num_tokens],
                self.lru_req_ids_ptr,
                self.lru_last_req_ids_ptrs[layer_id],
                self.lru_topk_indices_ptr,
                self.lru_stable_prefix_lens_ptr,
                self.lru_slot_to_token_ptrs[layer_id],
                self.lru_slots_ptrs[layer_id],
                self.lru_current_slots_ptr,
                self.lru_miss_count_ptrs[layer_id],
                self.lru_miss_tokens_ptrs[layer_id],
                self.lru_miss_slots_ptrs[layer_id],
                block_table_cpu,
                self.block_size,
                self.token_size_bytes_k,
                self.token_size_bytes_v,
                self.gvas_k_bases[layer_id],
                self.gvas_v_bases[layer_id],
                self.addr_k_bases[layer_id],
                self.addr_v_bases[layer_id],
                self.lru_token_mark_workspace_ptr,
                self.lru_token_pos_workspace_ptr,
                self.lru_slot_workspace_ptr,
                self.lru_miss_position_workspace_ptr,
                self.lru_epochs_ptr,
                self.gvas_buffer_cpu,
                self.addr_buffer_cpu,
                self.size_buffer_cpu,
                self.num_tokens_buffer_cpu,
                layer_id,
            )

            if capturing:
                current_compute_stream = torch_npu.npu.current_stream()
                subscribed_compute_streams = get_subscribed_compute_streams()
                if current_compute_stream not in subscribed_compute_streams:
                    torch_npu.npu._subscribe_report(current_compute_stream)
                    subscribed_compute_streams.add(current_compute_stream)
                torch_npu.npu._launch_host_func(
                    current_compute_stream,
                    self._onload_topk_kv_cpu,
                    args,
                )
            else:
                self._onload_topk_kv_cpu(args)

            self.sparse_copy_args_buffer_npu.copy_(self.sparse_copy_args_buffer_cpu, non_blocking=capturing)

        if self.tp_size > 1:
            # Make sure that tp0 d2h is finished before other tp's h2d.
            # NOTE we can't use barrier since it can't be captured in graph.
            self.tp_group.broadcast(torch.empty([], dtype=torch.int8, device="npu"), src=0)
        self.offload.sparse_copy(
            self.gvas_buffer_npu,
            self.addr_buffer_npu,
            self.size_buffer_npu,
            self.num_tokens_buffer_npu,
            self.topk_buffers_k[0].device,
        )

        current_slots_cpu = self.lru_current_slots_cpu[:num_tokens]
        current_slots_npu[:num_tokens].copy_(current_slots_cpu, non_blocking=capturing)

    def prepare_fused_overlap_external_plan(
        self,
        layer_name: str,
        num_tokens: int,
        topk_indices_npu: torch.Tensor,
        req_ids_npu: torch.Tensor,
        stable_prefix_lens_npu: torch.Tensor,
        visible_seq_lens_npu: torch.Tensor,
        selection_membership_map: torch.Tensor,
        capturing: bool = False,
        skip_topk: bool = False,
    ) -> bool:
        self._validate_fused_overlap_external_plan_inputs(
            num_tokens,
            topk_indices_npu,
            req_ids_npu,
            stable_prefix_lens_npu,
            visible_seq_lens_npu,
            selection_membership_map,
        )
        layer_id = self._get_offload_layer_id(layer_name)
        plan_start = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - self.topk
        plan_storage = selection_membership_map[
            :num_tokens,
            plan_start:FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS,
        ]
        encoded_plan_stride = selection_membership_map.stride(0)

        owner_layer_id = self.fused_overlap_plan_owner_layer_id
        owner_map = self.fused_overlap_plan_membership_map
        can_reuse_owner_plan = (
            skip_topk
            and owner_layer_id is not None
            and layer_id > owner_layer_id
            and self.fused_overlap_plan_topk == self.topk
            and self.fused_overlap_plan_num_tokens == num_tokens
            and owner_map is not None
        )
        if can_reuse_owner_plan:
            assert owner_map is not None
            if selection_membership_map.data_ptr() != owner_map.data_ptr():
                if capturing:
                    torch_npu.npu.current_stream().wait_stream(self.fused_plan_stream)
                plan_storage.copy_(
                    owner_map[:num_tokens, plan_start:FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS],
                    non_blocking=capturing,
                )
            return True

        def run_planner(enqueue: bool) -> None:
            sparse_kv_ops = _sparse_kv_ops()
            planner = (
                sparse_kv_ops.sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows
                if enqueue
                else sparse_kv_ops.sparse_kv_lru_resident_compact_with_plan_stable_rows
            )
            planner(
                self.lru_req_ids_ptr,
                self.lru_last_req_ids_ptrs[layer_id],
                self.lru_topk_indices_ptr,
                self.lru_stable_prefix_lens_ptr,
                self.lru_slot_to_token_ptrs[layer_id],
                self.lru_slots_ptrs[layer_id],
                self.lru_current_slots_ptr,
                self.lru_miss_count_ptrs[layer_id],
                self.lru_miss_tokens_ptrs[layer_id],
                self.lru_miss_slots_ptrs[layer_id],
                self.lru_token_mark_workspace_ptr,
                self.lru_token_pos_workspace_ptr,
                self.lru_slot_workspace_ptr,
                self.lru_miss_position_workspace_ptr,
                self.lru_epochs_ptr,
                self.lru_physical_row_workspace_ptr,
                self.max_num_topk_rows,
                plan_storage.data_ptr(),
                encoded_plan_stride,
                num_tokens,
                self.topk,
                self.topk_buffer_size,
                self.max_model_len,
                self.lru_workspace_threads,
                self.lru_workspace_threads,
                self.lru_visible_seq_lens_ptr,
            )

        if capturing:
            plan_inputs_ready = torch_npu.npu.current_stream().record_event()
            with torch_npu.npu.stream(self.fused_plan_stream):
                self.fused_plan_stream.wait_event(plan_inputs_ready)
                if self.tp_rank == 0:
                    self.lru_topk_indices_cpu[:num_tokens].copy_(topk_indices_npu, non_blocking=True)
                    self.lru_req_ids_cpu[:num_tokens].copy_(req_ids_npu, non_blocking=True)
                    self.lru_stable_prefix_lens_cpu[:num_tokens].copy_(stable_prefix_lens_npu, non_blocking=True)
                    self.lru_visible_seq_lens_cpu[:num_tokens].copy_(visible_seq_lens_npu, non_blocking=True)
                    run_planner(enqueue=True)
                    self.fused_plan_current_linear_slots_npu[:num_tokens].copy_(
                        self.lru_physical_row_workspace[
                            self.max_num_topk_rows * 2 : self.max_num_topk_rows * 2 + num_tokens
                        ],
                        non_blocking=True,
                    )
                self.tp_group.broadcast(self.fused_plan_metadata_npu, src=0)
            self.fused_overlap_plan_owner_layer_id = layer_id
            self.fused_overlap_plan_topk = self.topk
            self.fused_overlap_plan_num_tokens = num_tokens
            self.fused_overlap_plan_membership_map = selection_membership_map
            return True

        planner_error = None
        if self.tp_rank == 0:
            self.fused_plan_status_npu.zero_()
            try:
                self.lru_topk_indices_cpu[:num_tokens].copy_(topk_indices_npu)
                self.lru_req_ids_cpu[:num_tokens].copy_(req_ids_npu)
                self.lru_stable_prefix_lens_cpu[:num_tokens].copy_(stable_prefix_lens_npu)
                self.lru_visible_seq_lens_cpu[:num_tokens].copy_(visible_seq_lens_npu)
                run_planner(enqueue=False)
                self.fused_plan_current_linear_slots_npu[:num_tokens].copy_(
                    self.lru_physical_row_workspace[
                        self.max_num_topk_rows * 2 : self.max_num_topk_rows * 2 + num_tokens
                    ]
                )
            except Exception as exc:
                planner_error = exc
                self.fused_plan_status_npu.fill_(1)
        self.tp_group.broadcast(self.fused_plan_metadata_npu, src=0)
        if int(self.fused_plan_status_npu.item()) != 0:
            detail = (
                f"{type(planner_error).__name__}: {planner_error}"
                if planner_error is not None
                else "TP0 external planner failed"
            )
            raise RuntimeError(
                f"SFA fused_overlap external planner failed: layer={layer_name}, tp_rank={self.tp_rank}, {detail}"
            ) from planner_error
        self.fused_overlap_plan_owner_layer_id = layer_id
        self.fused_overlap_plan_topk = self.topk
        self.fused_overlap_plan_num_tokens = num_tokens
        self.fused_overlap_plan_membership_map = selection_membership_map
        return True

    def _validate_fused_overlap_external_plan_inputs(
        self,
        num_tokens: int,
        topk_indices_npu: torch.Tensor,
        req_ids_npu: torch.Tensor,
        stable_prefix_lens_npu: torch.Tensor,
        visible_seq_lens_npu: torch.Tensor,
        selection_membership_map: torch.Tensor,
    ) -> None:
        if num_tokens <= 0 or num_tokens > self.max_num_topk_rows:
            raise ValueError(
                "external FSA plan rows exceed configured workspace: "
                f"num_tokens={num_tokens}, max_rows={self.max_num_topk_rows}"
            )
        expected_topk_shape = (num_tokens, self.topk)
        if tuple(topk_indices_npu.shape) != expected_topk_shape:
            raise ValueError(
                "external FSA plan requires flattened single-head TopK input: "
                f"expected={expected_topk_shape}, actual={tuple(topk_indices_npu.shape)}"
            )
        if tuple(req_ids_npu.shape) != (num_tokens,):
            raise ValueError(
                "external FSA plan requires one request id per logical row: "
                f"expected=({num_tokens},), actual={tuple(req_ids_npu.shape)}"
            )
        if tuple(stable_prefix_lens_npu.shape) != (num_tokens,):
            raise ValueError(
                "external FSA plan requires one stable prefix length per logical row: "
                f"expected=({num_tokens},), "
                f"actual={tuple(stable_prefix_lens_npu.shape)}"
            )
        if tuple(visible_seq_lens_npu.shape) != (num_tokens,):
            raise ValueError(
                "external FSA plan requires one visible KV length per logical row: "
                f"expected=({num_tokens},), "
                f"actual={tuple(visible_seq_lens_npu.shape)}"
            )
        if (
            selection_membership_map.dim() != 2
            or selection_membership_map.shape[0] < num_tokens
            or selection_membership_map.shape[1] < FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS
            or selection_membership_map.dtype != torch.int16
            or selection_membership_map.device.type != "cpu"
        ):
            raise ValueError(
                "external FSA plan requires mapped CPU int16 membership storage: "
                f"min_shape=({num_tokens}, {FSA_SELECTION_MEMBERSHIP_REQUIRER_COLUMNS}), "
                f"actual_shape={tuple(selection_membership_map.shape)}, "
                f"dtype={selection_membership_map.dtype}, "
                f"device={selection_membership_map.device}"
            )

    def inject_current_kv_into_selection(
        self,
        layer_name: str,
        num_tokens: int,
        selection_kv_cache: torch.Tensor,
        selection_k_rope: torch.Tensor,
        capturing: bool = False,
    ) -> None:
        layer_id = self._get_offload_layer_id(layer_name)
        current_kv = self.current_kv_by_layer.get(layer_id)
        if current_kv is None:
            raise RuntimeError(f"current decode K/V is unavailable for fused layer {layer_name}")
        if capturing:
            torch_npu.npu.current_stream().wait_stream(self.fused_plan_stream)
        current_k, current_rope = current_kv
        current_k = current_k.reshape(-1, selection_kv_cache.shape[-1])[:num_tokens]
        current_rope = current_rope.reshape(-1, selection_k_rope.shape[-1])[:num_tokens]
        linear_slots = self.fused_plan_current_linear_slots_npu[:num_tokens]
        indices = linear_slots.view(-1, 1)
        flat_kv = selection_kv_cache.reshape(-1, selection_kv_cache.shape[-1])
        flat_rope = selection_k_rope.reshape(-1, selection_k_rope.shape[-1])
        torch_npu.npu_scatter_nd_update_(flat_kv, indices, current_k)
        torch_npu.npu_scatter_nd_update_(flat_rope, indices, current_rope)

    def wait_for_current_kv_writeback(self, capturing: bool = False) -> None:
        if capturing and self.tp_rank == 0:
            torch_npu.npu.current_stream().wait_stream(self.current_kv_save_stream)

    def _onload_topk_kv_cpu(self, args):
        # code that is incompatible with graph mode, compute here outside graph
        (
            num_reqs,
            miss_count,
            miss_tokens,
            miss_slots,
            lru_req_ids_ptr,
            lru_last_req_ids_ptr,
            lru_topk_indices_ptr,
            lru_stable_prefix_lens_ptr,
            lru_slot_to_token_ptr,
            lru_slots_ptr,
            lru_current_slots_ptr,
            lru_miss_count_ptr,
            lru_miss_tokens_ptr,
            lru_miss_slots_ptr,
            block_table,
            block_size,
            token_size_bytes_k,
            token_size_bytes_v,
            gvas_k_bases,
            gvas_v_bases,
            addr_k_bases,
            addr_v_bases,
            lru_token_mark_workspace_ptr,
            lru_token_pos_workspace_ptr,
            lru_slot_workspace_ptr,
            lru_miss_position_workspace_ptr,
            lru_epochs_ptr,
            gvas_buffer,
            addr_buffer,
            size_buffer,
            num_tokens_buffer,
            layer_id,
        ) = args
        sparse_kv_ops = _sparse_kv_ops()
        sparse_kv_ops.sparse_kv_lru_resident_compact(
            lru_req_ids_ptr,
            lru_last_req_ids_ptr,
            lru_topk_indices_ptr,
            lru_stable_prefix_lens_ptr,
            lru_slot_to_token_ptr,
            lru_slots_ptr,
            lru_current_slots_ptr,
            lru_miss_count_ptr,
            lru_miss_tokens_ptr,
            lru_miss_slots_ptr,
            lru_token_mark_workspace_ptr,
            lru_token_pos_workspace_ptr,
            lru_slot_workspace_ptr,
            lru_miss_position_workspace_ptr,
            lru_epochs_ptr,
            num_reqs,
            self.topk,
            self.topk_buffer_size,
            self.max_model_len,
            self.lru_workspace_threads,
            self.lru_workspace_threads,
        )
        sparse_kv_ops.sparse_kv_compute_lru_resident_addrs(
            miss_count,
            miss_tokens,
            miss_slots,
            block_table,
            block_size,
            token_size_bytes_k,
            token_size_bytes_v,
            gvas_k_bases,
            gvas_v_bases,
            addr_k_bases,
            addr_v_bases,
            self.topk_buffer_size,
            self.lru_workspace_threads,
            gvas_buffer,
            addr_buffer,
            size_buffer,
            num_tokens_buffer,
        )


_SPARSE_KV_OFFLOAD_MANAGER: SparseKVOffloadManager | None = None


def init_sparse_kv_offload_manager(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    sparse_kv_offload_config: SparseKVOffloadConfig,
):
    global _SPARSE_KV_OFFLOAD_MANAGER
    if _SPARSE_KV_OFFLOAD_MANAGER is None:
        device_type = get_ascend_device_type()
        if device_type != AscendDeviceType.A3 and not (
            device_type == AscendDeviceType.A5
            and sparse_kv_offload_config.lookup_backend in ("turbo_lookup", "fused_lookup_update")
        ):
            raise RuntimeError("Sparse KV offload requires A3, or A5 with an NPU Lookup backend")
        _SPARSE_KV_OFFLOAD_MANAGER = SparseKVOffloadManager(
            vllm_config,
            kv_cache_config,
            sparse_kv_offload_config,
        )
    return _SPARSE_KV_OFFLOAD_MANAGER


def get_sparse_kv_offload_manager():
    assert _SPARSE_KV_OFFLOAD_MANAGER is not None, "KV offload manager is not initialized."
    return _SPARSE_KV_OFFLOAD_MANAGER
