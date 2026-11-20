"""Packed C8 colocated Prefill must preserve payload bytes and paged slots."""

import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadImpl
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager

ATTENTION = "vllm_ascend.attention.sfa_kv_offload"


def make_manager(row_bytes=16):
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.tp_rank = 0
    manager.block_size = 4
    manager.max_num_tokens = 8
    manager.max_num_topk_rows = 4
    manager.token_size_bytes_k = row_bytes
    manager.token_size_bytes_v = 0
    manager.lookup_backend = "turbo_lookup"
    manager.sparse_kv_offload_config = SimpleNamespace(keep_device_kv_cache=True)
    manager.current_kv_by_layer = {}
    manager._get_offload_layer_id = lambda name: 0
    manager.d2h_src_ptrs_npu = torch.zeros(16, dtype=torch.int64)
    manager.d2h_dst_ptrs_npu = torch.zeros(16, dtype=torch.int64)
    manager.d2h_lengths_npu = torch.zeros(16, dtype=torch.int32)
    manager.d2h_size_npu = torch.zeros(1, dtype=torch.int32)

    def copy(src, dst, lengths, count, device):
        for i in range(count.item()):
            if lengths[i]:
                ctypes.memmove(dst[i].item(), src[i].item(), lengths[i].item())
        return 0

    manager.offload = SimpleNamespace(sparse_copy=MagicMock(side_effect=copy))
    return manager


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("row_bytes", [16, 32, 656])
def test_packed_prefill_preserves_bytes_and_masks_padding(dtype, row_bytes):
    manager = make_manager(row_bytes)
    source = (torch.arange(8 * row_bytes) % 256).to(torch.uint8).reshape(8, row_bytes).view(dtype)
    target = torch.zeros(8, row_bytes, dtype=torch.uint8).view(dtype)
    slots = torch.tensor([5, -1, 2, 7, 8])
    manager._offload_packed_prefill(slots, target, source, True)
    expected = torch.zeros(8, row_bytes, dtype=torch.uint8)
    copied = [5, 2, 7]
    expected[copied] = source.view(torch.uint8)[copied]
    assert torch.equal(target.view(torch.uint8), expected)
    copy_bytes = row_bytes if row_bytes % 32 == 0 else 2 * row_bytes
    expected_lengths = [copy_bytes, 0, copy_bytes, copy_bytes, 0] if row_bytes % 32 == 0 else [0] * 5
    assert manager.d2h_lengths_npu[:5].tolist() == expected_lengths
    live = manager.d2h_lengths_npu[:5] > 0
    assert (manager.d2h_src_ptrs_npu[:5][live] % 32 == 0).all()
    assert (manager.d2h_dst_ptrs_npu[:5][live] % 32 == 0).all()
    assert manager.d2h_size_npu.item() == 5


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_mixed_packed_current_rows_do_not_require_v_plane(dtype):
    manager = make_manager()
    source = torch.arange(128, dtype=torch.uint8).reshape(8, 16).view(dtype)
    target = torch.zeros(8, 16, dtype=torch.uint8).view(dtype)
    slots = torch.tensor([3, 1, 6])
    manager.offload_new_kv("layer", slots, target, None, source, None, None, None, has_prefill=True)
    k, v = manager.current_kv_by_layer[0]
    assert torch.equal(k.view(torch.uint8), source.view(torch.uint8)[slots])
    assert v.shape == (3, 0)
    assert torch.equal(target.view(torch.uint8)[slots], source.view(torch.uint8)[slots])


def test_packed_prefill_keeps_decode_only_guard():
    manager = make_manager()
    manager.sparse_kv_offload_config.keep_device_kv_cache = False
    cache = torch.zeros(8, 16, dtype=torch.int8)
    with pytest.raises(RuntimeError, match="keep_device_kv_cache"):
        manager._offload_packed_prefill(torch.tensor([0]), cache, cache, True)


def test_packed_prefill_propagates_transfer_error():
    manager = make_manager()
    manager.offload.sparse_copy.return_value = 7
    manager.offload.sparse_copy.side_effect = None
    cache = torch.zeros(8, 16, dtype=torch.int8)
    with pytest.raises(RuntimeError, match="result=7"):
        manager._offload_packed_prefill(torch.tensor([0]), cache, cache, True)


@pytest.mark.parametrize("lookup", ["turbo_lookup", "fused_lookup_update"])
def test_c8_config_accepts_colocated_prefill(lookup):
    config = SimpleNamespace(
        enable_sparse_sfa_c8=True,
        sparse_kv_offload_config=SimpleNamespace(enabled=True, lookup_backend=lookup, keep_device_kv_cache=True),
    )
    AscendConfig._validate_sparse_c8_kv_offload_compatibility(config)


def test_c8_prolog_prefill_does_not_treat_indexer_as_v():
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    impl.enable_sparse_sfa_c8 = True
    impl._current_attn_metadata = SimpleNamespace(slot_mapping=torch.tensor([1]))
    impl._offload_layer_name = lambda: "layer"
    impl._is_decode_only = lambda metadata: False
    impl._in_graph_runtime = lambda: False
    impl._cpu_cache_pair = lambda manager, layer: ("host", None)
    manager = MagicMock()
    main, indexer = torch.empty(8, 16, dtype=torch.int8), torch.empty(8, 4)
    with (
        patch(ATTENTION + ".get_sparse_kv_offload_manager", return_value=manager),
        patch(ATTENTION + "._check_device_kv_cache_exist"),
        patch.object(AscendSFAImpl, "_sfa_preprocess_prolog_v3", return_value=("q",)),
    ):
        assert impl._sfa_preprocess_prolog_v3(None, (main, indexer), None, None, None) == ("q",)
    assert manager.offload_new_kv.call_args.kwargs["k_cache_npu"] is main
    assert manager.offload_new_kv.call_args.kwargs["v_cache_npu"] is None


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_native_prefill_writes_paged_packed_kv_before_offload(dtype):
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    impl.lookup_backend = "turbo_lookup"
    impl.enable_sparse_sfa_c8 = True
    impl._is_decode_only = lambda metadata: False
    impl._offload_layer_name = lambda: "layer"
    impl._in_graph_runtime = lambda: False
    impl.kv_a_layernorm = SimpleNamespace(weight=None, variance_epsilon=1e-5)
    impl.kv_lora_rank, impl.qk_rope_head_dim = 8, 4
    impl.c8_k_cache_dtype, impl.sfa_qsfa_tile_size = dtype, 128
    parts = [torch.arange(n, dtype=torch.uint8).reshape(2, -1).view(dtype) for n in (8, 16, 8)]
    packed = torch.cat([x.view(torch.uint8) for x in (parts[1], parts[0], parts[2])], dim=-1)
    device_cache = torch.zeros(8, 16, dtype=torch.uint8).view(dtype)
    host_cache = torch.zeros_like(device_cache.view(torch.uint8)).view(dtype)
    manager = make_manager()
    manager.k_caches_cpu, manager.v_caches_cpu = [host_cache], [torch.empty(8, 0, dtype=dtype)]
    slots = torch.tensor([6, 2])

    def scatter(target, indices, values):
        target.view(torch.uint8).index_copy_(0, indices.flatten(), values.view(torch.uint8))

    with (
        patch(ATTENTION + ".get_sparse_kv_offload_manager", return_value=manager),
        patch(ATTENTION + "._check_device_kv_cache_exist"),
        patch(ATTENTION + ".custom_kv_rmsnorm_rope", return_value=tuple(parts)),
        patch(ATTENTION + ".torch_npu.npu_scatter_nd_update_", side_effect=scatter),
    ):
        impl.exec_kv(torch.empty(2, 12), None, None, (device_cache,), slots, SimpleNamespace())
    assert torch.equal(device_cache.view(torch.uint8)[slots], packed)
    assert torch.equal(host_cache.view(torch.uint8)[slots], packed)


def test_packed_prefill_suppresses_adjacent_duplicate_groups():
    manager = make_manager(656)
    source = torch.ones(8, 656, dtype=torch.int8)
    target = torch.zeros_like(source)
    manager._offload_packed_prefill(torch.tensor([0, 1, 2, 3, -1, 7]), target, source, True)
    assert manager.d2h_lengths_npu[:6].tolist() == [1312, 0, 1312, 0, 0, 0]
    assert torch.equal(target[[0, 1, 2, 3, 7]], source[[0, 1, 2, 3, 7]])
    assert torch.equal(target[[4, 5, 6]], torch.zeros(3, 656, dtype=torch.int8))
