# SPDX-License-Identifier: Apache-2.0
"""Run actual allocation/budget helpers with CPU tensors; no NPU claims."""

import __future__

import ast
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch

SOURCE = (
    Path(__file__).resolve().parents[3]
    / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py"
)


class CpuAllocation:
    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, *args, **kwargs):
        kwargs["device"] = "cpu"
        return torch.empty(*args, **kwargs)


def helpers():
    tree = ast.parse(SOURCE.read_text())
    names = {
        "allocate_kv_offload_topk_buffer_pair",
        "allocate_kv_offload_topk_profile_buffers",
        "plan_sparse_kv_offload_memory",
    }
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SparseKVOffloadManager")
    nodes += [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "allocate_resident_backing"]
    ns = dict(
        torch=CpuAllocation(),
        _SPARSE_KV_OFFLOAD_MANAGER=None,
        logger=SimpleNamespace(info_once=lambda *args: None, warning_once=lambda *args: None),
        SparseKVOffloadMemoryBudget=SimpleNamespace,
        _CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER=0,
        _VLLM_NULL_BLOCK_COUNT=1,
        cdiv=lambda a, b: (a + b - 1) // b,
    )
    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec", flags=__future__.annotations.compiler_flag
        ),
        ns,
    )
    return ns


def manager(ns, count=79):
    names = [f"layer.{i}.attn" for i in range(count)]
    config = SimpleNamespace(
        speculative_config=None,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(kv_lora_rank=2, qk_rope_head_dim=1)),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1, max_num_seqs=1),
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )
    m = SimpleNamespace(
        vllm_config=config,
        _resident_arena=None,
        _resident_arena_used=0,
        _resident_arena_stride=0,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=names + [n + ".indexer" for n in names])]
        ),
    )
    m.allocate_resident_backing = MethodType(ns["allocate_resident_backing"], m)
    ns["_SPARSE_KV_OFFLOAD_MANAGER"] = m
    return m


def test_78_main_layers_plus_mtp_use_one_disjoint_backing():
    ns = helpers()
    m = manager(ns)
    views = [m.allocate_resident_backing(96) for _ in range(79)]
    assert len({v.untyped_storage().data_ptr() for v in views}) == 1
    assert [v.storage_offset() for v in views] == list(range(0, 79 * 96, 96))
    for i, view in enumerate(views):
        view.fill_(i)
    assert [int(v[0]) for v in views] == list(range(79))
    with pytest.raises(ValueError, match="exceed"):
        m.allocate_resident_backing(96)
    assert m._resident_arena_used == 79 * 96


def test_profile_does_not_consume_model_arena_even_with_same_manager_config():
    ns = helpers()
    m = manager(ns, 2)
    sparse = SimpleNamespace(transfer_backend="kvio", lookup_backend="cpu", topk_buffer_size=4)
    ns["allocate_kv_offload_topk_buffer_pair"](m.vllm_config, sparse)
    before = m._resident_arena_used
    specs = {"a": SimpleNamespace(store_on_host=True), "b": SimpleNamespace(store_on_host=True)}
    profile = ns["allocate_kv_offload_topk_profile_buffers"](specs, m.vllm_config, sparse)
    assert m._resident_arena_used == before
    assert all(k.untyped_storage().data_ptr() != m._resident_arena.data_ptr() for k, _ in profile)
    ns["allocate_kv_offload_topk_buffer_pair"](m.vllm_config, sparse)
    assert m._resident_arena_used == m._resident_arena.numel()


@pytest.mark.parametrize("provider,backend,extra", [("ubc", "kvio", 64), ("umc", "kvio", 0), ("ubc", "memfabric", 0)])
def test_only_ubc_accounts_compact_offset_and_size_tables(provider, backend, extra):
    ns = helpers()
    hosts = [
        SimpleNamespace(page_size_bytes=1024, block_size=128, max_memory_usage_bytes=lambda _: 1024000)
        for _ in range(2)
    ]
    devices = [SimpleNamespace(page_size_bytes=512, block_size=128, max_memory_usage_bytes=lambda _: 512000)]
    ns["_split_host_device_kv_specs"] = lambda _: (hosts, devices)
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=1))
    budget = ns["plan_sparse_kv_offload_memory"](
        {}, config, 51200, 2048000, False, SimpleNamespace(transfer_backend=backend, kvio_runtime=provider)
    )
    assert budget.npu_limit_blocks == 51200 // (512 + extra)
    assert budget.planned_device_bytes == budget.final_num_blocks * (512 + extra)
    assert budget.planned_host_bytes == budget.final_num_blocks * 2048
    assert budget.final_planner_bytes == budget.final_num_blocks * (2048 + 512)
