# SPDX-License-Identifier: Apache-2.0
"""TP-shared remote arenas and registered-source routing, using CPU metadata."""

import importlib.util
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location("model_pool_api", root / "vllm_ascend/ops/urma_gather.py")
    pool_api = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, pool_api)
    spec.loader.exec_module(pool_api)

    class Pool:
        def __init__(self, regions, **config):
            self.regions, self.config, self.device = regions, config, torch.device("cpu")
            capacity = config["max_io"]
            self.workspace = [torch.zeros(2 if i == 0 else capacity, dtype=torch.int64) for i in range(5)]
            self.workspace += [
                torch.zeros(1, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int32),
            ]
            self.transfers = []

        def transaction(self):
            return nullcontext()

        def __call__(self, *args):
            return self

        def transfer(self, opcode):
            self.transfers.append(opcode)

        def check(self):
            if self.workspace[7].item():
                raise RuntimeError("transport failed")

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.urma_gather",
        SimpleNamespace(RemotePlane=pool_api.RemotePlane, UrmaGatherPool=Pool),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.vllm_ascend_C", SimpleNamespace())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    monkeypatch.setattr(torch.ops, "kvio_ubc", SimpleNamespace(physical_device_id=lambda _: 7))
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda output, value, **kwargs: output.__setitem__(slice(None), [value] * len(output)),
    )
    spec = importlib.util.spec_from_file_location(
        "model_storage_api", root / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/urma_model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("widths", [(656, 0), (512, 64)])
@pytest.mark.parametrize("rank", [0, 1, 7])
@pytest.mark.parametrize("dp_rank", [0, 1])
def test_tp_shared_arenas_and_owner_sources(api, widths, rank, dp_rank):
    kdim, vdim = widths
    keys = [torch.zeros(1, 32, 1, kdim, dtype=torch.uint8) for _ in range(2)]
    values = [torch.zeros(1, 32, 1, vdim, dtype=torch.uint8) for _ in range(2)]
    hostk = [torch.empty(8, 4, 1, kdim, dtype=torch.uint8, device="meta") for _ in range(2)]
    hostv = [torch.empty(8, 4, 1, vdim, dtype=torch.uint8, device="meta") for _ in range(2)]
    sourcek = [torch.zeros(8, 4, 1, kdim, dtype=torch.uint8) for _ in range(2)]
    sourcev = [torch.zeros(8, 4, 1, vdim, dtype=torch.uint8) for _ in range(2)]
    m = SimpleNamespace(
        sparse_kv_offload_config=SimpleNamespace(
            keep_device_kv_cache=True,
            urma_config=dict(
                library="lib",
                kernel="kernel",
                endpoint="private",
                device_names={"7": "physical7"},
                completion_interval=4,
                max_inflight=64,
            ),
        ),
        offload_layer_names=["a", "b"],
        topk_buffers_k=keys,
        topk_buffers_v=values,
        k_caches_cpu=hostk,
        v_caches_cpu=hostv,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=dp_rank)),
        tp_rank=rank,
        tp_size=8,
        tp_group=SimpleNamespace(all_reduce=lambda value: value.clone(), cpu_group=None),
        block_size=4,
        token_size_bytes_k=kdim,
        token_size_bytes_v=vdim,
        _get_offload_layer_id=["a", "b"].index,
        max_num_tokens=16,
        num_layers=2,
        npu_pool_capacity=1,
        _as_cache_tuple=tuple,
    )
    caches = {
        name: (sourcek[i], sourcev[i], hostk[i], hostv[i], keys[i], values[i])
        for i, name in enumerate(m.offload_layer_names)
    }
    storage = api.UrmaModelStorage(m, caches)
    span = 2 * 8 * 4 * (kdim + vdim)
    assert storage.arena_bytes == span
    assert storage.pool.config["remote_bytes"] == (dp_rank + 1) * span
    assert storage.pool.config["device_name"] == "physical7"
    assert storage.pool.config["completion_interval"] == 4
    assert storage.pool.config["max_inflight"] == 64
    for (layer, plane), remote in storage.remote.items():
        assert dp_rank * span <= remote.offset <= (dp_rank + 1) * span
        width = widths[plane]
        if width:
            assert remote.offset + remote.pages * 4 * width <= (dp_rank + 1) * span
            if rank == 0:
                source = (sourcek, sourcev)[plane][layer]
                assert storage.pool.regions[storage.source_ids[layer, plane]] is source
            else:
                assert (layer, plane) not in storage.source_ids
            assert storage.by_pointer[(keys, values)[plane][layer].data_ptr()] == (layer, plane)
    assert len(storage.pool.regions) == (2 if not vdim else 4) * (2 if rank == 0 else 1)

    # The prefetch owner registers hot buffers, never the owner's PUT sources.
    stream = object()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.npu, "stream", lambda _: nullcontext(), raising=False)
        patch.setattr(torch.npu, "current_stream", lambda: stream, raising=False)
        storage.bind_prefetch_stream(stream)
        prefetch = storage.prefetch_pool
        storage.bind_prefetch_stream(stream)
        assert storage.prefetch_pool is prefetch
        assert len(prefetch.regions) == len(storage.hot_ids)
        assert prefetch.workspace[0].data_ptr() != storage.pool.workspace[0].data_ptr()
        with pytest.raises(ValueError, match="immutable"):
            storage.bind_prefetch_stream(object())
        args = (None, None, None, None, keys[0], values[0], None, None, None, 4, 2080, 8)
        assert storage(*args) is prefetch
        patch.setattr(torch.npu, "current_stream", lambda: object())
        assert storage(*args) is storage.pool

    planned = []
    agreements = []
    m.tp_group = SimpleNamespace(all_reduce=lambda value: agreements.append("agree") or value.clone(), cpu_group=None)
    monkeypatch = pytest.MonkeyPatch()
    with monkeypatch.context() as patch:
        patch.setitem(
            sys.modules,
            "vllm_ascend.ops.triton.kvio_urma",
            SimpleNamespace(plan_tokens=lambda *args, **kwargs: planned.append((args, kwargs))),
        )
        patch.setattr(torch.npu, "current_stream", lambda: SimpleNamespace(record_event=lambda: None), raising=False)
        storage.prefill("a", torch.tensor([0, 1], dtype=torch.int32))
        assert agreements == []
        storage.writeback(SimpleNamespace(num_decodes=0), None)
        assert agreements == ["agree"]
    assert len(planned) == ((1 if vdim == 0 else 2) if rank == 0 else 0)
    assert storage.pool.transfers == [0x45] * len(planned)

    # A communicator may allocate a new result. A peer failure must poison
    # this rank even when its local transport succeeded.
    m.tp_group = SimpleNamespace(all_reduce=lambda value: torch.ones_like(value))
    storage._agree()
    assert storage.pool.workspace[7].item() == -53
    with pytest.raises(RuntimeError, match="transport failed"):
        storage.pool.check()


@pytest.mark.parametrize("main_error,prefetch_error,expected", [(0, -55, -55), (-53, -55, -53), (0, 0, 0)])
def test_prefetch_errors_join_the_main_sticky_latch(api, main_error, prefetch_error, expected):
    storage = api.UrmaModelStorage.__new__(api.UrmaModelStorage)
    storage.pool = SimpleNamespace(workspace=[None] * 7 + [torch.tensor([main_error], dtype=torch.int32)])
    storage.prefetch_pool = SimpleNamespace(workspace=[None] * 7 + [torch.tensor([prefetch_error], dtype=torch.int32)])
    storage.join_prefetch()
    assert storage.pool.workspace[7].item() == expected


@pytest.mark.parametrize("method", ["capture_scope", "transaction"])
def test_graph_scope_retains_both_queue_owners_until_scope_exit(api, method):
    events = []

    @contextmanager
    def scope(name):
        events.append((name, "enter"))
        try:
            yield
        finally:
            events.append((name, "exit"))

    storage = api.UrmaModelStorage.__new__(api.UrmaModelStorage)
    storage.pool = SimpleNamespace(**{method: lambda: scope("main")})
    storage.prefetch_pool = SimpleNamespace(**{method: lambda: scope("prefetch")})
    with getattr(storage, method)():
        assert events == [("main", "enter"), ("prefetch", "enter")]
    assert events == [("main", "enter"), ("prefetch", "enter"), ("prefetch", "exit"), ("main", "exit")]


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn, torch.bfloat16])
def test_tail_wrapper_uses_byte_view_for_packed_payload(monkeypatch, dtype):
    from vllm_ascend.ops.triton import sparse_offload_plan as tail_module

    observed = {}

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                observed["cache"] = args[0]

            return launch

    monkeypatch.setattr(tail_module, "_prepare_tail_pages", Kernel())
    cache = torch.empty((1, 16, 1, 16), dtype=dtype)
    host = torch.empty((8, 4, 1, 16), dtype=dtype)
    metadata = SimpleNamespace(
        num_decodes=1,
        req_ids_tensor=torch.ones(1, dtype=torch.int32),
        seq_lens=torch.ones(1, dtype=torch.int32),
        cum_query_lens=torch.ones(1, dtype=torch.int32),
        block_table=torch.zeros((1, 2), dtype=torch.int32),
    )
    state = torch.zeros(1, dtype=torch.int32)
    tail_module.prepare_tail_pages(
        cache,
        host,
        metadata,
        state,
        state,
        state,
        state,
        state,
        state,
        state,
        state,
        4,
        True,
        host_address=torch.zeros(1, dtype=torch.int64),
    )
    actual = observed["cache"]
    assert actual.dtype == (torch.int8 if cache.element_size() == 1 else dtype)
    assert actual.data_ptr() == cache.data_ptr()
    assert (
        actual.shape == cache.shape and actual.numel() * actual.element_size() == cache.numel() * cache.element_size()
    )


def test_restore_snapshot_uses_assigned_remote_blocks(api):
    storage = api.UrmaModelStorage.__new__(api.UrmaModelStorage)
    storage.shared_layout = None
    storage.snapshot_staging_id = 0
    storage.remote = {(2, 0): api.RemotePlane(1000, 16)}
    staging = torch.empty(8, dtype=torch.uint8)
    storage.pool = api.UrmaGatherPool([staging], max_io=4)
    count, ids, offsets, lengths, remote, error, *_ = storage.pool.workspace
    storage.ws = SimpleNamespace(
        io_nums=count, mr_ids=ids, mr_offsets=offsets, block_lengths=lengths, remote_offsets=remote, error_code=error
    )
    sent = []

    def transfer(opcode):
        sent.append((opcode, remote[: count[0]].tolist(), staging[: count[0] * 4].tolist()))

    storage.pool.transfer = transfer
    storage.put_snapshot_blocks(2, 0, [6, 3, 7], torch.arange(12, dtype=torch.uint8).reshape(3, 4))
    assert sent == [(0x45, [1024, 1012], list(range(8))), (0x45, [1028], list(range(8, 12)))]
    with pytest.raises(ValueError, match="block range"):
        storage.put_snapshot_blocks(2, 0, [1, 1], torch.zeros((2, 4), dtype=torch.uint8))


def test_writeback_ignores_graph_padding(api, monkeypatch):
    storage = api.UrmaModelStorage.__new__(api.UrmaModelStorage)
    storage.manager = SimpleNamespace(
        tail_tags=None,
        tail_valid=None,
        tail_dirty=None,
        tail_request_pools=None,
        tail_host_blocks=None,
        tail_confirmed=None,
        npu_pool_capacity=16,
        num_layers=1,
        block_size=128,
        tp_rank=0,
    )
    storage.geometry = storage.snapshot = storage.ws = storage.counters = None
    storage.pool = api.UrmaGatherPool([torch.zeros(1)], max_io=2)
    storage._agree = lambda: None
    rows = []
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.triton.kvio_writeback",
        SimpleNamespace(
            plan_writeback=lambda *args: rows.append(args[-1]),
            validate_writeback=lambda *args: None,
            commit_writeback=lambda *args, **kwargs: None,
        ),
    )
    monkeypatch.setattr(torch.npu, "current_stream", lambda: SimpleNamespace(record_event=lambda: None), raising=False)
    storage.writeback(SimpleNamespace(num_decodes=16), torch.zeros((1, 4), dtype=torch.int32))
    assert rows == [1]
    assert storage.pool.transfers == [0x45]
