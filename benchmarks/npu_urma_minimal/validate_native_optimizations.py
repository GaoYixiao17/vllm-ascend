#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Small-HBM native ABI4 group reuse, Graph replay and async stream contracts.

No model weights are loaded. The source is initialized by NPU PUT into actual
remote Host DRAM; every GET writes directly to its final registered KV cache.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import NativeUrmaStorage
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager

PAGE, TOPK, KB, VB = 128, 2048, 576, 64


class Fixture:
    def __init__(self, args, *, native=True):
        self.args, self.rows = args, args.rows
        q = self.rows
        self.tokens = max(4096, q * TOPK)
        self.slots, self.stride = 8192 + q * TOPK, 8192 + q * TOPK + 3 * PAGE
        opt = dict(device="npu", dtype=torch.int32)
        self.query_cpu = torch.arange(TOPK)[None].repeat(q, 1) + torch.arange(q)[:, None] * TOPK
        self.query = self.query_cpu.to(**opt)
        self.index = torch.empty((1, 81920), **opt)
        self.reverse = torch.empty((1, self.slots), **opt)
        self.free_initial = (
            (
                torch.arange(q)[:, None, None] * 1024
                + torch.arange(2)[None, :, None] * (self.slots // 2)
                + torch.arange(1024)[None, None, :]
                + 4096
            )
            .flatten()[None]
            .to(**opt)
        )
        self.free = torch.empty_like(self.free_initial)
        self.heads = torch.empty((1, q * 32), **opt)
        self.ids = torch.ones(1, device="npu", dtype=torch.int64)
        self.lengths = torch.tensor([self.tokens + q], **opt)
        self.cumulative = torch.tensor([q], **opt)
        self.table = torch.arange(81920 // PAGE, **opt)[None]
        self.physical = torch.full((q, 2), 99, **opt)
        self.names = ["layer0", "layer1"]
        self.keys = [torch.empty((1, self.stride, 1, KB), device="npu", dtype=torch.uint8) for _ in self.names]
        self.values = [torch.empty((1, self.stride, 1, VB), device="npu", dtype=torch.uint8) for _ in self.names]
        self.source, self.source_npu = [], []
        for layer in range(2):
            planes = []
            for plane, width in enumerate((KB, VB)):
                i = torch.arange(self.tokens * width, dtype=torch.int32)
                raw = ((i * 17 + (i >> 8) * 3 + (layer * 2 + plane + 1) * 13) % 251).to(torch.uint8)
                planes.append(raw.view(self.tokens // PAGE, PAGE, 1, width))
            self.source.append(planes)
            self.source_npu.append([x.to("npu") for x in planes])
        geometry = [[torch.empty_like(x, device="meta") for x in self.source[layer]] for layer in range(2)]
        config = SimpleNamespace(
            kvio_urma_endpoint=args.endpoint,
            kvio_urma_library=args.library,
            kvio_urma_kernel=args.kernel,
            kvio_urma_device=getattr(args, "urma_device", "udmac0d1e2"),
            kvio_urma_devices=getattr(args, "device_map", {}),
            kvio_urma_aivs=args.aivs,
            kvio_urma_window=args.window,
            kvio_urma_fused_gather=getattr(args, "fused_gather", False),
        )
        self.backend = None
        if native:
            self.backend = NativeUrmaStorage(
                self.names,
                self.keys,
                self.values,
                [x[0] for x in geometry],
                [x[1] for x in geometry],
                q,
                native_config=config,
            )
            if getattr(args, "initialize_remote", True):
                for name, planes in zip(self.names, self.source_npu):
                    self.backend.upload_snapshot(name, *planes)
            self.backend.check_step()
        self.ready = [torch.empty((q, 1, 2096), device="npu", dtype=torch.int16) for _ in self.names]
        self.graphs = []

    def reset(self, rate, shift=0):
        self.query_cpu = (
            torch.arange(TOPK)[None].repeat(self.rows, 1) + torch.arange(self.rows)[:, None] * TOPK + shift
        ) % self.tokens
        self.query.copy_(self.query_cpu.to(torch.int32))
        self.hits = torch.unique(self.query_cpu[:, : int(TOPK * rate)])
        self.resident = torch.cat((torch.arange(4096), torch.arange(self.slots // 2, self.slots // 2 + 4096)))[
            : self.hits.numel()
        ]
        index = torch.full((1, 81920), -1, dtype=torch.int32)
        reverse = torch.full((1, self.slots), -1, dtype=torch.int32)
        index[0, self.hits] = self.resident.to(torch.int32)
        reverse[0, self.resident] = self.hits.to(torch.int32)
        self.index.copy_(index)
        self.reverse.copy_(reverse)
        self.free.copy_(self.free_initial)
        self.heads.zero_()
        self.physical.fill_(99)
        for layer in range(2):
            for cache, source, width in zip((self.keys[layer], self.values[layer]), self.source_npu[layer], (KB, VB)):
                cache.fill_(0xA5)
                if self.hits.numel():
                    cache.view(self.stride, width).index_copy_(
                        0, self.resident.to("npu"), source.view(self.tokens, width)[self.hits.to("npu")]
                    )

    def lookup(self):
        q = self.rows
        result = torch.ops._C_ascend.dsa_lookup_prepare_plan(
            self.index,
            self.reverse,
            self.free,
            self.heads,
            self.query,
            self.ids,
            self.lengths,
            self.cumulative,
            self.table,
            q - 1,
            self.stride,
            False,
            False,
            True,
            0,
            True,
        )
        packed = result[2]
        offset = q * (TOPK + 6)
        query = packed[offset : offset + q * TOPK].view(q, TOPK)
        offset += q * TOPK + 4 * q
        prefix = packed[offset : offset + 3 * q].view(3, q)[0]
        table = packed[offset + 3 * q : offset + 3 * q + q * self.table.shape[1]].view(q, -1)
        return SimpleNamespace(
            topk=query,
            membership=result[1].unsqueeze(1),
            miss_ranks=result[3],
            block_table=self.physical,
            control_offset=2080,
            storage_logical_cache={},
            common_inputs=SimpleNamespace(stable_prefix_lens=prefix, full_kv_block_table=table),
        )

    def gather(self, plan):
        for layer, name in enumerate(self.names):
            self.backend.gather(
                name, plan, plan.membership, self.keys[layer], self.values[layer], PAGE, consumer_plan=self.ready[layer]
            )

    def check(self, plan, layers=2):
        self.backend.check_step()
        count = int((plan.membership[..., 32:2080].cpu() < 0).sum()) * 2
        ws = self.backend.primitive.workspace
        assert int(ws.wait_out.cpu()[0]) == count == int(ws.io_nums.cpu()[0])
        assert len(plan.storage_logical_cache) == 1, "same group recomputed its logical translation"
        for layer in range(layers):
            codes = self.ready[layer][..., 32:2080].cpu().long().view(self.rows, TOPK)
            assert bool((codes > 0).all())
            for cache, source, width in zip((self.keys[layer], self.values[layer]), self.source[layer], (KB, VB)):
                expected = torch.full((self.stride, width), 0xA5, dtype=torch.uint8)
                flat = source.view(self.tokens, width)
                expected[self.resident] = flat[self.hits]
                for row in range(self.rows):
                    expected[codes[row] - 1] = flat[self.query_cpu[row]]
                torch.testing.assert_close(cache.cpu().view(self.stride, width), expected)
        return count

    def close(self):
        torch.npu.synchronize()
        for graph in self.graphs:
            graph.reset()
        self.graphs.clear()
        if self.backend is not None:
            self.backend.close()


def graph_and_group(fixture):
    records = []
    stream = torch.npu.Stream()
    for rate in (0.0, 0.9, 1.0):
        fixture.reset(rate)
        with torch.npu.stream(stream):
            plan = fixture.lookup()
            fixture.gather(plan)
        stream.synchronize()
        count = fixture.check(plan)
        records.append(dict(mode="eager_group", hit_rate=rate, descriptors_per_layer=count, layers=2, status="PASS"))
    # Warm up this context on exactly the stream used for capture.
    fixture.reset(0.0)
    with torch.npu.stream(stream):
        plan = fixture.lookup()
        fixture.gather(plan)
    stream.synchronize()
    before = fixture.backend.stats["gather_calls"]
    graph = torch.npu.NPUGraph()
    fixture.graphs.append(graph)
    with fixture.backend.primitive.capture_scope(), torch.npu.graph(graph, stream=stream):
        captured = fixture.lookup()
        fixture.gather(captured)
    assert fixture.backend.stats["gather_calls"] == before, "native work escaped capture"
    for step, rate in enumerate((0.0, 0.9, 1.0, 0.9, 0.0, 1.0)):
        fixture.reset(rate, shift=17 * step)
        previous = fixture.backend.stats["get_descriptors"]
        fixture.backend.primitive.replay(graph)
        torch.npu.synchronize()
        count = fixture.check(captured)
        assert fixture.backend.stats["get_descriptors"] - previous == count * 2
        records.append(
            dict(
                mode="graph_group",
                hit_rate=rate,
                query_shift=17 * step,
                descriptors_per_layer=count,
                layers=2,
                status="PASS",
            )
        )
    return records, graph, captured


def make_manager(fixture, stream):
    manager = object.__new__(SparseKVOffloadManager)
    manager.native_storage, manager.kvio_stream = fixture.backend, stream
    manager.topk_buffers_k, manager.topk_buffers_v = fixture.keys, fixture.values
    manager.block_size = PAGE
    manager.max_num_topk_rows = fixture.rows
    manager.lookup_backend = "turbo_lookup"
    manager.storage_backend = None
    manager._get_offload_layer_id = lambda name: fixture.names.index(name)
    return manager


def manager_graph(fixture):
    producer, comm = torch.npu.Stream(), torch.npu.Stream()
    manager = make_manager(fixture, comm)

    def run():
        plan = fixture.lookup()
        for layer, name in enumerate(fixture.names):
            manager.gather_kv(name, plan, plan.membership, consumer_plan=fixture.ready[layer])
        return plan

    fixture.reset(0.0)
    with torch.npu.stream(producer):
        run()
    producer.synchronize()
    before = fixture.backend.stats["gather_calls"]
    graph = torch.npu.NPUGraph()
    fixture.graphs.append(graph)
    with torch.npu.graph(graph, stream=producer):
        captured = run()
    assert fixture.backend.stats["gather_calls"] == before, "manager work escaped capture"
    records = []
    for step, rate in enumerate((0.0, 0.9, 1.0)):
        fixture.reset(rate, shift=101 * step)
        previous = fixture.backend.stats["get_descriptors"]
        fixture.backend.primitive.replay(graph)
        torch.npu.synchronize()
        count = fixture.check(captured)
        assert fixture.backend.stats["get_descriptors"] - previous == 2 * count
        records.append(
            dict(mode="manager_multistream_graph", hit_rate=rate, descriptors_per_layer=count, layers=2, status="PASS")
        )
    previous = fixture.backend.stats["get_descriptors"]
    before_calls = fixture.backend.stats["gather_calls"]
    expected = 0
    # Match a model runner's serial raw replay on one producer stream: no
    # per-replay host synchronization or primitive wrapper is required here.
    with torch.npu.stream(producer):
        for step, rate in enumerate((0.0, 1.0, 0.9)):
            fixture.reset(rate, shift=211 + step * 37)
            graph.replay()
            expected += 2 * 2 * fixture.rows * (TOPK - int(TOPK * rate))
    torch.npu.current_stream().wait_event(producer.record_event())
    torch.npu.synchronize()
    fixture.check(captured)
    assert fixture.backend.stats["get_descriptors"] - previous == expected
    assert fixture.backend.stats["gather_calls"] - before_calls == 6
    records.append(
        dict(
            mode="manager_serial_raw_replay",
            status="PASS",
            replays=3,
            descriptors_all_layers=expected,
            host_sync_between_replays=False,
        )
    )
    return records, graph, captured


def overlap(fixture):
    compute, comm = torch.npu.Stream(), torch.npu.Stream()
    a = torch.ones((256, 256), device="npu", dtype=torch.float16)
    b = torch.ones_like(a)
    out = torch.empty_like(a)
    with torch.npu.stream(compute):
        torch.mm(a, b, out=out)
    compute.synchronize()
    graph = torch.npu.NPUGraph()
    fixture.graphs.append(graph)
    with torch.npu.graph(graph, stream=compute):
        for _ in range(512):
            torch.mm(a, b, out=out)
    manager = make_manager(fixture, comm)
    fixture.reset(0.0, shift=53)
    plan = fixture.lookup()
    origin, c0, c1, g0, g1 = [torch.npu.Event(enable_timing=True) for _ in range(5)]
    origin.record()
    with torch.npu.stream(compute):
        compute.wait_event(origin)
        c0.record()
        graph.replay()
        c1.record()
    method = "gather_logical" if fixture.backend.primitive.logical_gather_enabled else "transfer"
    original = getattr(fixture.backend.primitive, method)

    def timed_transfer(*args, **kwargs):
        g0.record()
        result = original(*args, **kwargs)
        g1.record()
        return result

    setattr(fixture.backend.primitive, method, timed_transfer)
    try:
        _, completed = manager.gather_kv_async(fixture.names[0], plan, plan.membership, consumer_plan=fixture.ready[0])
        torch.npu.current_stream().wait_event(completed)
        torch.npu.current_stream().wait_event(c1)
        torch.npu.synchronize()
    finally:
        setattr(fixture.backend.primitive, method, original)
    fixture.check(plan, layers=1)
    torch.testing.assert_close(out.cpu(), torch.full((256, 256), 256, dtype=torch.float16))
    intervals = {
        "compute_start_ms": origin.elapsed_time(c0),
        "compute_end_ms": origin.elapsed_time(c1),
        "get_start_ms": origin.elapsed_time(g0),
        "get_end_ms": origin.elapsed_time(g1),
    }
    overlap_ms = max(
        0,
        min(intervals["compute_end_ms"], intervals["get_end_ms"])
        - max(intervals["compute_start_ms"], intervals["get_start_ms"]),
    )
    return dict(
        mode="async_compute_get",
        status="PASS",
        **intervals,
        overlap_ms=overlap_ms,
        overlap_observed=overlap_ms > 0,
        scope="512 independent 256x256 FP16 matmuls vs native GET/finish",
    )


def poison(fixture, graph, captured):
    fixture.reset(0.0)
    fixture.table.fill_(-1)
    fixture.backend.primitive.replay(graph)
    torch.npu.synchronize()
    assert fixture.backend.error_code() == -53
    assert int(fixture.backend.primitive.workspace.wait_out.cpu()[0]) == -1
    assert bool((fixture.physical.cpu() == 0).all())
    assert all(bool((r[..., 32:2080].cpu() == 0).all()) for r in fixture.ready)
    fixture.table.copy_(torch.arange(fixture.table.numel(), device="npu", dtype=torch.int32)[None])
    fixture.reset(0.0)
    fixture.backend.primitive.replay(graph)
    torch.npu.synchronize()
    assert fixture.backend.error_code() == -53, "graph replay cleared a poisoned context"
    try:
        fixture.backend.check_step()
    except RuntimeError:
        pass
    else:
        raise AssertionError("failed batch was accepted")
    return dict(mode="graph_error_latch", status="PASS", error=-53)


def main(args):
    torch.npu.set_device(0)
    torch.npu.set_per_process_memory_fraction(0.005)
    from triton.tools.get_ascend_devices import is_compile_on_910_95

    assert is_compile_on_910_95, "A5 must be detected before Python imports Triton"
    args.output.mkdir(exist_ok=False, parents=True)
    fixture = Fixture(args)
    records = []
    try:
        records, graph, captured = graph_and_group(fixture)
        (args.output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
        manager_records, graph, captured = manager_graph(fixture)
        records.extend(manager_records)
        (args.output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
        records.append(overlap(fixture))
        records.append(poison(fixture, graph, captured))
        records.append(
            dict(mode="memory", allocated=torch.npu.max_memory_allocated(), reserved=torch.npu.max_memory_reserved())
        )
        (args.output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
        print(json.dumps(records, indent=2), flush=True)
    finally:
        fixture.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "library", "kernel"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rows", type=int, choices=(1, 4), default=4)
    p.add_argument("--urma-device", default="udmac0d1e2", help="Local NPU-side RA endpoint; topology-dependent")
    p.add_argument("--aivs", type=int, default=2)
    p.add_argument("--fused-gather", action="store_true", help="Use experimental two-launch logical URMA Gather")
    p.add_argument("--window", type=int, choices=(1, 2, 4, 8, 16), default=16)
    main(p.parse_args())
