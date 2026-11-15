#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Actual Lookup and bytes parity for mapped and remote storage adapters."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from validate_native_optimizations import KB, PAGE, TOPK, VB, Fixture

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager


def check_bytes(f):
    for layer in range(2):
        codes = f.ready[layer][..., 32:2080].cpu().long().view(f.rows, TOPK)
        assert bool((codes > 0).all())
        for cache, source, width in zip((f.keys[layer], f.values[layer]), f.source[layer], (KB, VB)):
            expected = torch.full((f.stride, width), 0xA5, dtype=torch.uint8)
            flat = source.view(f.tokens, width)
            expected[f.resident] = flat[f.hits]
            for row in range(f.rows):
                expected[codes[row] - 1] = flat[f.query_cpu[row]]
            torch.testing.assert_close(cache.cpu().view(f.stride, width), expected)


def main(a):
    from memfabric_hybrid import offload

    torch.npu.set_device(0)
    torch.npu.set_per_process_memory_fraction(0.01)
    a.output.mkdir(exist_ok=False, parents=True)
    config = offload.OffloadConfig()
    config.device_id, config.reserve_size, config.alloc_size = 0, 256 << 20, 256 << 20
    config.world_size, config.rank_id, config.scene = 1, 0, offload.Scene.SHARED
    assert offload.initialize(config) == 0
    f = Fixture(a, native=a.backend != "memfabric")
    mapped = [[offload.empty(list(t.shape), dtype=t.dtype, pin_memory=True) for t in row] for row in f.source]
    for dst, src in zip(mapped, f.source):
        for x, y in zip(dst, src):
            x.copy_(y)
    records = []
    pools = []
    try:
        for backend in ("urma", "memfabric") if a.backend == "both" else (a.backend,):
            m = object.__new__(SparseKVOffloadManager)
            m.native_storage = f.backend if backend == "urma" else None
            m.storage_backend, m.kvio_stream = None, torch.npu.Stream()
            m.topk_buffers_k, m.topk_buffers_v = f.keys, f.values
            m.max_num_topk_rows, m.lookup_backend, m.block_size, m.tp_size = f.rows, "turbo_lookup", PAGE, 1
            m._get_offload_layer_id = f.names.index
            m.get_fused_overlap_cpu_kv_inputs = lambda name: mapped[f.names.index(name)]
            pool = m._get_storage_backend()
            pools.append(pool)

            def run(m=m):
                plan = f.lookup()
                for layer, name in enumerate(f.names):
                    m.gather_kv(name, plan, plan.membership, consumer_plan=f.ready[layer])
                return plan

            for rate in (0.0, 0.9, 1.0):
                f.reset(rate)
                plan = run()
                torch.npu.synchronize()
                pool.check_step()
                assert len(plan.storage_logical_cache) == 1
                check_bytes(f)
                records.append(dict(backend=backend, mode="eager", hit_rate=rate, status="PASS"))
                print(json.dumps(records[-1]), flush=True)
            f.reset(0.0)
            stream = torch.npu.Stream()
            stream.wait_event(torch.npu.current_stream().record_event())
            with torch.npu.stream(stream):
                run()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            f.graphs.append(graph)
            with torch.npu.graph(graph, stream=stream):
                run()
            for step, rate in enumerate((0.9, 1.0, 0.0)):
                f.reset(rate, 17 * (step + 1))
                graph.replay()
                torch.npu.synchronize()
                pool.check_step()
                check_bytes(f)
                records.append(dict(backend=backend, mode="graph", hit_rate=rate, status="PASS"))
                print(json.dumps(records[-1]), flush=True)
            if backend == "memfabric":
                # Use the supported byte-payload dtype for block PUT. The same
                # allocations were tested above by Gather as uint8 guard bytes.
                m.topk_buffers_k = [t.view(torch.int8) for t in f.keys]
                m.topk_buffers_v = [t.view(torch.int8) for t in f.values]
                shape = (2, 2, 1, 2)
                m.tail_tags = torch.full(shape, -1, dtype=torch.int32, device="npu")
                m.tail_dirty = torch.ones(shape, dtype=torch.int32, device="npu")
                m.tail_valid = torch.zeros((*shape, PAGE), dtype=torch.uint8, device="npu")
                m.tail_request_pools = torch.tensor([0], dtype=torch.int32, device="npu")
                m.tail_host_blocks = torch.tensor([[2, 1]], dtype=torch.int32, device="npu")
                m.tail_confirmed = torch.tensor([2 * PAGE - 4], dtype=torch.int32, device="npu")
                m.tp_rank = 0
                m.tail_addresses = torch.tensor(
                    [
                        [t.data_ptr() for t in f.keys],
                        [t.data_ptr() for t in f.values],
                        [row[0].data_ptr() for row in mapped],
                        [row[1].data_ptr() for row in mapped],
                    ],
                    dtype=torch.int64,
                    device="npu",
                )
                expected = [[t.clone() for t in row] for row in mapped]
                sampled = torch.full((1, 4), -1, dtype=torch.int64, device="npu")
                for accepted in range(5):
                    m.tail_tags[..., 0] = 2
                    m.tail_tags[..., 1] = 1
                    m.tail_dirty.fill_(1)
                    m.tail_valid.zero_()
                    m.tail_valid[..., 0, :4] = 1
                    m.tail_valid[..., 1, :] = 1
                    sampled.fill_(-1)
                    sampled[0, :accepted] = 42
                    for plane, caches in enumerate((f.keys, f.values)):
                        for layer, cache in enumerate(caches):
                            cache[:, -PAGE:].fill_(31 + plane * 2 + layer)
                    result = pool.put_blocks_async(SimpleNamespace(num_decodes=1), sampled)
                    result.wait_on(torch.npu.current_stream())
                    torch.npu.synchronize()
                    pool.check_step()
                    for layer, row in enumerate(mapped):
                        for plane, tensor in enumerate(row):
                            if accepted == 4:
                                expected[layer][plane][1].fill_(31 + plane * 2 + layer)
                            torch.testing.assert_close(tensor, expected[layer][plane])
                    assert bool((m.tail_dirty[..., 0].cpu() == 1).all())
                    assert bool((m.tail_dirty[..., 1].cpu() == int(accepted < 4)).all())
                    records.append(dict(backend=backend, mode="block_put", accepted=accepted, status="PASS"))
                    print(json.dumps(records[-1]), flush=True)
        (a.output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    finally:
        f.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("endpoint", "library", "kernel"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=("both", "urma", "memfabric"), default="both")
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--aivs", type=int, default=2)
    p.add_argument("--fused-gather", action="store_true", help="Use experimental two-launch logical URMA Gather")
    p.add_argument("--window", type=int, default=16)
    main(p.parse_args())
