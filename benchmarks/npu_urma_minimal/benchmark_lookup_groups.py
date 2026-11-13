#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Matched all-hit two-layer Lookup/Gather overhead with/without group reuse.

The Eager reference clears only the per-group logical cache between layers.
Graph and Eager use exactly two timing events per sample. Source upload, resets
and byte checks are excluded; NPU event intervals include host submission gaps.
"""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from validate_native_optimizations import Fixture


def main(args):
    torch.npu.set_device(0)
    torch.npu.set_per_process_memory_fraction(0.005)
    args.output.mkdir(parents=True, exist_ok=False)
    f = Fixture(args)
    results = []
    stream = torch.npu.Stream()
    try:

        def eager(reuse):
            plan = f.lookup()
            for layer, name in enumerate(f.names):
                if not reuse:
                    plan.kvio_logical_cache.clear()
                f.backend.gather(
                    name, plan, plan.membership, f.keys[layer], f.values[layer], 128, consumer_plan=f.ready[layer]
                )
            return plan

        f.reset(1.0)
        with torch.npu.stream(stream):
            eager(True)
        stream.synchronize()
        calls = f.backend.stats["gather_calls"]
        graph = torch.npu.NPUGraph()
        f.graphs.append(graph)
        with torch.npu.graph(graph, stream=stream):
            captured = eager(True)
        assert f.backend.stats["gather_calls"] == calls
        modes = ("eager_recompute", "eager_group_cache", "graph_group_cache")
        for repetition in range(2):
            for mode in modes if repetition == 0 else modes[::-1]:
                samples = []
                before = f.backend.stats["gather_calls"]
                for trial in range(args.warmup + args.iterations):
                    f.reset(1.0)
                    torch.npu.synchronize()
                    start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
                    with torch.npu.stream(stream):
                        start.record()
                        if mode == "graph_group_cache":
                            f.backend.primitive.replay(graph)
                            plan = captured
                        else:
                            plan = eager(mode == "eager_group_cache")
                        end.record()
                    end.synchronize()
                    if trial >= args.warmup:
                        samples.append(start.elapsed_time(end) * 1000)
                    if trial in (args.warmup, args.warmup + args.iterations - 1):
                        assert f.check(plan) == 0
                assert f.backend.stats["gather_calls"] - before == 2 * (args.warmup + args.iterations)
                record = dict(
                    round=repetition,
                    mode=mode,
                    rows=args.rows,
                    layers=2,
                    hit_rate=1.0,
                    get_descriptors=0,
                    warmup=args.warmup,
                    samples=len(samples),
                    p50_us=statistics.median(samples),
                    p95_us=sorted(samples)[max(0, int(len(samples) * 0.95) - 1)],
                    samples_us=samples,
                    status="PASS",
                )
                results.append(record)
                print(json.dumps(record), flush=True)
                (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        (args.output / "manifest.json").write_text(
            json.dumps(
                dict(
                    status="PASS",
                    scope="all_hit_Lookup_two_layer_Gather",
                    rounds=2,
                    planning_reuse_only_reference=True,
                    physical_device=3,
                    aivs=args.aivs,
                    window=args.window,
                    peak_allocated_bytes=torch.npu.max_memory_allocated(),
                    peak_reserved_bytes=torch.npu.max_memory_reserved(),
                ),
                indent=2,
            )
            + "\n"
        )
    finally:
        f.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "library", "kernel"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rows", type=int, choices=(1, 4), default=4)
    p.add_argument("--urma-device", default="udmac0d1e2")
    p.add_argument("--aivs", type=int, default=2)
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iterations", type=int, default=20)
    main(p.parse_args())
