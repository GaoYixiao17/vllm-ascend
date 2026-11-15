#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired legacy-manager/direct-backend Lookup + two-layer URMA Gather timing.

Reset and byte verification are outside timing. The supplied baseline source
must be the original manager; both variants use identical transport artifacts.
This is an operator-chain result, not model Decode TPOT.
"""

import argparse
import ast
import hashlib
import json
import statistics
import time
from pathlib import Path
from types import MethodType

import torch
import torch_npu
from validate_native_optimizations import PAGE, Fixture

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager


def main(a):
    torch.npu.set_device(0)
    torch.npu.set_per_process_memory_fraction(0.01)
    a.output.mkdir(parents=True, exist_ok=False)
    source = a.baseline.read_text()
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SparseKVOffloadManager")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("gather_kv", "_submit_kvio_gather")]
    # Adapt the historical field name without altering baseline submission logic.
    for method in methods:
        for node in ast.walk(method):
            if isinstance(node, ast.Attribute) and node.attr == "kvio_backend":
                node.attr = "native_storage"
    namespace = dict(torch=torch, torch_npu=torch_npu)
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *methods],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(a.baseline), "exec"), namespace)
    f = Fixture(a)
    managers = {}
    for variant in ("legacy", "storage_backend"):
        m = object.__new__(SparseKVOffloadManager)
        m.native_storage, m.storage_backend, m.kvio_stream = f.backend, None, torch.npu.Stream()
        m.topk_buffers_k, m.topk_buffers_v = f.keys, f.values
        m.max_num_topk_rows, m.lookup_backend, m.block_size = f.rows, "turbo_lookup", PAGE
        m._get_offload_layer_id = f.names.index
        if variant == "legacy":
            for name in ("gather_kv", "_submit_kvio_gather"):
                setattr(m, name, MethodType(namespace[name], m))
        else:
            m._get_storage_backend()
        managers[variant] = m
    records = []
    try:
        for rate in (0.0, 0.9, 1.0):
            for repeat in range(2):
                order = ("legacy", "storage_backend") if repeat == 0 else ("storage_backend", "legacy")
                for variant in order:
                    m = managers[variant]
                    samples, host_samples = [], []
                    for sample in range(a.warmup + a.samples):
                        f.reset(rate)
                        torch.npu.synchronize()
                        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                        wall = time.perf_counter()
                        start.record()
                        plan = f.lookup()
                        for layer, name in enumerate(f.names):
                            m.gather_kv(name, plan, plan.membership, consumer_plan=f.ready[layer])
                        end.record()
                        end.synchronize()
                        host = (time.perf_counter() - wall) * 1000
                        device = start.elapsed_time(end)
                        if sample == 0 or sample == a.warmup + a.samples - 1:
                            f.check(plan)
                        if sample >= a.warmup:
                            samples.append(device)
                            host_samples.append(host)
                    sorted_samples = sorted(samples)
                    record = dict(
                        variant=variant,
                        repeat=repeat,
                        rows=f.rows,
                        layers=2,
                        topk=2048,
                        hit_rate=rate,
                        samples=a.samples,
                        device_ms=samples,
                        host_ms=host_samples,
                        p50_ms=statistics.median(samples),
                        p95_ms=sorted_samples[int(0.95 * (len(samples) - 1))],
                        host_p50_ms=statistics.median(host_samples),
                    )
                    records.append(record)
                    print(json.dumps({k: v for k, v in record.items() if not isinstance(v, list)}), flush=True)
        result = dict(
            scope="Lookup_plus_two_layer_Gather",
            baseline_sha256=hashlib.sha256(source.encode()).hexdigest(),
            aivs=a.aivs,
            window=a.window,
            fused_gather=a.fused_gather,
            warmup=a.warmup,
            records=records,
            status="PASS",
        )
        (a.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        f.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "library", "kernel"):
        p.add_argument("--" + name, required=True)
    for name in ("output", "baseline"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--aivs", type=int, default=64)
    p.add_argument("--fused-gather", action="store_true", help="Use experimental two-launch logical URMA Gather")
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--samples", type=int, default=20)
    main(p.parse_args())
