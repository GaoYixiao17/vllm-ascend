#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare native URMA AIV counts/windows for guarded 4096 x 576B READ/WRITE.

All variants share the same ABI4 binary, descriptors and live Host MR.
Two rounds reverse window order; Host timing and batched NPU-event timing are
reported separately. No descriptor planning or model compute is timed here.
"""

import argparse
import json
from pathlib import Path

import native_validation as validation
import torch
import torch_npu  # noqa: F401


def main(args):
    torch.npu.set_device(0)
    torch.npu.set_per_process_memory_fraction(0.005)
    args.output.mkdir(parents=True, exist_ok=False)
    peer = validation.Peer(args)
    results = []
    original_emit = validation.emit
    try:
        configurations = [(aivs, window) for aivs in (args.aiv_counts or [args.aivs]) for window in args.windows]
        for repetition in range(args.rounds):
            ordered = configurations if repetition % 2 == 0 else list(reversed(configurations))
            for aivs, window in ordered:
                args.aivs = aivs
                args.window = window
                args.historical, args.memory_only = False, False
                args.device_events = repetition == 0
                args.seed = 7 + repetition * 11

                def emit(window=window, repetition=repetition, **record):
                    record.update(window=window, round=repetition)
                    results.append(record)
                    print(json.dumps(record), flush=True)

                validation.emit = emit
                validation.benchmark(args, peer)
                (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        (args.output / "manifest.json").write_text(
            json.dumps(
                dict(
                    status="PASS",
                    native_abi=4,
                    configurations=[dict(aivs=aivs, window=window) for aivs, window in configurations],
                    io_count=4096,
                    io_bytes=576,
                    rounds=args.rounds,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    scope="native_submit_transfer_finish_completion_only",
                    planning=False,
                    model=False,
                    graph=args.graph,
                    peak_allocated_bytes=torch.npu.max_memory_allocated(),
                    peak_reserved_bytes=torch.npu.max_memory_reserved(),
                ),
                indent=2,
            )
            + "\n"
        )
    finally:
        validation.emit = original_emit
        peer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "library", "kernel"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--server", default="192.168.0.214")
    p.add_argument("--port", type=int, default=29883)
    p.add_argument("--urma-device", default="udmac0d1e2")
    p.add_argument("--aivs", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=2)
    p.add_argument("--aiv-counts", type=int, nargs="+", choices=(1, 2, 4, 8, 16, 32, 64))
    p.add_argument("--windows", type=int, nargs="+", choices=(1, 2, 4, 8, 16, 32, 64), default=[1, 4, 8, 16])
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iterations", type=int, default=20)
    args = p.parse_args()
    if args.rounds < 1 or args.warmup < 1 or args.iterations < 1:
        p.error("rounds, warmup and iterations must be positive")
    main(args)
