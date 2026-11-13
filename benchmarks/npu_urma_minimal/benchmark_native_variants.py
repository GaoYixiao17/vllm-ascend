#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare native kernels using the same Host MR, library and descriptors."""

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
    variants = [item.split("=", 1) for item in args.variant]
    records = []
    original_emit = validation.emit
    peer = validation.Peer(args)
    try:
        for repetition in range(args.rounds):
            ordered = variants if repetition % 2 == 0 else list(reversed(variants))
            for name, kernel in ordered:
                args.kernel = kernel
                args.historical = args.memory_only = args.graph = False
                args.device_events = repetition == 0
                args.seed = 7 + repetition * 11

                def emit(name=name, repetition=repetition, **record):
                    record.update(variant=name, round=repetition)
                    records.append(record)
                    print(json.dumps(record), flush=True)

                validation.emit = emit
                validation.benchmark(args, peer)
                (args.output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
        (args.output / "manifest.json").write_text(
            json.dumps(
                dict(
                    status="PASS",
                    variants=variants,
                    aivs=args.aivs,
                    window=args.window,
                    rounds=args.rounds,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    io_count=validation.IO_COUNT,
                    io_bytes=validation.IO_BYTES,
                    planning=False,
                    model=False,
                ),
                indent=2,
            )
            + "\n"
        )
    finally:
        validation.emit = original_emit
        peer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", action="append", required=True, metavar="NAME=KERNEL")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--urma-device", default="udmac0d1e2")
    parser.add_argument("--server", default="192.168.0.214")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--aivs", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=64)
    parser.add_argument("--window", type=int, choices=(1, 2, 4, 8, 16), default=16)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    if min(args.rounds, args.warmup, args.iterations) < 1:
        parser.error("rounds, warmup and iterations must be positive")
    if any("=" not in item or not all(item.split("=", 1)) for item in args.variant):
        parser.error("variants must be NAME=KERNEL pairs")
    if len({item.split("=", 1)[0] for item in args.variant}) != len(args.variant):
        parser.error("variant names must be unique")
    main(args)
