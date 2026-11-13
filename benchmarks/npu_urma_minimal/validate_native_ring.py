#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Guarded real URMA partial windows and unaligned SQ/CQ owner wraparound."""

import argparse
import zlib

import numpy as np
import torch
import torch_npu  # noqa: F401
from native_validation import (
    CAPACITY,
    GUARD_BYTES,
    IO_BYTES,
    IO_COUNT,
    PAGE_BYTES,
    REMOTE_BYTES,
    Peer,
    call,
    check_completion,
    config,
    descriptors,
    emit,
    pattern,
)

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_urma import KVIOPrimitiveURMA


def main(args):
    torch.npu.set_device(0)
    torch.npu.set_per_process_memory_fraction(0.005)
    local = torch.full((IO_COUNT, PAGE_BYTES), 0xA5, dtype=torch.uint8, device="npu")
    peer = Peer(args)
    primitive = None
    try:
        primitive = KVIOPrimitiveURMA((local,), REMOTE_BYTES, config(args), max_io=CAPACITY)
        stream = torch.npu.current_stream()
        counts = (0, 1, 7, 65, 2047, 4095, 4096)
        payload = pattern(IO_COUNT, 91)
        remote_expected = bytearray([0xA5]) * REMOTE_BYTES
        for read in (False, True):
            direction = "READ" if read else "WRITE"
            for count in counts:
                peer.command(f"{'FILL' if read else 'CLEAR'} {IO_COUNT} 91")
                local.fill_(0xA5)
                if not read:
                    local[:, GUARD_BYTES : GUARD_BYTES + IO_BYTES].copy_(torch.from_numpy(payload))
                descriptors(primitive, count)
                stream.synchronize()
                call(primitive._library.kvio_urma_submit, primitive._handle, stream.npu_stream, int(read))
                stream.synchronize()
                check_completion(primitive, count)
                expected = np.full((IO_COUNT, PAGE_BYTES), 0xA5, dtype=np.uint8)
                expected[: count if read else IO_COUNT, GUARD_BYTES : GUARD_BYTES + IO_BYTES] = (
                    payload[:count] if read else payload
                )
                assert np.array_equal(local.cpu().numpy(), expected), (direction, count)
                if read:
                    peer.command(f"VERIFY {IO_COUNT} 91")
                else:
                    remote_expected[:] = bytes([0xA5]) * REMOTE_BYTES
                    for index in range(count):
                        start = (index + 1) * PAGE_BYTES
                        remote_expected[start : start + IO_BYTES] = payload[index].tobytes()
                    assert peer.command("CRC") == f"CRC {zlib.crc32(remote_expected):08x}"
                emit(event="partial_window", direction=direction, count=count, status="PASS")
            # Existing irregular counts skew each queue's sequence. More than
            # one ring of full batches then exercises split SQ/CQ copies and
            # owner toggles at non-window-aligned producer/consumer indices.
            peer.command(f"FILL {IO_COUNT} 91")
            local[:, GUARD_BYTES : GUARD_BYTES + IO_BYTES].copy_(torch.from_numpy(payload))
            descriptors(primitive, IO_COUNT)
            stream.synchronize()
            batches = (16384 * args.aivs + IO_COUNT - 1) // IO_COUNT + 3
            for _ in range(batches):
                call(primitive._library.kvio_urma_submit, primitive._handle, stream.npu_stream, int(read))
            stream.synchronize()
            check_completion(primitive, IO_COUNT)
            expected[:, GUARD_BYTES : GUARD_BYTES + IO_BYTES] = payload
            assert np.array_equal(local.cpu().numpy(), expected)
            peer.command(f"VERIFY {IO_COUNT} 91")
            emit(
                event="unaligned_ring_wrap",
                direction=direction,
                batches=batches,
                aivs=args.aivs,
                window=args.window,
                status="PASS",
            )
    finally:
        if primitive is not None:
            primitive.close()
        peer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "library", "kernel"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--server", default="192.168.0.214")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--urma-device", default="udmac0d1e2")
    parser.add_argument("--aivs", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=64)
    parser.add_argument("--window", type=int, choices=(1, 2, 4, 8, 16), default=16)
    main(parser.parse_args())
