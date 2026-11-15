#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Small-HBM, two-plane scattered PUT/GET with explicit completion boundaries.

Requires the dedicated native_validation Host exporter. Never inject a live
network disconnect: an unproved stop must quarantine its registered buffers.
CPU imports exercise the plan/oracle only, not URMA or NPU compatibility.
"""

import argparse
import hashlib
import json
import random
import zlib
from pathlib import Path

WIDTHS = (576, 64)
GUARD = 64
SLOTS = 128
TOKENS = 64
REMOTE_BYTES = 32 << 20


def routes(seed):
    """Distinct, nonmonotonic token and slot permutations, for both planes."""
    rng = random.Random(seed)
    tokens = rng.sample(range(TOKENS), TOKENS)
    slots = rng.sample(range(SLOTS), TOKENS)
    return [
        (
            plane,
            token,
            slot,
            slot * (width + 2 * GUARD) + GUARD,
            4096 + plane * (1 << 20) + token * (width + 2 * GUARD) + GUARD,
            width,
        )
        for plane, width in enumerate(WIDTHS)
        for token, slot in zip(tokens, slots)
    ]


def payload(plane, token, width, seed):
    return bytes((i * 17 + token * 23 + plane * 71 + seed * 31) % 251 for i in range(width))


def oracle(seed):
    local = [bytearray([0xA5]) * (SLOTS * (width + 2 * GUARD)) for width in WIDTHS]
    remote = bytearray([0xA5]) * REMOTE_BYTES
    for plane, token, _, offset, remote_offset, width in routes(seed):
        value = payload(plane, token, width, seed)
        local[plane][offset : offset + width] = value
        remote[remote_offset : remote_offset + width] = value
    return local, zlib.crc32(remote)


def verify_local(actual, expected):
    """Compare payload and every untouched byte, including sparse-slot guards."""
    if len(actual) != len(expected) or any(bytes(a) != bytes(e) for a, e in zip(actual, expected)):
        raise AssertionError("Scattered payload or guard mismatch")


def run(args):
    # Lazy imports keep the data-layout oracle runnable without the NPU SDK.
    import torch
    import torch_npu  # noqa: F401
    from native_validation import Peer, check_completion, config

    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_descriptors import GET_OPCODE, PUT_OPCODE
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_urma import KVIOPrimitiveURMA

    torch.npu.set_device(args.device)
    peer = Peer(args)
    buffers = [torch.empty(SLOTS * (width + 2 * GUARD), dtype=torch.uint8, device="npu") for width in WIDTHS]
    records = []
    primitive, graph = None, None

    def publish(seed, invalid=False):
        ws = primitive.workspace
        plan = routes(seed)
        count = len(plan)
        ws.io_nums.copy_(torch.tensor([count, 0], device="npu", dtype=torch.int64))
        for target, column in ((ws.mr_ids, 0), (ws.mr_offsets, 3), (ws.remote_offsets, 4), (ws.block_lengths, 5)):
            target[:count].copy_(torch.tensor([row[column] for row in plan], device="npu", dtype=torch.int64))
        if invalid:
            # A middle descriptor is invalid while the others are valid. Some
            # earlier WRs may already have completed; there is no rollback.
            ws.mr_offsets[count // 2] = buffers[1].numel() - GUARD // 2
        ws.error_code.zero_()

    def load(seed):
        expected, crc = oracle(seed)
        for target, value in zip(buffers, expected):
            target.copy_(torch.tensor(list(value), dtype=torch.uint8, device="npu"))
        return expected, crc

    def round_trip():
        primitive.transfer(PUT_OPCODE)
        for target in buffers:
            target.fill_(0xA5)
        primitive.transfer(GET_OPCODE)

    try:
        primitive = KVIOPrimitiveURMA(tuple(buffers), REMOTE_BYTES, config(args), max_io=2 * TOKENS)
        stream = torch.npu.Stream()
        for seed in (3, 19):
            peer.command("CLEAR 1 0")
            expected, crc = load(seed)
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream), primitive.transaction():
                publish(seed)
                round_trip()
            stream.synchronize()
            check_completion(primitive, 2 * TOKENS)
            verify_local([target.cpu().tolist() for target in buffers], expected)
            assert peer.command("CRC") == f"CRC {crc:08x}"
            records.append(dict(mode="eager_scattered_two_plane_reused_slots", seed=seed, status="PASS"))
        # Capture stable buffers and descriptors; alter both payload and routes
        # between replays to catch stale bindings and slot reuse.
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream), primitive.transaction():
            round_trip()
        for seed in (41, 83):
            peer.command("CLEAR 1 0")
            expected, crc = load(seed)
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream), primitive.transaction():
                publish(seed)
                primitive.replay(graph)
            stream.synchronize()
            check_completion(primitive, 2 * TOKENS)
            verify_local([target.cpu().tolist() for target in buffers], expected)
            assert peer.command("CRC") == f"CRC {crc:08x}"
            records.append(dict(mode="graph_scattered_two_plane_reused_slots", seed=seed, status="PASS"))
        graph.reset()
        graph = None
        with primitive.transaction():
            publish(101, invalid=True)
            primitive.transfer(GET_OPCODE)
        torch.npu.synchronize()
        assert int(primitive.workspace.error_code.cpu()[0]) != 0
        assert int(primitive.workspace.wait_out.cpu()[0]) == -1
        failed_bytes = [target.cpu().tolist() for target in buffers]
        # Clearing per-batch status cannot clear the native sticky failure.
        # No slot is published/reused until QP stop + deregistration succeed.
        with primitive.transaction():
            publish(103)
            primitive.transfer(GET_OPCODE)
        torch.npu.synchronize()
        assert int(primitive.workspace.error_code.cpu()[0]) != 0
        assert int(primitive.workspace.wait_out.cpu()[0]) == -1
        verify_local([target.cpu().tolist() for target in buffers], failed_bytes)
        primitive.close()
        primitive = None
        records.append(dict(mode="partial_invalid_sticky_error_and_close_drain", status="PASS"))
        # Re-register the same allocations only after successful context close.
        primitive = KVIOPrimitiveURMA(tuple(buffers), REMOTE_BYTES, config(args), max_io=2 * TOKENS)
        peer.command("CLEAR 1 0")
        expected, crc = load(127)
        with primitive.transaction():
            publish(127)
            round_trip()
        torch.npu.synchronize()
        check_completion(primitive, 2 * TOKENS)
        verify_local([target.cpu().tolist() for target in buffers], expected)
        assert peer.command("CRC") == f"CRC {crc:08x}"
        records.append(dict(mode="reuse_after_successful_close", status="PASS"))
    finally:
        if graph is not None:
            graph.reset()
        if primitive is not None:
            primitive.close()
        peer.close()
    result = dict(
        status="PASS",
        records=records,
        transport="native_URMA",
        hardware="operator_supplied",
        device=args.device,
        aivs=args.aivs,
        window=args.window,
        explicit_payload_bytes=sum(target.numel() for target in buffers),
        artifact_sha256={
            name: hashlib.sha256(Path(getattr(args, name)).read_bytes()).hexdigest() for name in ("library", "kernel")
        },
        pending=["network_disconnect", "late_DMA_stop_failure", "UBG_hardware"],
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "library", "kernel", "server"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--urma-device", default="udmac0d1e2")
    parser.add_argument("--aivs", type=int, default=2)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
