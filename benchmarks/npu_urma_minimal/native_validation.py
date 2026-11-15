#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real A5 -> Host DRAM transport tests. TCP is setup/verification only.

Performance scope is host submit + provider kernels/checks + stream completion;
descriptor construction, payload reset and verification are outside timing.
The historical adapter is confined to this benchmark and is never a backend mode.
"""

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import socket
import subprocess
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_descriptors import (
    GET_OPCODE,
    PUT_OPCODE,
    create_workspace,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_urma import KVIOPrimitiveURMA

IO_COUNT = 4096
IO_BYTES = 576
PAGE_BYTES = 4096
GUARD_BYTES = 64
REMOTE_BYTES = 32 << 20
CAPACITY = 8192


def emit(**record):
    print(json.dumps(record), flush=True)


class _Region(ctypes.Structure):
    """Raw ABI record only for historical artifacts and registration fault probes."""

    _fields_ = [("address", ctypes.c_uint64), ("bytes", ctypes.c_uint64)]


class Peer:
    def __init__(self, args):
        self.connection = socket.create_connection((args.server, args.port), timeout=120)
        self.control = self.connection.makefile("rwb", buffering=0)

    def command(self, text):
        self.control.write((text + "\n").encode())
        reply = self.control.readline().decode().strip()
        if reply != "OK" and not reply.startswith("CRC "):
            raise RuntimeError((text, reply))
        return reply

    def close(self):
        try:
            self.command("QUIT")
        finally:
            self.control.close()
            self.connection.close()


def config(args, aivs=None):
    return SimpleNamespace(
        kvio_urma_endpoint=args.endpoint,
        kvio_urma_library=args.library,
        kvio_urma_kernel=args.kernel,
        kvio_urma_device=getattr(args, "urma_device", "udmac0d1e2"),
        kvio_urma_aivs=aivs or args.aivs,
        kvio_urma_window=getattr(args, "window", 16),
    )


def pattern(count, seed):
    indices = np.arange(count * IO_BYTES, dtype=np.uint32)
    return (
        (((indices * 73 + (indices >> 8) * 19 + seed * 31) ^ ((indices >> 3) + seed)) & 255)
        .astype(np.uint8)
        .reshape(count, IO_BYTES)
    )


def descriptors(primitive, count, *, regions=None, offsets=None):
    """Populate exactly the same planner ABI for current and historical artifacts."""
    ws = primitive.workspace
    device = ws.io_nums.device
    indices = torch.arange(count, dtype=torch.int64, device=device)
    blocks = 2 * (indices + 1)
    ws.io_nums.copy_(torch.tensor([count, 0], dtype=torch.int64, device=device))
    ws.mr_ids[:count].copy_(torch.zeros_like(indices) if regions is None else regions)
    ws.mr_offsets[:count].copy_(indices * PAGE_BYTES + GUARD_BYTES if offsets is None else offsets)
    if ws.remote_offsets is None:
        ws.block_ids[:count].copy_(blocks)
    ws.block_lengths[:count].fill_(IO_BYTES)
    if ws.remote_offsets is not None:
        ws.remote_offsets[:count].copy_((indices + 1) * PAGE_BYTES)
    else:
        ws.hash_table.zero_()
        ws.hash_table[blocks, 0] = blocks
        ws.hash_table[blocks, 1] = (indices + 1) * PAGE_BYTES
    ws.error_code.zero_()


def check_completion(primitive, count):
    ws = primitive.workspace
    assert int(ws.error_code.cpu()[0]) == 0
    assert int(ws.wait_out.cpu()[0]) == count


def call(function, *args):
    error = ctypes.create_string_buffer(2048)
    rc = function(*args, error, len(error))
    if rc:
        raise RuntimeError(error.value.decode(errors="replace"))


class HistoricalArtifact:
    """Load an immutable ABI-v1 artifact for comparison, without source fallback."""

    def __init__(self, local, args):
        self.local = local
        self.workspace = create_workspace(local.device, CAPACITY)
        lib = self.library = ctypes.CDLL(args.library)
        if hasattr(lib, "kvio_urma_abi_version"):
            raise RuntimeError("Historical comparison expects the separately built ABI-v1 artifact")
        P, U, S = ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t
        E = ctypes.POINTER(ctypes.c_char)
        lib.kvio_urma_create.argtypes = [
            U,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            U,
            ctypes.POINTER(_Region),
            U,
            ctypes.POINTER(P),
            E,
            S,
        ]
        lib.kvio_urma_bind.argtypes = [P, ctypes.POINTER(ctypes.c_uint64), U, E, S]
        lib.kvio_urma_submit.argtypes = [P, P, U, E, S]
        lib.kvio_urma_close.argtypes = [P, E, S]
        for name in ("create", "bind", "submit", "close"):
            getattr(lib, "kvio_urma_" + name).restype = ctypes.c_int
        self.handle = P()
        regions = (_Region * 1)(_Region(local.data_ptr(), local.numel()))
        try:
            call(
                lib.kvio_urma_create,
                0,
                b"udmac0d1e2",
                args.endpoint.encode(),
                args.kernel.encode(),
                args.aivs,
                regions,
                1,
                ctypes.byref(self.handle),
            )
            ws = self.workspace
            tensors = (
                ws.io_nums,
                ws.mr_ids,
                ws.block_ids,
                ws.mr_offsets,
                ws.block_lengths,
                ws.hash_table,
                ws.error_code,
                ws.wait_out,
            )
            pointers = (ctypes.c_uint64 * 8)(*(t.data_ptr() for t in tensors))
            call(lib.kvio_urma_bind, self.handle, pointers, CAPACITY)
        except Exception:
            self.close()
            raise

    def transfer(self, opcode):
        call(
            self.library.kvio_urma_submit, self.handle, torch.npu.current_stream().npu_stream, int(opcode == GET_OPCODE)
        )

    def close(self):
        if self.handle.value:
            torch.npu.synchronize()
            call(self.library.kvio_urma_close, self.handle)
            self.handle = ctypes.c_void_p()


def benchmark(args, peer):
    local = torch.full((IO_COUNT, PAGE_BYTES), 0xA5, dtype=torch.uint8, device="npu")
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    free_before, total_bytes = torch.npu.mem_get_info()
    begin = time.perf_counter()
    primitive = (
        HistoricalArtifact(local, args)
        if args.historical
        else KVIOPrimitiveURMA((local,), REMOTE_BYTES, config(args), max_io=CAPACITY)
    )
    torch.npu.synchronize()
    initialization_ms = (time.perf_counter() - begin) * 1e3
    stats = None if args.historical else primitive.registration_stats
    emit(
        event="initialization",
        historical=args.historical,
        aivs=args.aivs,
        initialization_ms=initialization_ms,
        registration=stats,
        torch_allocated=torch.npu.memory_allocated(),
        torch_reserved=torch.npu.memory_reserved(),
        torch_peak_allocated=torch.npu.max_memory_allocated(),
        pid=os.getpid(),
        library_sha256=hashlib.sha256(Path(args.library).read_bytes()).hexdigest(),
        kernel_sha256=hashlib.sha256(Path(args.kernel).read_bytes()).hexdigest(),
    )
    try:
        if args.memory_only:
            free_after, _ = torch.npu.mem_get_info()
            process = subprocess.run(
                ["npu-smi", "info", "-t", "proc-mem", "-i", "0"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            emit(
                event="memory",
                historical=args.historical,
                aivs=args.aivs,
                global_free_before=free_before,
                global_free_after=free_after,
                global_used_delta=free_before - free_after,
                total_device_bytes=total_bytes,
                process_snapshot=process.stdout,
                process_snapshot_rc=process.returncode,
                note="Global free delta includes other users and non-PyTorch runtime allocations",
            )
            return
        descriptors(primitive, IO_COUNT)
        stream = torch.npu.current_stream()

        def submit_native(opcode, target_stream=None):
            if args.historical:
                call(
                    primitive.library.kvio_urma_submit,
                    primitive.handle,
                    target_stream or stream.npu_stream,
                    int(opcode == GET_OPCODE),
                )
            else:
                # Current transport includes its torch dispatcher and device
                # completion checks; it is not a raw-C-API-only timing scope.
                primitive.transfer(opcode)

        samples = max(args.iterations, math.ceil(16384 * args.aivs / IO_COUNT) + 8)
        for direction, opcode in (("WRITE", PUT_OPCODE), ("READ", GET_OPCODE)):
            graph = None
            seed = args.seed + int(opcode == GET_OPCODE)
            payload = pattern(IO_COUNT, seed)
            expected = np.full((IO_COUNT, PAGE_BYTES), 0xA5, dtype=np.uint8)
            expected[:, GUARD_BYTES : GUARD_BYTES + IO_BYTES] = payload
            peer.command(f"{'CLEAR' if direction == 'WRITE' else 'FILL'} {IO_COUNT} {seed}")
            local.fill_(0xA5)
            if direction == "WRITE":
                local[:, GUARD_BYTES : GUARD_BYTES + IO_BYTES].copy_(torch.from_numpy(payload))
            stream.synchronize()
            if getattr(args, "graph", False):
                capture_stream = torch.npu.Stream()
                capture_stream.wait_stream(stream)
                with torch.npu.stream(capture_stream):
                    submit_native(opcode, capture_stream.npu_stream)
                capture_stream.synchronize()
                check_completion(primitive, IO_COUNT)
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=capture_stream):
                    submit_native(opcode, capture_stream.npu_stream)
                capture_stream.synchronize()

            def submit(opcode, graph=graph):
                if graph is None:
                    submit_native(opcode)
                else:
                    graph.replay()

            for _ in range(args.warmup):
                submit(opcode)
                stream.synchronize()
                check_completion(primitive, IO_COUNT)
            assert np.array_equal(local.cpu().numpy(), expected), direction
            peer.command(f"VERIFY {IO_COUNT} {seed}")
            timings = []
            for _ in range(samples):
                begin = time.perf_counter_ns()
                submit(opcode)
                stream.synchronize()
                timings.append((time.perf_counter_ns() - begin) / 1000)
                check_completion(primitive, IO_COUNT)
            assert np.array_equal(local.cpu().numpy(), expected), direction
            peer.command(f"VERIFY {IO_COUNT} {seed}")
            p50, p95 = np.percentile(timings, [50, 95])
            emit(
                event="performance",
                scope=(
                    "host_graph_replay_stream_completion"
                    if graph is not None
                    else "host_submit_two_kernels_stream_completion"
                ),
                historical=args.historical,
                aivs=args.aivs,
                window=getattr(args, "window", 16),
                direction=direction,
                io_count=IO_COUNT,
                io_bytes=IO_BYTES,
                samples=samples,
                warmup=args.warmup,
                p50_us=p50,
                p95_us=p95,
                payload_gbs=IO_COUNT * IO_BYTES / p50 / 1000,
                miops=IO_COUNT / p50,
                wqes_per_lane=(samples + args.warmup) * IO_COUNT // args.aivs,
                verified_local_guards=True,
                verified_remote_full_segment=True,
                samples_us=timings,
                graph=graph is not None,
            )
            if args.device_events:
                # Queue many identical transfers; amortize the start-event host drain.
                start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                start.record(stream)
                stream.synchronize()
                for _ in range(100):
                    submit(opcode)
                end.record(stream)
                end.synchronize()
                check_completion(primitive, IO_COUNT)
                peer.command(f"VERIFY {IO_COUNT} {seed}")
                assert np.array_equal(local.cpu().numpy(), expected)
                emit(
                    event="device_events",
                    aivs=args.aivs,
                    historical=args.historical,
                    direction=direction,
                    batch_count=100,
                    average_us=start.elapsed_time(end) * 1000 / 100,
                    scope="NPU_event_span_of_100_queued_transfers_including_start_host_gap",
                    graph=graph is not None,
                )
            graph = None
    finally:
        primitive.close()
        emit(event="benchmark_close", historical=args.historical, aivs=args.aivs, status="PASS")


def reject_cross_allocation(args):
    """Fail before posting any WR; valid start pointer, invalid logical extent."""
    tensor = torch.empty(4096, dtype=torch.uint8, device="npu")
    acl = ctypes.CDLL("libascendcl.so")
    acl.aclrtMemGetAddressRange.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    base, size = ctypes.c_void_p(), ctypes.c_size_t()
    assert acl.aclrtMemGetAddressRange(tensor.data_ptr(), ctypes.byref(base), ctypes.byref(size)) == 0
    # This isolated fault probe intentionally passes an impossible extent to
    # the raw registration API. Production submissions use the companion ops.
    lib = ctypes.CDLL(args.library)
    P, U, S = ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t
    E = ctypes.POINTER(ctypes.c_char)
    lib.kvio_urma_create.argtypes = [
        U,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        U,
        U,
        ctypes.POINTER(_Region),
        U,
        ctypes.POINTER(P),
        E,
        S,
    ]
    lib.kvio_urma_create.restype = ctypes.c_int
    lib.kvio_urma_close.argtypes = [P, E, S]
    lib.kvio_urma_close.restype = ctypes.c_int
    handle = ctypes.c_void_p()
    regions = (_Region * 1)(_Region(base.value + size.value - GUARD_BYTES, 2 * GUARD_BYTES))
    error = ctypes.create_string_buffer(2048)
    rc = lib.kvio_urma_create(
        0,
        b"udmac0d1e2",
        args.endpoint.encode(),
        args.kernel.encode(),
        args.aivs,
        getattr(args, "window", 16),
        regions,
        1,
        ctypes.byref(handle),
        error,
        len(error),
    )
    try:
        assert rc != 0 and b"one allocation" in error.value, error.value
    finally:
        if handle.value:
            call(lib.kvio_urma_close, handle)
    emit(event="cross_allocation_rejected", diagnostic=error.value.decode())


def lifecycle(args, peer):
    reject_cross_allocation(args)
    closed_allocations = []
    free_after_close = []
    stream_a, stream_b = torch.npu.Stream(), torch.npu.Stream()
    for cycle in range(args.cycles):
        parent = torch.full((2 * PAGE_BYTES + 2 * GUARD_BYTES,), 0xA5, dtype=torch.uint8, device="npu")
        regions = tuple(parent[GUARD_BYTES + i * PAGE_BYTES : GUARD_BYTES + (i + 1) * PAGE_BYTES] for i in range(2))
        primitive = KVIOPrimitiveURMA(regions, REMOTE_BYTES, config(args), max_io=CAPACITY)
        original_ops = primitive._ops
        stats = primitive.registration_stats
        assert stats["logical_regions"] == 2 and stats["physical_mrs"] == 1, stats
        del regions, parent
        gc.collect()
        torch.npu.empty_cache()
        try:
            for step in range(8):
                seed = cycle * 8 + step
                payload = pattern(2, seed)
                expected = np.full((2, PAGE_BYTES), 0xA5, dtype=np.uint8)
                expected[:, GUARD_BYTES : GUARD_BYTES + IO_BYTES] = payload
                peer.command(f"CLEAR 2 {seed}")
                with torch.npu.stream(stream_a if step % 2 else stream_b), primitive.transaction():
                    descriptors(
                        primitive,
                        2,
                        regions=torch.arange(2, dtype=torch.int64, device="npu"),
                        offsets=torch.full((2,), GUARD_BYTES, dtype=torch.int64, device="npu"),
                    )
                    for i, local in enumerate(primitive.local_regions):
                        local.fill_(0xA5)
                        local[GUARD_BYTES : GUARD_BYTES + IO_BYTES].copy_(torch.from_numpy(payload[i]))
                    primitive.transfer(PUT_OPCODE)
                # Producer/consumer use different streams without an intervening device sync.
                with torch.npu.stream(stream_b if step % 2 else stream_a), primitive.transaction():
                    for local in primitive.local_regions:
                        local.fill_(0xA5)
                    primitive.transfer(GET_OPCODE)
                torch.npu.synchronize()
                check_completion(primitive, 2)
                for i, local in enumerate(primitive.local_regions):
                    assert np.array_equal(local.cpu().numpy(), expected[i])
                peer.command(f"VERIFY 2 {seed}")
                assert primitive.registration_stats == stats
            # Invalid descriptor is checked against its logical slice, not the owning MR.
            peer.command("CLEAR 2 0")
            with primitive.transaction():
                descriptors(primitive, 1, offsets=torch.tensor([PAGE_BYTES - 16], device="npu"))
                primitive.transfer(PUT_OPCODE)
            torch.npu.synchronize()
            assert int(primitive.workspace.error_code.cpu()[0]) == -53
            assert int(primitive.workspace.wait_out.cpu()[0]) == -1
            assert peer.command("CRC") == f"CRC {zlib.crc32(bytes([0xA5]) * REMOTE_BYTES):08x}"

            # Inject one close-call failure; native resources remain live until the retry.
            def fail_close(*unused):
                raise RuntimeError("injected close-call failure")

            primitive._ops = SimpleNamespace(aiv_destroy=fail_close)
            try:
                primitive.close(synchronize=False)
            except RuntimeError as error:
                assert "injected" in str(error)
            else:
                raise AssertionError("close fault was ignored")
            try:
                primitive.transfer()
            except RuntimeError as error:
                assert "closing" in str(error)
            else:
                raise AssertionError("closing context accepted work")
            primitive._ops = original_ops
        finally:
            primitive._ops = original_ops
            primitive.close()
            primitive.close()
        del primitive
        gc.collect()
        torch.npu.empty_cache()
        closed_allocations.append(torch.npu.memory_allocated())
        free_after_close.append(torch.npu.mem_get_info()[0])
        emit(
            event="lifecycle_cycle",
            cycle=cycle,
            status="PASS",
            registration=stats,
            torch_allocated_after_close=closed_allocations[-1],
            global_free_after_close=free_after_close[-1],
        )
    assert max(closed_allocations[2:], default=0) - min(closed_allocations[2:], default=0) <= 2 << 20
    emit(
        event="lifecycle",
        status="PASS",
        cycles=args.cycles,
        stream_handoffs=args.cycles * 8,
        physical_mrs_per_two_aliases=1,
        gc_and_empty_cache=True,
        logical_bounds=True,
        close_retry_fault_injected=True,
        tracked_memory_range_bytes=max(closed_allocations) - min(closed_allocations),
        global_free_after_close_range_bytes=max(free_after_close) - min(free_after_close),
        global_memory_note="Diagnostic global free memory; other processes can change it",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lifecycle", "benchmark"))
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--urma-device", default="udmac0d1e2", help="Local NPU-side RA endpoint; topology-dependent")
    parser.add_argument("--aivs", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=2)
    parser.add_argument("--window", type=int, choices=(1, 2, 4, 8, 16), default=16)
    parser.add_argument("--server", default="192.168.0.214")
    parser.add_argument("--port", type=int, default=29765)
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--memory-only", action="store_true")
    parser.add_argument("--device-events", action="store_true")
    parser.add_argument("--graph", action="store_true", help="Time captured transfer/finish graph replay")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--cycles", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.historical and args.mode != "benchmark":
        parser.error("historical artifacts are only allowed in performance comparisons")
    torch.npu.set_device(0)
    peer = Peer(args)
    try:
        (lifecycle if args.mode == "lifecycle" else benchmark)(args, peer)
    finally:
        peer.close()


if __name__ == "__main__":
    main()
