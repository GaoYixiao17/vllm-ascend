#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real dedicated-pool URMA fused Gather validation; no model weights."""

import argparse
import importlib.util
import json
import socket
import sys
import zlib
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401


def run(args):
    source = Path(__file__).resolve().parents[2] / "vllm_ascend/ops/urma_gather.py"
    spec = importlib.util.spec_from_file_location("tested_urma_gather", source)
    api = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = api
    spec.loader.exec_module(api)
    torch.npu.set_device(0)
    records = []
    connection = socket.create_connection((args.server, args.port), timeout=60)
    control = connection.makefile("rwb", buffering=0)

    def command(value):
        control.write((value + "\n").encode())
        return control.readline().decode().strip()

    def exercise(kb, vb, rows, control=2080):
        width, tokens, hot = control + 16, 2048, 4096 * rows
        route = control - tokens
        keys = torch.full((hot * kb,), 0xA5, dtype=torch.uint8, device="npu")
        values = torch.full((hot * max(vb, 1),), 0xA5, dtype=torch.uint8, device="npu")
        cpu_k = (torch.arange(tokens * kb, dtype=torch.int64) * 17 + 31).remainder(251).byte()
        cpu_v = (torch.arange(tokens * vb, dtype=torch.int64) * 23 + 91).remainder(251).byte()
        src_k, src_v = cpu_k.npu(), (cpu_v if vb else torch.zeros(1, dtype=torch.uint8)).npu()
        regions = [keys, values, src_k, src_v]
        pool = api.UrmaGatherPool(
            regions,
            library=args.library,
            kernel=args.kernel,
            endpoint=args.endpoint,
            device_name=args.urma_device,
            remote_bytes=32 << 20,
            aivs=args.aivs,
            window=args.window,
            completion_interval=args.completion_interval,
            max_inflight=args.max_inflight,
        )
        ws, context = pool.workspace, pool.context
        assert command("CLEAR 1 0") == "OK"
        ws[0][0] = 2 if vb else 1
        ws[1][:] = torch.tensor([2, 3], dtype=torch.int64, device="npu")
        ws[2].zero_()
        ws[3][:] = torch.tensor([tokens * kb, tokens * vb], dtype=torch.int64, device="npu")
        ws[4][:] = torch.tensor([0, tokens * kb], dtype=torch.int64, device="npu")
        torch.ops.kvio_ubc.npu_get_put_batch(context, regions, ws, 0x45)
        torch.npu.synchronize()
        assert int(ws[5].cpu()[0]) == 0, ("PUT", [t.cpu().tolist() for t in ws])
        image = bytearray([0xA5]) * (32 << 20)
        image[: tokens * kb] = bytes(cpu_k.tolist())
        if vb:
            image[tokens * kb : tokens * (kb + vb)] = bytes(cpu_v.tolist())
        crc = f"CRC {zlib.crc32(image):08x}"
        assert command("CRC") == crc
        query_cpu = (
            torch.randperm(tokens, generator=torch.Generator().manual_seed(20261118)).to(torch.int32)
            if args.shuffle_query
            else torch.arange(tokens, dtype=torch.int32)
        )
        query = query_cpu.npu().reshape(1, -1).repeat(rows, 1)
        prefix = torch.full((rows,), tokens, dtype=torch.int32, device="npu")
        table_cpu = torch.arange(tokens // 4 - 1, -1, -1, dtype=torch.int32)
        table = table_cpu.npu().reshape(1, -1).repeat(rows, 1)
        member = torch.zeros((rows, 1, width), dtype=torch.int16, device="npu")
        ready = torch.empty_like(member)
        plan_prefix = torch.arange(rows * route, dtype=torch.int32, device="npu").reshape(rows, route).to(torch.int16)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())

        def publish(n):
            member.zero_()
            member[:, 0, :route] = plan_prefix + n
            member[:, 0, control + 4] = torch.arange(rows, dtype=torch.int32, device="npu").to(torch.int16)
            member[:, 0, control + 6] = 4096
            if n:
                member[:, 0, route : route + n] = (-torch.arange(33, 33 + n, dtype=torch.int32, device="npu")).to(
                    torch.int16
                )
            keys.fill_(0xA5)
            values.fill_(0xA5)

        def launch(temporary=False):
            pool(
                query.clone() if temporary else query,
                member.clone() if temporary else member,
                prefix.clone() if temporary else prefix,
                table.clone() if temporary else table,
                keys.reshape(hot, kb),
                values.reshape(hot, vb) if vb else values[:0].reshape(0, 1),
                api.RemotePlane(0, tokens // 4),
                api.RemotePlane(tokens * kb, tokens // 4) if vb else None,
                ready,
                4,
                control,
                8,
            )

        def verify(n, mode):
            torch.npu.synchronize()
            assert int(ws[5].cpu()[0]) == int(ws[7].cpu()[0]) == 0
            expected_k = torch.full((hot, kb), 0xA5, dtype=torch.uint8)
            expected_v = torch.full((hot, max(vb, 1)), 0xA5, dtype=torch.uint8)
            selected = query_cpu[:n].long()
            indices = table_cpu[selected // 4].long() * 4 + selected % 4
            for row in range(rows):
                expected_k[row * 4096 + 32 : row * 4096 + 32 + n] = cpu_k.reshape(tokens, kb)[indices]
                if vb:
                    expected_v[row * 4096 + 32 : row * 4096 + 32 + n] = cpu_v.reshape(tokens, vb)[indices]
            observed_k = snapshot_k if mode.startswith("graph") else keys
            observed_v = snapshot_v if mode.startswith("graph") else values
            observed_ready = snapshot_ready if mode.startswith("graph") else ready
            assert torch.equal(observed_k.cpu().reshape(hot, kb), expected_k), (kb, vb, mode, n, "key")
            assert torch.equal(observed_v.cpu().reshape(hot, max(vb, 1)), expected_v), (kb, vb, mode, n, "value")
            expected_ready = member.cpu()
            expected_ready[..., route : route + n].neg_()
            expected_ready[..., control + 7] = 0x5A52
            assert torch.equal(observed_ready.cpu(), expected_ready), (kb, vb, mode, n, "routes")
            assert command("CRC") == crc
            records.append(dict(kb=kb, vb=vb, rows=rows, control=control, mode=mode, misses=n, status="PASS"))
            print(records[-1], flush=True)

        for n in (0, 1, 17, 255, 2048):
            with torch.npu.stream(stream):
                publish(n)
                launch()
            verify(n, "eager")
        if rows > 1 and args.completion_interval:
            # The first 16 ranks belong to logical lane zero in every row.
            # A partial staging window spans rows until the launch tail.
            before = context.queue_stats()
            with torch.npu.stream(stream):
                publish(1)
                launch()
            verify(1, "cross_row_tail")
            after = context.queue_stats()
            interval = args.completion_interval
            for queue in range(args.aivs):
                requests = sum((row * 8) % args.aivs == queue for row in range(rows)) * (2 if vb else 1)
                i = queue * 8
                assert after[i] - before[i] == requests
                full, tail = divmod(requests, args.window)
                signals = full * ((args.window + interval - 1) // interval) + (tail + interval - 1) // interval
                assert after[i + 2] - before[i + 2] == signals
                assert after[i] == after[i + 3] and after[i + 4] == 0
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            launch()
            # Immediate same-stream consumer must observe completed payload.
            snapshot_k, snapshot_v, snapshot_ready = keys.clone(), values.clone(), ready.clone()
        for n in (2048, 17, 0, 255, 1, 2048):
            with torch.npu.stream(stream):
                publish(n)
                pool.replay(graph)
            verify(n, "graph")
        # Persistent SQ/CQ rings must retain their generation across replays.
        with torch.npu.stream(stream):
            publish(2048)
            for _ in range(args.ring_replays):
                pool.replay(graph)
        verify(2048, f"graph_ring_wrap_{args.ring_replays}")
        # Reuse the captured graph with changing remote data and miss counts.
        for seed, n in ((7, 17), (19, 255), (43, 2048)):
            cpu_k = (torch.arange(tokens * kb, dtype=torch.int64) * 17 + seed).remainder(251).byte()
            cpu_v = (torch.arange(tokens * vb, dtype=torch.int64) * 23 + seed).remainder(251).byte()
            with torch.npu.stream(stream):
                src_k.copy_(cpu_k)
                if vb:
                    src_v.copy_(cpu_v)
                ws[1][:] = torch.tensor([2, 3], dtype=torch.int64, device="npu")
                pool.transfer(0x45)
                publish(n)
                pool.replay(graph)
            image[: tokens * kb] = bytes(cpu_k.tolist())
            if vb:
                image[tokens * kb : tokens * (kb + vb)] = bytes(cpu_v.tolist())
            crc = f"CRC {zlib.crc32(image):08x}"
            verify(n, f"graph_dynamic_payload_{seed}")
        # Ordinary all-signaled GET must share the decoupled SQ/CQ state.
        with torch.npu.stream(stream):
            ws[1][:] = torch.tensor([0, 1], dtype=torch.int64, device="npu")
            pool.transfer(0x46)
        stream.synchronize()
        assert torch.equal(keys.cpu()[: tokens * kb], cpu_k), "ordinary GET after sparse Gather"
        if vb:
            assert torch.equal(values.cpu()[: tokens * vb], cpu_v), "ordinary V GET after sparse Gather"
        with torch.npu.stream(stream):
            ws[1][:] = torch.tensor([2, 3], dtype=torch.int64, device="npu")
            publish(2048)
            pool.replay(graph)
        verify(2048, "graph_after_ordinary_get")
        graph.reset()
        # Drop temporary input references while subsequent allocations drain the
        # host task queue. Tensor destruction in a custom handler can deadlock
        # against the caching allocator; run this regression with task queue on.
        with torch.npu.stream(stream):
            publish(17)
            for i in range(64):
                launch(temporary=True)
                torch.empty((1 << 20) + i * 512, dtype=torch.uint8, device="npu").zero_()
        verify(17, "temporary_inputs_allocator_64")
        # Inject a pre-existing device failure, without leaving DMA outstanding.
        for _ in range(2):
            with torch.npu.stream(stream):
                publish(17)
                if _ == 0:
                    ws[7].fill_(-99)
                ws[5].zero_()
                launch()
            stream.synchronize()
            assert int(ws[5].cpu()[0]) == int(ws[7].cpu()[0]) == -99
            assert bool((keys.cpu() == 0xA5).all())
            assert bool((values.cpu() == 0xA5).all())
            assert bool((ready.cpu()[:, 0, control + 4] == -1).all())
            assert bool((ready.cpu()[..., route:control] == 0).all())
            assert command("CRC") == crc
        records.append(dict(kb=kb, vb=vb, rows=rows, control=control, mode="sticky_failure_no_dma", status="PASS"))
        torch.npu.synchronize()
        context.close()

    for kb, vb, rows in ((655, 0, 1), (656, 0, 1), (576, 64, 1), (1024, 128, 1), (656, 0, 3), (576, 64, 3)):
        exercise(kb, vb, rows)
    exercise(576, 64, 3, control=16384)
    assert command("QUIT") == "OK"
    control.close()
    connection.close()
    Path(args.output).write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "kernel", "endpoint", "server", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--urma-device", default="udmac0d1e2")
    parser.add_argument("--aivs", type=int, default=8)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--completion-interval", type=int)
    parser.add_argument("--max-inflight", type=int)
    parser.add_argument("--ring-replays", type=int, default=40)
    parser.add_argument("--shuffle-query", action="store_true")
    run(parser.parse_args())
