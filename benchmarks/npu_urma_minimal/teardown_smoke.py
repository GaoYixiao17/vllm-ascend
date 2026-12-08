#!/usr/bin/env python3
"""Minimal standalone case for the 2026-12-07 cooperative TEARDOWN handshake.

Purpose: verify the teardown-chain fix in isolation, WITHOUT the full e2e
round. Each --rounds cycle is a COMPLETE connection (own channel, own
attach) against the SAME server process — the spec's 8-NPU P/D scene:
P and D are two connections, server never restarts. Real data-plane
traffic optional, so the reviewer can compare "with writes" vs "attach
only" vs "legacy reverse order".

What it proves (per case):
  case data (default):
      attach (NDESC/IMPORT/reciprocal) -> real PUT bytes -> quiesce ->
      TEARDOWN -> TD_ACK -> destroy. Server-side import removed BEFORE
      client TP-pair destroy — the crash-chain-free order.
  case idle (attach only, no WR ever posted):
      same handshake on a connection whose fabric traffic is exactly zero.
      Guards the degenerate path (a detach with no preceding data plane
      once lived inside conn_drop and was a race; it must stay clean).
  case legacy (review P1 acceptance):
      NO HELLO, the OLD client order: backend.close() (destroy TP pair)
      FIRST, then QUIT. On the fixed server the QUIT must NOT detach
      (unimport toward a dead TP is the forbidden reverse order) — the
      import is left for the process-teardown sweep. Client-side PASS
      means QUIT answered OK and the server still accepts a new
      connection afterwards; the reviewer greps the server log for the
      ABSENCE of "peer detached" between this cycle's connect/QUIT.

A second cycle (--rounds 2) re-connects to the same server process: the
bootstrap after TEARDOWN walks a FRESH tp query (defect-2 adjudication),
and after legacy it proves the leaked import did not wedge the server.

Usage (machine side, inside the build container):
  python teardown_smoke.py --server <ip> --port 29761 \
      --urma-device udmac0d1e2 --device 0 [--case idle|legacy] [--rounds 2]

Exit code 0 = every cycle's markers seen; anything else prints the
failing marker. Nothing here touches the B-stack (kvio_urma library
calls are the same ones e2e uses).
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
import torch_npu  # noqa: E402

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import (  # noqa: E402
    NativeUrmaStorage,
)


def make_command_channel(args):
    """Same control-plane construction as native_backend_e2e.py, trimmed."""
    if ":" in args.server:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ub_kvio_minimal"))
        from npu_client import RaSocketControl

        if not args.local_ip:
            raise SystemExit("--local-ip is required for EID-shaped server addresses")
        control = RaSocketControl(args.device, args.local_ip, args.server, args.port)

        def command(text):
            return control.command(text)
    else:
        import socket

        connection = socket.create_connection((args.server, args.port), timeout=30)
        raw = connection.makefile("rwb", buffering=0)

        def command(text):
            raw.write((text + "\n").encode())
            return raw.readline().decode().strip()

        control = SimpleNamespace(close=lambda: (raw.close(), connection.close()))
    return command, control


def attach(args, config):
    """One NativeUrmaStorage lifetime: wire bootstrap + (optional) one PUT.

    Plane construction mirrors native_backend_e2e.py exactly: the storage
    requires four MATCHING nonempty cache lists (local/value + host meta
    geometry, one entry per layer — an empty value list is rejected at
    construction, which is the signature-compat issue the machine-side
    run flagged)."""
    dtype, widths = (torch.int8, (656, 0))
    page, pages, stride = 4, 16, 4112
    local = [torch.zeros((1, stride, 1, width), dtype=dtype, device="npu") for width in widths]
    geometry = [torch.empty((pages, page, 1, width), dtype=dtype, device="meta") for width in widths]
    backend = NativeUrmaStorage(
        ["model.layers.0"], [local[0]], [local[1]], [geometry[0]], [geometry[1]], 1,
        native_config=config,
    )
    if args.case in ("data", "legacy"):
        # One real PUT round (the same byte-ingress e2e uses): a WR actually
        # crossed the fabric, so TEARDOWN later detaches a used TP, not a
        # virgin one. check_step returning = RM CQE = remote hardware ACK
        # = provable quiesce for this lifetime. legacy runs it too — the
        # old client also wrote before its close→QUIT reverse order.
        payload = bytes(range(127))
        returned = backend.upload_remote_bytes("model.layers.0", 0, 128, payload)
        assert returned == payload, "byte ingress round-trip mismatch"
        backend.check_step()
    return backend


def cooperative_teardown(command, backend):
    """The exact client-side order the fix prescribes. Prints markers."""
    torch.npu.synchronize()
    reply = command("TEARDOWN")
    if reply != "TD_ACK":
        print(f"FAIL: expected TD_ACK, got {reply!r}")
        return False
    print("MARK: TD_ACK received (silence acked; server objects resident for reuse)")
    backend.close()
    print("MARK: client aiv_destroy done (after TD_ACK — safe order)")
    return True


def run_probe(args):
    """Fresh connection, CRC, QUIT — server-aliveness probe only."""
    command, control = make_command_channel(args)
    result = dict(cycle="probe", case=args.case)
    try:
        answer = command("CRC")
        result["ok"] = answer.startswith("CRC ")
        result["crc_answered"] = result["ok"]
        print(f"MARK: fresh connection after teardown, CRC answered: {answer[:24]}...")
        try:
            command("QUIT")
        except Exception:
            pass
        return result
    finally:
        control.close()


def run_cycle(args, cycle):
    """One complete connection: channel -> [HELLO] -> bootstrap -> attach ->
    teardown (cooperative or legacy) -> [CRC] -> QUIT."""
    command, control = make_command_channel(args)
    result = dict(cycle=cycle, case=args.case)
    try:
        if args.case == "legacy":
            print("MARK: legacy cycle — no HELLO, close-before-QUIT (reverse order)")
        else:
            # Protocol negotiation (review P1): this smoke TESTS the
            # cooperative protocol, so an old server that does not answer
            # HELLO 1 is a fail, not a degradation — deploy both ends of
            # the same build first.
            hello = command("HELLO 1")
            if hello != "OK 1":
                result["error"] = f"HELLO not negotiated: {hello!r}"
                print(f"FAIL: {result['error']}")
                return result
        answer = command("TRANSPORT")
        if not answer.startswith("TRANSPORT "):
            result["error"] = f"transport query failed: {answer}"
            print(f"FAIL: {result['error']}")
            return result
        transport = answer.split()[1]
        if transport != "rtp":
            result["error"] = f"this smoke expects an RTP server, got {transport}"
            print(f"FAIL: {result['error']}")
            return result

        def bootstrap(local_eid):
            announced = args.local_ip or local_eid
            reply = command(f"NDESC {announced}")
            if not reply.startswith("DESC "):
                raise RuntimeError(f"wire bootstrap NDESC failed: {reply}")
            return reply

        def reciprocal(info):
            eid, uasid, jetty_id, token, tp = info.split()
            reply = command(f"IMPORT {eid} {uasid} {jetty_id} {token} {tp}")
            if reply == "OK":
                return
            if not reply.startswith("OK "):
                raise RuntimeError(f"server reciprocal IMPORT failed: {reply}")
            echoed = reply.split()[1]
            if echoed != tp:
                raise RuntimeError(f"reciprocal IMPORT echoed tp={echoed}, sent {tp}")

        config = SimpleNamespace(
            kvio_urma_library=args.library,
            kvio_urma_kernel=args.kernel,
            kvio_urma_device=args.urma_device,
            kvio_urma_aivs=8,
            kvio_urma_bootstrap=bootstrap,
            kvio_urma_reciprocal=reciprocal,
            kvio_urma_transport=0,
            kvio_bootstrap_identity=f"{args.server}:{args.port}/rtp",
        )
        backend = attach(args, config)

        if args.case == "legacy":
            # Review P1 acceptance: the OLD order. backend.close() destroys
            # the client TP pair FIRST; the QUIT below must then NOT trigger
            # a server-side unimport (grep the server log: no 'peer
            # detached' line between this connect and QUIT).
            backend.close()
            print("MARK: client aiv_destroy done (LEGACY order: before QUIT)")
            reply = command("QUIT")
            result["ok"] = reply == "OK"
            result["quit_answered"] = result["ok"]
            print(f"MARK: legacy QUIT answered {reply!r} — server log must show NO 'peer detached'")
            return result

        ok = cooperative_teardown(command, backend)
        result["ok"] = ok
        if ok:
            alive = command("CRC")  # dead server = timeout here
            result["server_alive_after_detach"] = alive.startswith("CRC ")
            print(f"MARK: server alive after detach (CRC answered: {alive[:24]}...)")
        return result
    finally:
        if args.case != "legacy":
            try:
                command("QUIT")
            except Exception:
                pass
        control.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    parser.add_argument("--port", type=int, default=29761)
    parser.add_argument("--urma-device", default="udmac0d1e2")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--local-ip", default="")
    parser.add_argument(
        "--case", choices=("data", "idle", "legacy"), default="data",
        help="data: one real PUT before teardown; idle: attach only; "
        "legacy: no HELLO, close-before-QUIT reverse order (P1 acceptance)",
    )
    parser.add_argument("--rounds", type=int, default=2, help="attach/teardown cycles")
    parser.add_argument("--library", default=str(Path.home() / "kvio-build/libkvio_urma.so"))
    parser.add_argument("--kernel", default=str(Path.home() / "kvio-build/kernel.o"))
    args = parser.parse_args()
    torch.npu.set_device(args.device)

    import os
    import tempfile

    with tempfile.NamedTemporaryFile(prefix="kvio_td_smoke_", delete=False) as handle:
        info_path = handle.name
    os.environ["KVIO_WIRE_INFO_FILE"] = info_path

    results = []
    for cycle in range(1, args.rounds + 1):
        results.append(run_cycle(args, cycle))
        if not results[-1].get("ok"):
            break
    # Final aliveness probe on a FRESH connection: after every cycle's
    # teardown (cooperative or legacy), the same server process must still
    # accept a connection and answer. This is the cheap client-side half
    # of the acceptance; the grep half (no 'peer detached' inside legacy
    # cycles, present inside cooperative ones) is on the server log.
    if results and results[-1].get("ok"):
        probe = run_probe(args)
        results.append(probe)
        if not probe.get("ok"):
            print(f"FAIL: server unresponsive on fresh connection: {probe}", flush=True)

    passed = bool(results) and all(r.get("ok") for r in results)
    print(json.dumps(dict(status="PASS" if passed else "FAIL", rounds=results), flush=True))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
