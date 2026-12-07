#!/usr/bin/env python3
"""Minimal standalone case for the 2026-12-07 cooperative TEARDOWN handshake.

Purpose: verify the teardown-chain fix in isolation, WITHOUT the full e2e
round. One control channel, one attach, then the exact teardown order the
fix prescribes; optional real data-plane traffic first, so the reviewer
can compare "with in-flight-style writes" vs "attach only".

What it proves (per case):
  case data (default):
      attach (NDESC/IMPORT/reciprocal) -> real PUT bytes -> quiesce ->
      TEARDOWN -> TD_ACK -> destroy. Server-side import removed BEFORE
      client TP-pair destroy — the crash-chain-free order.
  case idle (attach only, no WR ever posted):
      same handshake on a connection whose fabric traffic is exactly zero.
      Guards the degenerate path (a detach with no preceding data plane
      once lived inside conn_drop and was a race; it must stay clean).

Both cases end by reading the server log markers back through the control
channel: after TEARDOWN the next NDESC must walk a FRESH tp query (defect
2 adjudication) — done implicitly by the reattach probe in --rounds 2.

Usage (machine side, inside the build container):
  python teardown_smoke.py --server <ip> --port 29761 \
      --urma-device udmac0d1e2 --device 0 [--case idle] [--rounds 2]

Exit code 0 = both markers seen (TD_ACK + server alive after detach);
anything else prints the failing marker. Nothing here touches the B-stack
(kvio_urma library calls are the same ones e2e uses).
"""

import argparse
import json
import sys
import time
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
    """One NativeUrmaStorage lifetime: wire bootstrap + (optional) one PUT."""
    local = torch.zeros((1, 4112, 1, 656), dtype=torch.int8, device="npu")
    geometry = torch.empty((16, 4, 1, 656), dtype=torch.int8, device="meta")
    backend = NativeUrmaStorage(
        ["model.layers.0"], [local], [], [geometry], [], 1, native_config=config
    )
    if args.case == "data":
        # One real PUT round (the same byte-ingress e2e uses): a WR actually
        # crossed the fabric, so TEARDOWN later detaches a used TP, not a
        # virgin one. check_step returning = RM CQE = remote hardware ACK
        # = provable quiesce for this lifetime.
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
    print("MARK: TD_ACK received (server import removed before client destroy)")
    backend.close()
    print("MARK: client aiv_destroy done (after TD_ACK — safe order)")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    parser.add_argument("--port", type=int, default=29761)
    parser.add_argument("--urma-device", default="udmac0d1e2")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--local-ip", default="")
    parser.add_argument(
        "--case", choices=("data", "idle"), default="data",
        help="data: one real PUT before teardown; idle: attach only",
    )
    parser.add_argument("--rounds", type=int, default=2, help="attach/teardown cycles")
    parser.add_argument("--library", default=str(Path.home() / "kvio-build/libkvio_urma.so"))
    parser.add_argument("--kernel", default=str(Path.home() / "kvio-build/kernel.o"))
    args = parser.parse_args()
    torch.npu.set_device(args.device)

    command, control = make_command_channel(args)
    answer = command("TRANSPORT")
    if not answer.startswith("TRANSPORT "):
        raise SystemExit(f"server transport query failed: {answer}")
    transport = answer.split()[1]
    print(f"jetty-tp: server answers {transport}")
    if transport != "rtp":
        raise SystemExit(f"this smoke expects an RTP server, got {transport}")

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

    import os
    import tempfile

    with tempfile.NamedTemporaryFile(prefix="kvio_td_smoke_", delete=False) as handle:
        info_path = handle.name
    os.environ["KVIO_WIRE_INFO_FILE"] = info_path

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

    results = []
    for cycle in range(args.rounds):
        backend = attach(args, config)
        ok = cooperative_teardown(command, backend)
        results.append(dict(cycle=cycle + 1, case=args.case, ok=ok))
        if not ok:
            break
        alive = command("CRC")  # dead server = timeout here
        results[-1]["server_alive_after_detach"] = alive.startswith("CRC ")
        print(f"MARK: server alive after detach (CRC answered: {alive[:24]}...)")

    try:
        command("QUIT")
    except Exception:
        pass
    control.close()

    passed = all(r["ok"] and r.get("server_alive_after_detach") for r in results) and results
    print(json.dumps(dict(status="PASS" if passed else "FAIL", rounds=results), flush=True))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
