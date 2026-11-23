"""Real NPU GET/PUT against host_server.c; no CPU data transfer fallback."""
import argparse
import json
import os
import re
import socket
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-ip", required=True)
    parser.add_argument("--server-ip", required=True)
    parser.add_argument("--port", type=int, default=29761)
    parser.add_argument("--endpoints", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--qp-num", type=int, default=8)
    parser.add_argument("--counts", type=int, nargs="+", default=[1])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--operations", nargs="+", choices=["GET", "PUT"], default=["GET", "PUT"])
    parser.add_argument("--result", default="npu-result.json")
    parser.add_argument("--jetty-tp", choices=["ctp", "rtp"], default=os.environ.get("UMC_JETTY_TP", "ctp"),
                        help="Transport-point type: ctp is UB-C (default), rtp is UB-G. "
                             "Forwarded to the UMC runtime through UMC_JETTY_TP and must match the server.")
    parser.add_argument("--reciprocal-import-log", help="Log receiving this process's UMC stdout/stderr; experimental RM reciprocal import")
    args = parser.parse_args()
    # UB-G keeps the Ubc profile and flips only the transport-point type to RTP;
    # nothing normalizes CTP into RTP implicitly, so the switch must be explicit
    # and symmetric on both ends.
    os.environ["UMC_JETTY_TP"] = args.jetty_tp
    if not all(1 <= n <= 4096 for n in args.counts) or args.rounds < 1:
        parser.error("counts must be 1..4096 and rounds positive")
    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    total = torch.npu.get_device_properties(args.device).total_memory
    torch.npu.set_per_process_memory_fraction(256 * 1024**2 / total, args.device)
    torch.npu.reset_peak_memory_stats(args.device)
    # Initialize the NPU runtime before loading the KVIO extension libraries.
    import ub_kv_ops
    import ub_kvio_ext  # noqa: F401
    device = f"npu:{args.device}"
    count = max(args.counts)
    payload = torch.full((count * 576 + 128,), 0xa5, dtype=torch.uint8, device=device)
    scalar = lambda x: torch.tensor([x], dtype=torch.int64, device=device)
    zeros = torch.zeros(count, dtype=torch.int64, device=device)
    blocks = torch.arange(1, count + 1, dtype=torch.int64, device=device)
    offsets = torch.arange(count, dtype=torch.int64, device=device) * 576
    lengths = torch.full((count,), 576, dtype=torch.int64, device=device)
    # Capacity < 4 selects the kernel's documented blockId*4096 addressing path.
    table = torch.zeros((1, 2), dtype=torch.int64, device=device)
    task, model, namespace = scalar(1), scalar(0), scalar(1)
    records = []
    result = {"passed": False, "scope": "NPU single-sided GET/PUT to remote Host memory"}
    initialized = False
    control = None
    sock = None
    try:
        ok = ub_kv_ops.ub_init(
            local_ip=args.local_ip, remote_ips=[args.server_ip], port=args.port,
            qp_num=args.qp_num, phy_id=args.device, stripe_count=256,
            oob_mode="static_config", profile="ubc", conn_mode="rm",
            static_endpoints_yaml=str(Path(args.endpoints).resolve()),
            cache_addrs=[payload.data_ptr()], cache_lens=[payload.numel()],
            rdma_read_block_size=4096, rdma_write_block_size=4096)
        initialized = bool(ok)
        assert initialized and ub_kv_ops.ub_is_ready(), "ub_init did not become ready"
        snapshot = ub_kv_ops.ub_get_resource_snapshot()
        print("RESOURCE", snapshot, flush=True)
        result["resource_snapshot"] = str(snapshot)
        sock = socket.create_connection((args.server_ip, args.port), timeout=15)
        sock.settimeout(120)
        control = sock.makefile("rwb", buffering=0)

        def command(text):
            control.write((text + "\n").encode())
            reply = control.readline().decode().strip()
            assert reply == "OK", (text, reply)

        def pattern(n, seed):
            return torch.tensor([
                ((i * 73 + (i >> 8) * 19 + seed * 31) ^ ((i >> 3) + seed)) & 255
                for i in range(n * 576)], dtype=torch.uint8)

        if args.reciprocal_import_log:
            # Use the runtime's actual allocated endpoint, not an invented jetty ID.
            matches = re.findall(r"CreateLocalJetty ok:.*?uasid=(\d+) id=(\d+).*?localEid=(\S+)",
                                 Path(args.reciprocal_import_log).read_text())
            assert matches, "runtime did not log its allocated local endpoint"
            uasid, jetty, eid = matches[0]
            if args.jetty_tp == "rtp":
                # Extended RTP import requires the client's transport-point
                # handle; CTP imports never needed one.
                tp = re.findall(r"tpHandle[=:](\d+)",
                                Path(args.reciprocal_import_log).read_text())
                assert tp, "UB-G reciprocal import needs the client tpHandle in the runtime log"
                command(f"IMPORT {eid} {uasid} {jetty} 4242 {tp[-1]}")
            else:
                command(f"IMPORT {eid} {uasid} {jetty} 4242")

        for n in args.counts:
            for r in range(args.rounds):
                for name in args.operations:
                    opcode, seed = (0x46, 1 + r * 2) if name == "GET" else (0x45, 102 + r * 2)
                    expected = pattern(n, seed)
                    payload.fill_(0xa5)
                    if name == "GET":
                        command(f"FILL {n} {seed}")
                    else:
                        payload[:n * 576].copy_(expected)
                        command(f"CLEAR {n} {seed}")
                    torch.npu.synchronize(args.device)
                    start = time.monotonic()
                    error = torch.ops._C_ascend.npu_get_put_batch(
                        task, model, namespace, scalar(n), scalar(opcode),
                        zeros, blocks, offsets, zeros, lengths, table)
                    done = torch.ops._C_ascend.npu_send_wait(task, scalar(n))
                    torch.npu.synchronize(args.device)
                    elapsed = time.monotonic() - start
                    codes = (int(error.reshape(-1)[0].item()), int(done.reshape(-1)[0].item()))
                    actual = payload.cpu()
                    if codes != (0, 0):
                        result["failed_io"] = dict(operation=name, count=n, codes=codes,
                            payload_matches=bool(torch.equal(actual[:n * 576], expected)),
                            actual_prefix=actual[:32].tolist(), expected_prefix=expected[:32].tolist())
                        control.write(f"VERIFY {n} {seed}\n".encode())
                        result["failed_io"]["remote_verify_reply"] = control.readline().decode().strip()
                        print("FAILED_IO", json.dumps(result["failed_io"]), flush=True)
                        try:
                            diag = ub_kv_ops.ub_dump_diag()
                            Path(args.result + ".diag.json").write_text(json.dumps(diag, indent=2))
                            print("DIAG", {k: v for k, v in diag.items()
                                           if k in ("hw_async_events", "hw_cr_errs", "jetty_state_name")}, flush=True)
                        except Exception as diag_error:
                            print("DIAG_ERROR", repr(diag_error), flush=True)
                    assert codes == (0, 0), (name, n, codes)
                    assert torch.equal(actual[:n * 576], expected), (name, n, "payload mismatch")
                    assert bool((actual[n * 576:] == 0xa5).all()), "local guard modified"
                    command(f"VERIFY {n} {seed}")
                    rec = dict(operation=name, count=n, bytes_per_io=576, round=r,
                               seconds=elapsed, errors=codes, payload_and_guards=True)
                    records.append(rec)
                    print("PASS", json.dumps(rec), flush=True)
        result["passed"] = True
    except BaseException as exc:
        result["error"] = repr(exc)
        raise
    finally:
        result["cases"] = records
        result["peak_allocated_MiB"] = torch.npu.max_memory_allocated(args.device) / 1024**2
        result["peak_reserved_MiB"] = torch.npu.max_memory_reserved(args.device) / 1024**2
        Path(args.result).write_text(json.dumps(result, indent=2) + "\n")
        if control:
            try:
                control.write(b"QUIT\n")
                control.readline()
            except OSError:
                pass
            control.close()
        if sock:
            sock.close()
        if initialized:
            ub_kv_ops.ub_destroy()


if __name__ == "__main__":
    main()
