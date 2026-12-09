#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Small real-Host-DRAM Gather/accepted-tail integration test (no model weights)."""

import argparse
import json
import os
import signal
import socket
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Running this file as a script does not put the repository root on
# sys.path, but the vllm_ascend package below lives there.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import NativeUrmaStorage


def exercise_pd_worker(backend, name, source, geometry, expected_remote, remote_offsets, pages, page):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h import kvio_pd_worker as pd

    parallel = SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_rank=0,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        parallel_config=parallel,
        kv_transfer_config=SimpleNamespace(
            kv_port=0,
            kv_connector_extra_config={"pd_read_timeout_s": 30.0, "kvio_pd_max_chunk_bytes": 2048},
        ),
    )
    layout = SimpleNamespace(
        num_blocks=pages,
        kv_cache_groups=[
            SimpleNamespace(layer_names=[name], kv_cache_spec=SimpleNamespace(block_size=page)),
            SimpleNamespace(layer_names=[name + ".indexer"], kv_cache_spec=SimpleNamespace(block_size=page)),
        ],
    )
    index = torch.arange(pages * page * 3, dtype=torch.int32).remainder(61).to(torch.int8)
    index = index.reshape(pages, page, 1, 3).to("npu")
    destination_index = torch.zeros_like(index)
    manager = SimpleNamespace(offload_layer_names=[name], native_storage=backend)
    with (
        patch.object(pd, "get_ip", return_value="127.0.0.1"),
        patch.object(pd, "get_sparse_kv_offload_manager", return_value=manager),
    ):
        consumer = pd.KVIOPDConsumerWorker(config, True, layout)
        producer = pd.KVIOPDProducerWorker(config, layout, "prefill")
        consumer.register_kv_caches({name: geometry, name + ".indexer": (destination_index,)})
        producer.register_kv_caches({name: source, name + ".indexer": (index,)})
    generation = "native-real-host"
    d_id, p_id = "online" + "D" * 9, "online" + "P" * 9
    try:
        consumer.start_load_kv(
            SimpleNamespace(
                finished_req_ids=set(),
                requests=[
                    SimpleNamespace(
                        req_id=d_id,
                        kvio_generation=generation,
                        num_tokens=7,
                        main_block_ids=[1, 3],
                        indexer_block_ids=[2, 5],
                    )
                ],
            )
        )
        metadata = SimpleNamespace(
            requests={
                p_id: SimpleNamespace(
                    kvio_generation=generation,
                    remote_host="127.0.0.1",
                    remote_port=int(consumer.endpoint.rsplit(":", 1)[1]),
                    remote_tp_size=1,
                    remote_pcp_size=1,
                    remote_dcp_size=1,
                    prompt_len=7,
                    local_computed_tokens=7,
                    local_transed_tokens=0,
                    chunk_finish=True,
                    local_block_ids=[[6, 4], [3, 6]],
                )
            }
        )
        producer.start_load_kv(metadata)
        producer.on_kv_cache_written(name, metadata)
        producer.save_kv_layer(name, None, SimpleNamespace(), metadata)
        assert consumer.get_finished() == (set(), {d_id})
        assert producer.audit_state()["component_hashes"] == consumer.audit_state()["component_hashes"]
        for plane, tensor in enumerate(source):
            if not tensor.numel():
                continue
            width = tensor.shape[-1] * tensor.element_size()
            raw = tensor.view(torch.uint8).cpu().reshape(pages * page, width).numpy()
            for i in range(7):
                dst = [1, 3][i // page] * page + i % page
                src = [6, 4][i // page] * page + i % page
                start = remote_offsets[plane] + dst * width
                expected_remote[start : start + width] = raw[src].tobytes()
        for i in range(7):
            assert torch.equal(destination_index[[2, 5][i // page], i % page], index[[3, 6][i // page], i % page])
        print("PASS real P/D receiver to native remote Host DRAM", flush=True)
    finally:
        producer.shutdown()
        consumer.shutdown()


# Wire-compatible RaSocket connection frame, mirroring the device-side
# RsSocketTagSync the production server drains: 192 bytes of tag text
# (NUL padded), then 64 bytes of decimal physical device id (NUL padded).
# The smoke host_server in ras_tcp mode — its default on pure-CPU UB
# hosts — consumes exactly these 256 bytes after the TCP handshake before
# the line protocol starts, so this must be the first thing on the wire.
RAS_TAG = b"kvio-smoke"
RAS_TAG_SIZE = 192
RAS_DEV_ID_SIZE = 64


def ras_tag_frame(device_id):
    frame = bytearray(RAS_TAG_SIZE + RAS_DEV_ID_SIZE)
    frame[: len(RAS_TAG)] = RAS_TAG
    digits = str(device_id).encode()
    frame[RAS_TAG_SIZE : RAS_TAG_SIZE + len(digits)] = digits
    return bytes(frame)


def _install_signal_cleanup():
    """Turn SIGTERM/SIGINT into SystemExit so run()'s finally blocks execute.

    P&D flows kill the client between phases; dying by default signal
    disposition skips backend.close() (TP teardown) and re-creates the leak
    the sticky-latch fix addresses. Raising from the handler unwinds through
    the finally chain: backend.close() -> runtime wire teardown, QUIT to the
    server so it unpimports. Best effort only: a signal delivered while a C
    extension holds the GIL defers the handler until it returns, and SIGKILL
    is never catchable.
    """
    def _handler(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


def run(args):
    _install_signal_cleanup()
    torch.npu.set_device(args.device)
    if args.oob_mode == "auto":
        # EID-shaped server addresses (IPv6 fabric text) are only routable from
        # the Ascend device's network namespace, so the control channel must be
        # HDC-proxied through libra's RaSocket ABI; plain IPv4 stays host TCP.
        args.oob_mode = "ra_socket" if ":" in args.server else "tcp"
    connection = None
    if args.oob_mode == "ra_socket":
        # EID-only fabric: plain host TCP cannot route to the server. The
        # control channel runs over the RaSocket ABI (libra.so from CANN),
        # proxied into the Ascend device's network namespace — the same
        # provider host_server.c dlopens, so both ends share the wire format.
        # The provider sends the TAG_SYNC connection frame during its own
        # handshake: emitting a manual ras_tag_frame here would corrupt the
        # stream the server's ras_tcp accept path drains.
        if not args.local_ip:
            raise SystemExit(
                "--local-ip (this NPU's EID, e.g. from `hccn_tool -g -dev_info`) "
                "is required with --oob-mode ra_socket"
            )
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ub_kvio_minimal"))
        from npu_client import RaSocketControl

        control = RaSocketControl(args.device, args.local_ip, args.server, args.port)

        def command(text):
            return control.command(text)

    else:
        connection = socket.create_connection((args.server, args.port), timeout=30)
        # Handshake frame first: ras_tcp servers drain it before any command.
        import ubc_kv_ops

        connection.sendall(
            ras_tag_frame(ubc_kv_ops.physical_device_id(torch.npu.current_device()))
        )
        raw = connection.makefile("rwb", buffering=0)
        control = raw

        def command(text):
            raw.write((text + "\n").encode())
            return raw.readline().decode().strip()

    # Protocol negotiation FIRST (review P1, 2026-12-07): HELLO 1 pledges
    # the cooperative-teardown order this driver actually follows — quiesce
    # before TEARDOWN, destroy only after TD_ACK. It is what allows the
    # server to detach on QUIT/TEARDOWN without guessing which protocol the
    # client speaks. An old server answers ERROR and the driver still works:
    # its TEARDOWN then fails the ack check inside cooperative_close, which
    # skips the destroy — the safe degradation, on a server whose conn_drop
    # race we cannot fix anyway.
    hello = command("HELLO 1")
    if hello != "OK 1":
        print(f"NOTE: server did not negotiate HELLO 1 ({hello!r})", flush=True)

    if args.bootstrap:
        # UB-G two-phase wire bootstrap. No endpoint file is copied: the
        # transport comes from the live server (TRANSPORT), the local jetty
        # is created first (its EID is read back from the QpKey), and every
        # dynamic fact arrives in the NDESC answer between the phases.
        answer = command("TRANSPORT")
        if not answer.startswith("TRANSPORT "):
            raise RuntimeError(f"server transport query failed: {answer}")
        transport = answer.split()[1]
        if args.transport and args.transport != transport:
            raise RuntimeError(
                f"requested transport {args.transport} contradicts the server's {transport}"
            )
        print(f"jetty-tp: following the server's answer ({transport})", flush=True)

        def bootstrap(local_eid):
            # The jetty's read-back EID is the host-channel (df18) address;
            # the server's TP table is keyed on the NPU's fabric EID pair,
            # so announce --local-ip when it is provided.
            announced = args.local_ip or local_eid
            reply = command(f"NDESC {announced}")
            if not reply.startswith("DESC "):
                raise RuntimeError(f"wire bootstrap NDESC failed: {reply}")
            print(f"DBG desc: {reply}")
            return reply

        reciprocal = None
        if transport == "rtp" and args.reciprocal != "off":
            # Phase 2.5: after this side's extended RTP import, the server must
            # run its reciprocal IMPORT (host_server.c) so its half of the
            # transport point activates too. The library publishes
            # "eid uasid jetty_id token tp" through KVIO_WIRE_INFO_FILE.
            def reciprocal(info):
                eid, uasid, jetty_id, token, tp = info.split()
                reply = command(f"IMPORT {eid} {uasid} {jetty_id} {token} {tp}")
                # Version-coupled guard removed (2026-12-06 review): an old
                # server answers a bare "OK" (no echo), a new one answers
                # "OK <tp>". Accept both so this client deploys against
                # either server build; validate the echo only when present.
                if reply == "OK":
                    print(f"server reciprocal import accepted (tp={tp})", flush=True)
                    return
                if not reply.startswith("OK "):
                    raise RuntimeError(f"server reciprocal IMPORT failed: {reply}")
                echoed = reply.split()[1]
                if echoed != tp:
                    raise RuntimeError(
                        f"server reciprocal import echoed tp={echoed}, "
                        f"expected {tp}: the server imported a different "
                        "transport point than this side published"
                    )
                print(f"server reciprocal import accepted (tp={echoed})", flush=True)

        import os
        import tempfile

        with tempfile.NamedTemporaryFile(prefix="kvio_wire_info_", delete=False) as handle:
            info_path = handle.name
        os.environ["KVIO_WIRE_INFO_FILE"] = info_path

        config = SimpleNamespace(
            kvio_urma_library=args.library,
            kvio_urma_kernel=args.kernel,
            kvio_urma_device=args.urma_device,
            kvio_urma_aivs=args.aivs,
            kvio_urma_bootstrap=bootstrap,
            kvio_urma_reciprocal=reciprocal,
            kvio_urma_transport=0 if transport == "rtp" else 1,
            kvio_bootstrap_identity=f"{args.server}:{args.port}/{transport}",
        )
    else:
        config = SimpleNamespace(
            kvio_urma_endpoint=args.endpoint,
            kvio_urma_library=args.library,
            kvio_urma_kernel=args.kernel,
            kvio_urma_device=args.urma_device,
            kvio_urma_aivs=args.aivs,
        )

    expected_remote = bytearray([0xA5]) * (32 << 20)

    def crc():
        actual = command("CRC")
        expected = f"CRC {zlib.crc32(expected_remote):08x}"
        assert actual == expected, (actual, expected)

    def cooperative_close(backend, snapshot=False, expect_poisoned=False):
        """Teardown-chain contract (2026-12-07 fix, defect 1; TD_ACK
        semantics reworked 2026-12-08 after the defect-2 P0 verdict):
        the client's TP pair may be destroyed only AFTER TD_ACK — which
        now acks the silence and the connection-scoped release while the
        server keeps its objects resident for EID reuse (the live process
        never unimports: a live unimport kills in-process TP enumeration,
        deterministically). The retired import is passive — server WRs
        toward the peer exist only inside an active round, never after
        TEARDOWN — so destroying after the ack stays safe.
        RM completion means remote ACK, so the round's last check_step
        already proved the fabric quiet — the synchronize below is
        belt-and-braces (the poisoned-context path's -53 was rejected at
        plan time, never posted, so the device is idle there too).
        Order: quiesce → [SNAPSHOT] → TEARDOWN → TD_ACK → aiv_destroy.
        If TD_ACK is not forthcoming — command() raises on timeout, or an
        old server answers ERROR — do NOT destroy: skip backend.close()
        and let process exit sweep both sides. Destroying into the
        unknown half is the crash chain entered from the other end."""
        torch.npu.synchronize()
        if snapshot:
            reply = command("SNAPSHOT")
            if not reply.startswith("OK "):
                raise RuntimeError(f"P-phase snapshot failed: {reply}")
            dirty = int(reply.split()[1])
            assert dirty > 0, "P phase wrote nothing — snapshot would be empty"
            print(f"PASS P-phase snapshot saved ({dirty} dirty pages)", flush=True)
        try:
            reply = command("TEARDOWN")
        except Exception as error:  # timeout on the TD_ACK wait
            print(
                f"WARNING: TEARDOWN wait failed ({error}); leaving context to "
                "process exit instead of destroying blind",
                flush=True,
            )
            return
        if reply != "TD_ACK":
            print(
                f"WARNING: server did not ack TEARDOWN ({reply!r}); leaving "
                "context to process exit instead of destroying blind",
                flush=True,
            )
            return
        try:
            backend.close()
        except RuntimeError as error:
            # The write path deliberately poisons the context (sticky-error
            # test: invalid PUT retained + gather returns -1 with guards
            # intact). close() then re-raises after a successful teardown by
            # production design — for the e2e that poison is the PASS
            # criterion (sticky_error=True in the JSON), so swallow only
            # that specific re-raise and let the run exit 0. Any other
            # error from close is real and propagates.
            if not expect_poisoned or "unknown in-flight ownership" not in str(error):
                raise
            print("PASS sticky-error close: poisoned context torn down cleanly", flush=True)

    sticky_reported = False
    try:
        if args.phase == "d":
            # D-only round: the server (or its launcher with
            # UMC_RESTORE_IMAGE=1) already applied the P-phase image into
            # the fresh buffer. Verify the carry-over before any data-plane
            # work: a missing/blank image fails HERE, not deep in gather.
            # (RESTORE is idempotent: re-applying saved dirty pages onto the
            # same image changes nothing.)
            reply = command("RESTORE")
            if reply != "OK":
                raise RuntimeError(
                    f"D-phase restore failed: {reply} — run a 'p' round first "
                    "(SNAPSHOT) or start the server with UMC_RESTORE_IMAGE=1"
                )
            print("PASS D-round image restored", flush=True)
        for packed in (True, False):
            if args.phase == "d":
                # D-only round: restore was verified above; skip every write
                # phase (CLEAR would wipe the image, uploads would rewrite
                # it) and exercise the gather/GET read path only, once
                # (packed mode geometry), against the carried-over image.
                if not packed:
                    break
            else:
                assert command("CLEAR 1 0") == "OK"
                expected_remote[:] = bytes([0xA5]) * len(expected_remote)
            dtype, widths = (torch.int8, (656, 0)) if packed else (torch.bfloat16, (512, 64))
            page, pages, stride = 4, 16, 4112
            local = [torch.zeros((1, stride, 1, width), dtype=dtype, device="npu") for width in widths]
            geometry = [torch.empty((pages, page, 1, width), dtype=dtype, device="meta") for width in widths]
            source = []
            remote_offset = []
            offset = 0
            for plane, width in enumerate(widths):
                size = pages * page * width * dtype.itemsize
                datum = ((torch.arange(size, dtype=torch.int32) * 17 + plane * 29 + 11) % 251).to(torch.uint8)
                source.append(datum.view(dtype).reshape(pages, page, 1, width).to("npu"))
                remote_offset.append(offset)
                expected_remote[offset : offset + size] = datum.numpy().tobytes()
                offset += size
            backend = NativeUrmaStorage(
                ["model.layers.0"], [local[0]], [local[1]], [geometry[0]], [geometry[1]], 1, native_config=config
            )
            try:
                name = "model.layers.0"
                if args.phase == "d":
                    # D-only: no uploads (they would overwrite the restored
                    # image), no PD ingress, no writeback. The gather/GET
                    # loop below is the entire round — the image on the
                    # server came from the 'p' round's SNAPSHOT.
                    pass
                else:
                    backend.upload_snapshot(name, source[0], source[1])
                    backend.check_step()
                    crc()
                    # P/D byte ingress also uses real PUT + GET verification.
                    payload = bytes(range(127))
                    returned = backend.upload_remote_bytes(name, 0, 128, payload)
                    assert returned == payload
                    expected_remote[128 : 128 + len(payload)] = payload
                    crc()
                    print("PASS native snapshot and P/D byte ingress", packed, flush=True)
                    exercise_pd_worker(backend, name, source, geometry, expected_remote, remote_offset, pages, page)
                    backend.check_step()
                    crc()
                    # Restore the source and exercise same-context repeated dynamic GET.
                    backend.upload_snapshot(name, source[0], source[1])
                for plane, tensor in enumerate(source):
                    data = tensor.view(torch.uint8).cpu().numpy().tobytes()
                    begin = remote_offset[plane]
                    expected_remote[begin : begin + len(data)] = data
                # In the D round expected_remote describes what the server
                # buffer now holds (image restored at startup + CRC verified),
                # so the raw sources above simply re-state the same image.
                query = torch.full((1, 2048), -1, dtype=torch.int32, device="npu")
                membership = torch.zeros((1, 1, 2096), dtype=torch.int16, device="npu")
                table = torch.arange(pages, dtype=torch.int32, device="npu").view(1, -1)
                common = SimpleNamespace(
                    stable_prefix_lens=torch.tensor([pages * page], dtype=torch.int32, device="npu"),
                    full_kv_block_table=table,
                )
                plan = SimpleNamespace(
                    topk=query,
                    control_offset=2080,
                    common_inputs=common,
                    block_table=torch.ones((1, 2048), dtype=torch.int32, device="npu"),
                )
                # KVIO_E2E_GATHERS (default 45): stress-ladder tooling scales
                # this loop to 45/500/2000/8000 to watch cumulative production
                # cross the SQ 4096 wrap — the first five rounds keep the
                # varying-width probes, everything after runs full width.
                gather_rounds = int(os.environ.get("KVIO_E2E_GATHERS", "45"))
                for iteration in range(gather_rounds):
                    n = (0, 1, 7, 65, 2048)[iteration] if iteration < 5 else 2048
                    query.fill_(-1)
                    membership.zero_()
                    membership[0, 0, 2084] = 0
                    membership[0, 0, 2086] = stride
                    query[0, :n] = torch.arange(n, dtype=torch.int32, device="npu") % (pages * page)
                    membership[0, 0, 32 : 32 + n] = (-torch.arange(1, n + 1, dtype=torch.int32, device="npu")).to(
                        torch.int16
                    )
                    for tensor in local:
                        tensor.view(torch.uint8).fill_(0xA5)
                    backend.gather(name, plan, membership, *local, page)
                    backend.check_step()
                    assert int(backend.primitive.workspace.io_nums[0].cpu()) == n * (1 if packed else 2)
                    assert int(backend.primitive.workspace.wait_out[0].cpu()) == n * (1 if packed else 2)
                    for tensor, src, width in zip(local, source, widths):
                        if width:
                            got = tensor.view(-1, width).view(torch.uint8).cpu()
                            want = src.view(-1, width).view(torch.uint8).cpu()
                            for i in range(n):
                                assert torch.equal(got[i], want[i % (pages * page)])
                            assert bool((got[n:] == 0xA5).all()), "GET modified guards"
                if args.phase == "d":
                    # D-only round: everything below is write-path (tail
                    # prepare writes remote host pages, writeback PUTs them
                    # back, sticky-error poisons the context). Skipping it
                    # keeps the round read-only against the restored image.
                    print(
                        json.dumps(
                            dict(
                                phase="d",
                                packed=packed,
                                status="PASS",
                                dynamic_gathers=gather_rounds,
                            )
                        ),
                        flush=True,
                    )
                else:
                    backend.configure_writeback(1, page)
                    state_shape = (2, 1, 1, 2)
                    owner = SimpleNamespace(
                        _get_offload_layer_id=lambda _: 0,
                        topk_buffers_k=[local[0]],
                        topk_buffers_v=[local[1]],
                        tail_tags=torch.full(state_shape, -1, dtype=torch.int32, device="npu"),
                        tail_valid=torch.zeros((*state_shape, page), dtype=torch.uint8, device="npu"),
                        tail_dirty=torch.zeros(state_shape, dtype=torch.int32, device="npu"),
                        tail_errors=torch.zeros((1, 1), dtype=torch.int32, device="npu"),
                        tail_confirmed=torch.zeros(1, dtype=torch.int32, device="npu"),
                        tail_origin=torch.full((1,), -1, dtype=torch.int32, device="npu"),
                        tail_request_pools=torch.full((1,), -1, dtype=torch.int32, device="npu"),
                        tail_host_blocks=torch.full((1, 2), -1, dtype=torch.int32, device="npu"),
                        tail_addresses=torch.zeros((4, 1), dtype=torch.int64, device="npu"),
                        offload_layer_names=[name],
                        block_size=page,
                    )
                    meta = SimpleNamespace(
                        req_ids_tensor=torch.tensor([1], dtype=torch.int32, device="npu"),
                        seq_lens=torch.tensor([6], dtype=torch.int32, device="npu"),
                        cum_query_lens=torch.tensor([1], dtype=torch.int32, device="npu"),
                        block_table=table,
                        num_decodes=1,
                    )
                    backend.prepare_tail_pages(name, meta, owner)
                    backend.check_step()
                    hot = stride - page
                    for plane, (tensor, src, width) in enumerate(zip(local, source, widths)):
                        if not width:
                            continue
                        got = tensor.view(-1, width).view(torch.uint8).cpu()
                        want = src.view(-1, width).view(torch.uint8).cpu()
                        assert torch.equal(got[hot], want[4]), "historical tail prefix GET failed"
                        assert bool((got[hot + 1 : hot + page] == 0).all())
                        tensor.view(torch.uint8).reshape(stride, -1)[hot : hot + page].fill_(31 + plane)
                        owner.tail_valid[plane, 0, 0, 1].fill_(1)
                        owner.tail_dirty[plane, 0, 0, 1] = 1
                        owner.tail_tags[plane, 0, 0, 1] = 1
                        begin = remote_offset[plane] + page * width * dtype.itemsize
                        expected_remote[begin : begin + page * width * dtype.itemsize] = bytes([31 + plane]) * (
                            page * width * dtype.itemsize
                        )
                    owner.tail_confirmed.fill_(7)
                    # plan_writeback rejects an eligible dirty page whose host
                    # block is unset (-53): parity slot 1 writes remote host
                    # page 1, matching the expected_remote update below.
                    owner.tail_host_blocks[0, 1] = 1
                    samples = torch.tensor([[42]], dtype=torch.int64, device="npu")
                    backend.writeback_completed_blocks(
                        owner.tail_tags,
                        owner.tail_valid,
                        owner.tail_dirty,
                        owner.tail_request_pools,
                        owner.tail_host_blocks,
                        owner.tail_confirmed,
                        samples,
                        1,
                        page,
                    )
                    backend.check_step()
                    crc()
                    assert not bool(owner.tail_dirty.cpu().any()), "dirty bits survived successful PUT"
                    # Invalid eligible PUT must retain dirty state and poison the context.
                    owner.tail_dirty[0, 0, 0, 1] = 1
                    owner.tail_host_blocks[0, 1] = -1
                    backend.writeback_completed_blocks(
                        owner.tail_tags,
                        owner.tail_valid,
                        owner.tail_dirty,
                        owner.tail_request_pools,
                        owner.tail_host_blocks,
                        owner.tail_confirmed,
                        samples,
                        1,
                        page,
                    )
                    try:
                        backend.check_step()
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("invalid PUT did not poison native context")
                    assert int(owner.tail_dirty[0, 0, 0, 1].cpu()) == 1
                    crc()
                    for tensor in local:
                        tensor.view(torch.uint8).fill_(0xA5)
                    ready = backend.gather(name, plan, membership, *local, page)
                    assert int(ready[0, 0, 2084].cpu()) == -1
                    assert not bool(plan.block_table.cpu().any())
                    for tensor in local:
                        assert bool((tensor.view(torch.uint8).cpu() == 0xA5).all())
                    print(
                        json.dumps(
                            dict(
                                packed=packed,
                                status="PASS",
                                dynamic_gathers=gather_rounds,
                                native_tail_get=True,
                                accepted_put=True,
                                sticky_error=True,
                            )
                        ),
                        flush=True,
                    )
                    sticky_reported = True
            finally:
                cooperative_close(backend, expect_poisoned=sticky_reported)
        if args.phase == "p":
            # P-phase carry-over. The two write rounds leave the buffer in a
            # mixed geometry (the last one is unpacked bf16, plus the tail
            # writeback bytes) — a D round rebuilding its packed-mode source
            # would mismatch. So BEFORE snapshotting, rewrite a known,
            # deterministic packed-mode image: CLEAR + upload of the packed
            # source. The mirror then equals what a fresh D round rebuilds
            # bit-for-bit, and every gather assertion in the D round applies
            # unchanged. Server saves ONLY the dirty pages of that image
            # (space-checked server-side); the reply carries the dirty-page
            # count — assert non-zero (P actually wrote).
            assert command("CLEAR 1 0") == "OK"
            dtype, widths = (torch.int8, (656, 0))
            page, pages, stride = 4, 16, 4112
            local = [torch.zeros((1, stride, 1, width), dtype=dtype, device="npu") for width in widths]
            geometry = [torch.empty((pages, page, 1, width), dtype=dtype, device="meta") for width in widths]
            source = []
            offset = 0
            for plane, width in enumerate(widths):
                size = pages * page * width * dtype.itemsize
                datum = ((torch.arange(size, dtype=torch.int32) * 17 + plane * 29 + 11) % 251).to(torch.uint8)
                source.append(datum.view(dtype).reshape(pages, page, 1, width).to("npu"))
                offset += size
            backend = NativeUrmaStorage(
                ["model.layers.0"], [local[0]], [local[1]], [geometry[0]], [geometry[1]], 1, native_config=config
            )
            try:
                backend.upload_snapshot("model.layers.0", source[0], source[1])
                backend.check_step()
            finally:
                # snapshot=True: SNAPSHOT (server-side fingerprint scan) runs
                # while the connection is alive and the fabric is quiet,
                # inside the cooperative teardown, BEFORE TEARDOWN.
                cooperative_close(backend, snapshot=True)
            print(
                "PASS P-phase image mirrored; next: --phase d against a "
                "server restarted with UMC_RESTORE_IMAGE=1 (or the same "
                "process, if it kept serving after cooperative teardown)",
                flush=True,
            )
    finally:
        # QUIT last, after every lifetime ended cooperatively (each ended
        # with TD_ACK; server objects stay resident for EID reuse per the
        # 2026-12-08 rework). Guarded: a server that died mid-TEARDOWN
        # would turn this QUIT into a timeout that masks the original
        # exception.
        try:
            command("QUIT")
        except Exception:
            pass
        control.close()
        if connection is not None:
            connection.close()


def discover_build(defaults):
    """Find build artifacts where build_env.sh puts them: $HOME/kvio-build.

    The build has one canonical output directory; the driver reads from it
    so the smoke command stays ``python native_backend_e2e.py --bootstrap
    --server <ip>`` after a plain ``build_env.sh --tier native``.
    """
    root = Path.home() / "kvio-build"
    found, missing = {}, []
    for name, filename in defaults:
        path = root / filename
        if path.is_file():
            found[name] = str(path)
        else:
            missing.append(name)
    if missing:
        raise SystemExit(
            f"missing {' and '.join(missing)} under {root}: run "
            f"'bash csrc/kvio_urma/build_env.sh --tier native' first "
            f"(or pass --library/--kernel explicitly)"
        )
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aivs", type=int, choices=(1, 2, 4, 8, 16, 32, 64), default=8)
    parser.add_argument("--endpoint", default=None, help="endpoint file (file-copy mode; omit with --bootstrap)")
    parser.add_argument("--library", default=None, help="libkvio_urma.so path; default: ~/kvio-build")
    parser.add_argument("--kernel", default=None, help="kernel.o path; default: ~/kvio-build")
    parser.add_argument("--server", default="192.168.0.214")
    parser.add_argument("--port", type=int, default=29763)
    parser.add_argument("--urma-device", default="udmac0d1e2")
    parser.add_argument("--oob-mode", choices=("auto", "tcp", "ra_socket"), default="auto",
                        help="control-plane transport: auto picks ra_socket for EID-shaped "
                             "server addresses (IPv6 fabric text, proxied through the Ascend "
                             "device namespace via libra.so) and plain tcp for IPv4")
    parser.add_argument("--local-ip", default="",
                        help="this NPU's EID text (hccn_tool -g -dev_info); required with "
                             "--oob-mode ra_socket")
    parser.add_argument("--device", type=int, default=0,
                        help="NPU index (torch device and RaSocket phy_id)")
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="UB-G wire bootstrap: no endpoint file; query TRANSPORT, create the local jetty, "
        "announce its EID (NDESC) and attach the live DESC answer",
    )
    parser.add_argument("--transport", default="", choices=("", "rtp", "ctp"),
                        help="expected transport; must agree with the server's answer")
    parser.add_argument("--reciprocal", choices=("on", "off"), default="on",
                        help="RTP wire bootstrap: send the server a reciprocal IMPORT after "
                             "attach (default on; off reproduces the -55 single-sided baseline)")
    parser.add_argument("--phase", choices=("full", "p", "d"), default="full",
                        help="P/D split for the crash-chain workaround: 'p' runs the write "
                             "phases then commands SNAPSHOT (server saves ONLY dirty pages "
                             "to disk, space-checked) and exits; 'd' runs against the image "
                             "a prior 'p' round saved (server restores it into the fresh "
                             "buffer at startup via UMC_RESTORE_IMAGE, or the driver can "
                             "send RESTORE itself); 'full' is the legacy unsplit flow")
    args = parser.parse_args()
    if not args.bootstrap and not args.endpoint:
        parser.error("--endpoint is required unless --bootstrap is set")
    if not args.library or not args.kernel:
        artifacts = [("library", "libkvio_urma.so"), ("kernel", "kernel.o")]
        discovered = discover_build([pair for pair in artifacts if not getattr(args, pair[0])])
        args.library = args.library or discovered.get("library")
        args.kernel = args.kernel or discovered.get("kernel")
    run(args)
