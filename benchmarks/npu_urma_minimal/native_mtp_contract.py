#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real URMA MTP3 transport contracts: four query rows and accepted-tail PUT.

Synthetic descriptors validate transport behavior; actual model acceptance is
measured separately with the model runner's unmodified sampling output.
"""

import argparse
import zlib
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from native_validation import REMOTE_BYTES, Peer, config, emit

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import NativeUrmaStorage

PAGE, TOKENS, STRIDE, TOPK, ROWS = 128, 1024, 8448, 2048, 4


def run_layout(args, peer, packed):
    dtype, widths = (torch.int8, (656, 0)) if packed else (torch.bfloat16, (512, 64))
    local = [torch.empty((1, STRIDE, 1, width), dtype=dtype, device="npu") for width in widths]
    geometry = [torch.empty((TOKENS // PAGE, PAGE, 1, width), dtype=dtype, device="meta") for width in widths]
    source = []
    for plane, width in enumerate(widths):
        raw = ((torch.arange(TOKENS * width * dtype.itemsize) * 17 + plane * 31) % 251).to(torch.uint8)
        source.append(raw.view(dtype).reshape(TOKENS // PAGE, PAGE, 1, width))
    backend = NativeUrmaStorage(
        ["layer"], [local[0]], [local[1]], [geometry[0]], [geometry[1]], ROWS, native_config=config(args)
    )
    backend.configure_writeback(1, PAGE)
    original = bytearray([0xA5]) * REMOTE_BYTES
    for data, metadata in zip(source, backend.host_metadata("layer")):
        begin = int(metadata[0])
        raw = data.view(torch.uint8).numpy().tobytes()
        original[begin : begin + len(raw)] = raw
    peer.command("CLEAR 1 0")
    try:
        backend.upload_snapshot("layer", *(tensor.to("npu") for tensor in source))
        backend.check_step()
        query = torch.full((ROWS, TOPK), -1, dtype=torch.int32, device="npu")
        membership = torch.zeros((ROWS, 1, 2096), dtype=torch.int16, device="npu")
        membership[..., 2086] = STRIDE
        table = torch.arange(TOKENS // PAGE, dtype=torch.int32, device="npu")[None].repeat(ROWS, 1)
        plan = SimpleNamespace(
            topk=query,
            control_offset=2080,
            block_table=torch.arange(STRIDE // PAGE, dtype=torch.int32, device="npu")[None],
            common_inputs=SimpleNamespace(
                stable_prefix_lens=torch.full((ROWS,), TOKENS, dtype=torch.int32, device="npu"),
                full_kv_block_table=table,
            ),
        )
        for count in (0, 1, 7, 65, 2048):
            query.fill_(-1)
            membership[..., 32:2080].zero_()
            expected = [torch.full((STRIDE, width * dtype.itemsize), 0xA5, dtype=torch.uint8) for width in widths]
            total = 0
            for row in range(ROWS):
                n = max(count - row, 0)
                total += n
                tokens = (torch.arange(n) * 7 + row * 31) % TOKENS
                slots = row * TOPK + torch.arange(n)
                query[row, :n].copy_(tokens)
                membership[row, 0, 32 : 32 + n].copy_((-slots - 1).to(torch.int16))
                for plane, width in enumerate(widths):
                    if width:
                        expected[plane][slots] = source[plane].reshape(TOKENS, width).view(torch.uint8)[tokens]
            for tensor in local:
                tensor.view(torch.uint8).fill_(0xA5)
            backend.gather("layer", plan, membership, *local, PAGE)
            backend.check_step()
            assert int(backend.primitive.workspace.wait_out.cpu()[0]) == total * (1 if packed else 2)
            for actual, wanted, width in zip(local, expected, widths):
                if width:
                    assert torch.equal(actual.view(torch.uint8).cpu().reshape(STRIDE, -1), wanted)
            emit(
                event="mtp_four_row_gather",
                packed=packed,
                count=count,
                descriptors=total * (1 if packed else 2),
                status="PASS",
            )
        shape = (2, 1, 1, 2)
        for accepted in range(5):
            backend.upload_snapshot("layer", *(tensor.to("npu") for tensor in source))
            tags = torch.full(shape, -1, dtype=torch.int32, device="npu")
            valid = torch.zeros((*shape, PAGE), dtype=torch.uint8, device="npu")
            dirty = torch.zeros(shape, dtype=torch.int32, device="npu")
            expected_remote = bytearray(original)
            for plane, (cache, width, metadata) in enumerate(zip(local, widths, backend.host_metadata("layer"))):
                if not width:
                    continue
                tags[plane, 0, 0, 1] = 1
                valid[plane, 0, 0, 1].fill_(1)
                dirty[plane, 0, 0, 1] = 1
                tags[plane, 0, 0, 0] = 2
                valid[plane, 0, 0, 0, :4] = 1
                dirty[plane, 0, 0, 0] = 1
                cache.view(torch.uint8).reshape(STRIDE, -1)[STRIDE - PAGE : STRIDE].fill_(31 + plane)
                cache.view(torch.uint8).reshape(STRIDE, -1)[STRIDE - 3 * PAGE : STRIDE - 2 * PAGE].fill_(71 + plane)
                if accepted == 4:
                    begin = int(metadata[0]) + PAGE * width * dtype.itemsize
                    expected_remote[begin : begin + PAGE * width * dtype.itemsize] = bytes([31 + plane]) * (
                        PAGE * width * dtype.itemsize
                    )
            samples = torch.full((1, 4), -1, dtype=torch.int64, device="npu")
            samples[0, :accepted] = 42
            backend.writeback_completed_blocks(
                tags,
                valid,
                dirty,
                torch.tensor([0], dtype=torch.int32, device="npu"),
                torch.tensor([[2, 1]], dtype=torch.int32, device="npu"),
                torch.tensor([2 * PAGE - 4], dtype=torch.int32, device="npu"),
                samples,
                1,
                PAGE,
            )
            backend.check_step()
            ws = backend.primitive.workspace
            block_bytes = [PAGE * width * dtype.itemsize for width in widths if width]
            expected_count = len(block_bytes) if accepted == 4 else 0
            assert int(ws.io_nums.cpu()[0]) == expected_count
            assert ws.block_lengths[:expected_count].cpu().tolist() == (block_bytes if accepted == 4 else [])
            for plane, width in enumerate(widths):
                if width:
                    assert int(dirty[plane, 0, 0, 1].cpu()) == int(accepted < 4)
                    assert int(dirty[plane, 0, 0, 0].cpu()) == 1
            assert peer.command("CRC") == f"CRC {zlib.crc32(expected_remote):08x}"
            emit(
                event="mtp_accepted_tail",
                packed=packed,
                accepted_including_bonus=accepted,
                block_bytes=block_bytes,
                put_descriptors=expected_count,
                unaccepted_page_retained=True,
                status="PASS",
            )
        emit(event="mtp_transport_contract", packed=packed, rows=ROWS, aivs=args.aivs, status="PASS")
    finally:
        backend.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "library", "kernel"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--urma-device", default="udmac0d1e2")
    parser.add_argument("--aivs", type=int, default=64)
    parser.add_argument("--window", type=int, choices=(1, 2, 4, 8, 16), default=16)
    parser.add_argument("--server", default="192.168.0.214")
    parser.add_argument("--port", type=int, default=29765)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.npu.set_per_process_memory_fraction(0.005)
    peer = Peer(args)
    try:
        for packed in (False, True):
            run_layout(args, peer, packed)
    finally:
        peer.close()
