#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Repeat real native tail-prefix admission across reusable request pools."""

import argparse
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from native_validation import config

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import NativeUrmaStorage


def run(args, packed):
    page, stride, pools = 128, 8448, 2
    dtype, widths = (torch.int8, (656, 0)) if packed else (torch.bfloat16, (512, 64))
    local = [torch.empty((pools, stride, 1, width), dtype=dtype, device="npu") for width in widths]
    geometry = [torch.empty((8, page, 1, width), dtype=dtype, device="meta") for width in widths]
    source = []
    for plane, width in enumerate(widths):
        raw = ((torch.arange(8 * page * width * dtype.itemsize) * 17 + plane * 29) % 251).to(torch.uint8)
        source.append(raw.view(dtype).reshape(8, page, 1, width))
    name = "layer"
    backend = NativeUrmaStorage(
        [name], [local[0]], [local[1]], [geometry[0]], [geometry[1]], 8, native_config=config(args)
    )
    shape = (2, 1, pools, 2)
    owner = SimpleNamespace(
        _get_offload_layer_id=lambda _: 0,
        topk_buffers_k=[local[0]],
        topk_buffers_v=[local[1]],
        tail_tags=torch.full(shape, -1, dtype=torch.int32, device="npu"),
        tail_valid=torch.zeros((*shape, page), dtype=torch.uint8, device="npu"),
        tail_dirty=torch.zeros(shape, dtype=torch.int32, device="npu"),
        tail_errors=torch.zeros((1, pools), dtype=torch.int32, device="npu"),
        tail_confirmed=torch.zeros(pools, dtype=torch.int32, device="npu"),
        tail_origin=torch.full((pools,), -1, dtype=torch.int32, device="npu"),
        tail_request_pools=torch.full((pools,), -1, dtype=torch.int32, device="npu"),
        tail_host_blocks=torch.full((pools, 2), -1, dtype=torch.int32, device="npu"),
        tail_addresses=torch.zeros((4, 1), dtype=torch.int64, device="npu"),
        offload_layer_names=[name],
        block_size=page,
    )
    metadata = SimpleNamespace(
        req_ids_tensor=torch.tensor([1, 2], dtype=torch.int32, device="npu"),
        seq_lens=torch.tensor([256, 384], dtype=torch.int32, device="npu"),
        cum_query_lens=torch.tensor([4, 8], dtype=torch.int32, device="npu"),
        block_table=torch.arange(8, dtype=torch.int32, device="npu")[None].repeat(2, 1),
        num_decodes=2,
    )
    try:
        backend.upload_snapshot(name, *(t.to("npu") for t in source))
        for iteration in range(32):
            owner.tail_tags.fill_(-1)
            owner.tail_valid.zero_()
            owner.tail_dirty.zero_()
            owner.tail_origin.fill_(-1)
            owner.tail_confirmed.zero_()
            for tensor in local:
                tensor.view(torch.uint8).fill_(0xA5)
            backend.prepare_native_tail_pages(name, metadata, owner)
            backend.check_step()
            assert int(backend.primitive.workspace.io_nums[0].cpu()) == 2
            for tensor, src, width in zip(local, source, widths):
                if not width:
                    continue
                for pool, logical in enumerate([1, 2]):
                    parity = logical % 2
                    hot = stride - 3 * page + parity * 2 * page
                    got = tensor[pool, hot : hot + page].contiguous().view(torch.uint8).cpu()
                    want = src[logical, :124].contiguous().view(torch.uint8)
                    torch.testing.assert_close(got[:124], want)
                    assert bool((got[124:] == 0).all())
            assert not bool(owner.tail_errors.cpu().any())
        print("NATIVE_TAIL_32_REUSE_TWO_REQUESTS_PASS", packed, flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ["endpoint", "library", "kernel"]:
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--aivs", type=int, default=64)
    args = parser.parse_args()
    torch.npu.set_device(0)
    for packed in [False, True]:
        run(args, packed)
