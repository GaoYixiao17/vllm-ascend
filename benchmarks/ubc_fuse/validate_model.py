#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dedicated-pool model ingress/tail/writeback acceptance, without weights."""

import argparse
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.urma_model import UrmaModelStorage


def run(a):
    torch.npu.set_device(0)
    layers, page, width, pages, hot = 2, 4, 656, 540, 4096
    k = [torch.full((1, hot, 1, width), 0xA5, dtype=torch.uint8, device="npu") for _ in range(layers)]
    v = [torch.empty((1, hot, 1, 0), dtype=torch.uint8, device="npu") for _ in range(layers)]
    hk = [torch.empty((pages, page, 1, width), dtype=torch.uint8, device="meta") for _ in range(layers)]
    hv = [torch.empty((pages, page, 1, 0), dtype=torch.uint8, device="meta") for _ in range(layers)]
    original = [
        (torch.arange(pages * page * width).remainder(251).byte() + layer).reshape(pages, page, 1, width)
        for layer in range(layers)
    ]
    sources = [t.npu() for t in original]
    empty = [torch.empty((pages, page, 1, 0), dtype=torch.uint8, device="npu") for _ in range(layers)]
    names = ["layer0", "layer1"]
    m = SimpleNamespace(
        sparse_kv_offload_config=SimpleNamespace(
            urma_config=dict(
                library=a.library,
                kernel=a.kernel,
                endpoint=a.endpoint,
                device_names={"7": "udmac0d0e2"},
                aivs=8,
                window=16,
            )
        ),
        topk_buffers_k=k,
        topk_buffers_v=v,
        k_caches_cpu=hk,
        v_caches_cpu=hv,
        offload_layer_names=names,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=0)),
        tp_rank=0,
        tp_size=1,
        max_num_tokens=2048,
        num_layers=layers,
        npu_pool_capacity=1,
        block_size=page,
        token_size_bytes_k=width,
        token_size_bytes_v=0,
        _as_cache_tuple=tuple,
        _get_offload_layer_id=names.index,
    )
    shape = (2, layers, 1, 2)
    m.tail_tags = torch.full(shape, -1, dtype=torch.int32, device="npu")
    m.tail_dirty = torch.zeros(shape, dtype=torch.int32, device="npu")
    m.tail_valid = torch.zeros((*shape, page), dtype=torch.uint8, device="npu")
    m.tail_errors = torch.zeros((layers, 1), dtype=torch.int32, device="npu")
    m.tail_confirmed = torch.zeros(1, dtype=torch.int32, device="npu")
    m.tail_origin = torch.full((1,), -1, dtype=torch.int32, device="npu")
    m.tail_request_pools = torch.zeros(1, dtype=torch.int32, device="npu")
    m.tail_host_blocks = torch.zeros((1, 2), dtype=torch.int32, device="npu")
    caches = {name: (sources[i], empty[i], hk[i], hv[i], k[i], v[i]) for i, name in enumerate(names)}
    connection = socket.create_connection((a.server, a.port), timeout=60)
    control = connection.makefile("rwb", buffering=0)
    control.write(b"CLEAR 1 0\n")
    assert control.readline().strip() == b"OK"
    storage = UrmaModelStorage(m, caches)
    slots = torch.arange(2048, dtype=torch.int32, device="npu")
    for name in names:
        storage.prefill(name, slots)
    storage.pool.check()
    metadata = SimpleNamespace(
        num_decodes=1,
        req_ids_tensor=torch.ones(1, dtype=torch.int32, device="npu"),
        seq_lens=torch.tensor([2049], dtype=torch.int32, device="npu"),
        cum_query_lens=torch.tensor([2], dtype=torch.int32, device="npu"),
        block_table=torch.arange(pages, dtype=torch.int32, device="npu").reshape(1, -1),
    )
    sampled = torch.tensor([[7, 8]], dtype=torch.int64, device="npu")
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    records = []

    def reset():
        m.tail_tags.fill_(-1)
        m.tail_dirty.zero_()
        m.tail_valid.zero_()
        m.tail_origin.fill_(-1)
        for tensor in k:
            tensor.fill_(0xA5)

    def prepare():
        for name in names:
            storage.prepare_tail(name, metadata)

    with torch.npu.stream(stream):
        reset()
        prepare()
    storage.pool.check()
    graph = torch.npu.NPUGraph()
    with storage.pool.capture_scope(), torch.npu.graph(graph, stream=stream):
        prepare()
    for mode in ("eager", "graph"):
        with torch.npu.stream(stream):
            reset()
            if mode == "eager":
                prepare()
            else:
                storage.pool.replay(graph)
        storage.pool.check()
        for layer in range(layers):
            assert torch.equal(
                k[layer].cpu().reshape(hot, width)[4092:4095], original[layer].reshape(-1, width)[2044:2047]
            )
            assert bool((k[layer].cpu().reshape(hot, width)[4095] == 0).all())
        with torch.npu.stream(stream):
            for tensor in k:
                tensor.view(hot, width)[4095].fill_(77)
                tensor.view(hot, width)[4084].fill_(88)
            storage.writeback(metadata, sampled)
        assert bool((m.tail_dirty[0, :, 0, 1].cpu() == 0).all())
        assert bool((m.tail_dirty[0, :, 0, 0].cpu() == 1).all())
        ws = storage.ws
        for layer in range(layers):
            with torch.npu.stream(stream), storage.pool.transaction():
                ws.io_nums.zero_()
                ws.io_nums[0] = 1
                ws.mr_ids[0] = storage.source_ids[layer, 0]
                ws.mr_offsets[0] = 0
                ws.remote_offsets[0] = storage.remote[layer, 0].offset + 511 * page * width
                ws.block_lengths[0] = page * width
                ws.error_code.zero_()
                storage.pool.transfer(0x46)
            storage.pool.check()
            actual = sources[layer].cpu().reshape(-1, width)[:page]
            expected = original[layer].reshape(-1, width)[2044:2048].clone()
            expected[3].fill_(77)
            assert torch.equal(actual, expected), (mode, layer, "accepted PUT not visible remotely")
        records.append(
            dict(
                mode=mode,
                status="PASS",
                ingress="native PUT",
                history="native GET",
                accepted_put=True,
                incomplete_page_retained=True,
            )
        )
        print(records[-1], flush=True)
    graph.reset()
    storage.pool.close()
    control.write(b"QUIT\n")
    assert control.readline().strip() == b"OK"
    control.close()
    connection.close()
    Path(a.output).write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "kernel", "endpoint", "server", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--port", type=int, required=True)
    run(p.parse_args())
