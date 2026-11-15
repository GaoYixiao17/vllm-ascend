#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real NPU common-model tail GET and accepted-block PUT, eager and Graph.

Uses the existing two-layer byte-payload Fixture and a dedicated remote pool.
It overwrites that pool: never supply an active model endpoint. CPU payload
comparison is an oracle only; all remote READ/WRITE uses ModelTransfer on NPU.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from validate_native_optimizations import KB, PAGE, VB, Fixture


def state(f):
    shape = (2, 2, 1, 2)
    options = dict(device="npu", dtype=torch.int32)
    return SimpleNamespace(
        topk_buffers_k=f.keys,
        topk_buffers_v=f.values,
        block_size=PAGE,
        offload_layer_names=f.names,
        _get_offload_layer_id=f.names.index,
        tail_tags=torch.full(shape, -1, **options),
        tail_dirty=torch.zeros(shape, **options),
        tail_valid=torch.zeros((*shape, PAGE), dtype=torch.uint8, device="npu"),
        tail_request_pools=torch.zeros(1, **options),
        tail_host_blocks=torch.tensor([[2, 1]], **options),
        tail_confirmed=torch.zeros(1, **options),
        tail_origin=torch.full((1,), -1, **options),
        tail_errors=torch.zeros((2, 1), **options),
        tail_addresses=torch.zeros((4, 2), dtype=torch.int64, device="npu"),
    )


def read_remote_block(f, layer, plane, block):
    """NPU GET into resident scratch, then compare that payload on CPU."""
    storage = f.backend
    binding = storage._layers[f.names[layer]]
    width = (KB, VB)[plane]
    mr = (binding.key_mr_id, binding.value_mr_id)[plane]
    base = int((binding.key_metadata, binding.value_metadata)[plane][0])
    ws = storage.primitive.workspace
    with storage.primitive.transaction():
        ws.io_nums.zero_()
        ws.io_nums[0] = 1
        ws.error_code.zero_()
        ws.mr_ids[0], ws.mr_offsets[0] = mr, 0
        ws.remote_offsets[0] = base + block * PAGE * width
        ws.block_lengths[0] = PAGE * width
        storage.primitive.transfer()
    storage.check_step()
    return (f.keys, f.values)[plane][layer].reshape(-1, width)[:PAGE].cpu().clone()


def run(a):
    """Check tail GET and accepted-block PUT using one fixed NPU fixture.

    Vary queries, MTP acceptance and dirty state across eager execution and
    Graph replay; verify both payloads and transfer counts before closing.
    """
    if not a.exclusive_pool:
        raise ValueError("This test overwrites remote KV; --exclusive-pool is required")
    torch.npu.set_device(a.device)
    a.rows, a.fused_gather = 1, False
    a.output.parent.mkdir(parents=True, exist_ok=True)
    f = Fixture(a)
    records = []
    try:
        m = state(f)
        f.backend.configure_writeback(1, PAGE)
        sampled = torch.full((1, 4), -1, dtype=torch.int64, device="npu")
        metadata = SimpleNamespace(
            num_decodes=1,
            req_ids_tensor=torch.ones(1, dtype=torch.int64, device="npu"),
            seq_lens=torch.tensor([2 * PAGE + 4], dtype=torch.int32, device="npu"),
            cum_query_lens=torch.tensor([8], dtype=torch.int32, device="npu"),
            block_table=torch.arange(f.tokens // PAGE, dtype=torch.int32, device="npu")[None],
        )

        def history():
            for name in f.names:
                f.backend.prepare_tail_pages(name, metadata, m)

        def reset_history(query):
            m.tail_tags.fill_(-1)
            m.tail_dirty.zero_()
            m.tail_valid.zero_()
            m.tail_origin.fill_(-1)
            m.tail_errors.zero_()
            metadata.cum_query_lens.fill_(query)
            for cache in (*f.keys, *f.values):
                cache.fill_(0xA5)

        def check_history(query):
            torch.npu.synchronize()
            f.backend.check_step()
            assert not bool(m.tail_errors.cpu().any())
            historical = PAGE + 4 - query
            for layer in range(2):
                for plane, width in enumerate((KB, VB)):
                    cache = (f.keys, f.values)[plane][layer].reshape(-1, width)[-PAGE:].cpu()
                    expected = torch.zeros((PAGE, width), dtype=torch.uint8)
                    expected[:historical] = f.source[layer][plane][1].reshape(PAGE, width)[:historical]
                    torch.testing.assert_close(cache, expected)

        for query in (8, 12):
            reset_history(query)
            history()
            check_history(query)
            records.append(dict(operation="historical_tail_get", mode="eager", query=query, status="PASS"))
        stream = torch.npu.Stream()
        reset_history(8)
        stream.wait_event(torch.npu.current_stream().record_event())
        with torch.npu.stream(stream):
            history()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        f.graphs.append(graph)
        with f.backend.primitive.capture_scope(), torch.npu.graph(graph, stream=stream):
            history()
        for query in (12, 8, 12):
            reset_history(query)
            f.backend.primitive.replay(graph)
            check_history(query)
            records.append(dict(operation="historical_tail_get", mode="graph", query=query, status="PASS"))

        def writeback():
            f.backend.submit_writeback(
                m.tail_tags,
                m.tail_valid,
                m.tail_dirty,
                m.tail_request_pools,
                m.tail_host_blocks,
                m.tail_confirmed,
                sampled,
                1,
                PAGE,
            )
            f.backend.validate_writeback(m.tail_tags, m.tail_valid, m.tail_dirty, m.tail_host_blocks)
            f.backend.finalize_writeback(m.tail_dirty)

        expected = [
            [row[plane][1].reshape(PAGE, width).clone() for plane, width in enumerate((KB, VB))] for row in f.source
        ]

        def reset_put(accepted, dirty, stamp):
            m.tail_tags[..., 0], m.tail_tags[..., 1] = 2, 1
            m.tail_valid.zero_()
            m.tail_valid[..., 0, :4] = 1
            m.tail_valid[..., 1, :] = 1
            m.tail_dirty.fill_(int(dirty))
            m.tail_request_pools.zero_()
            m.tail_host_blocks.copy_(torch.tensor([[2, 1]], dtype=torch.int32, device="npu"))
            m.tail_confirmed.fill_(2 * PAGE - 4)
            sampled.fill_(-1)
            sampled[0, :accepted] = 42
            for layer in range(2):
                for plane, width in enumerate((KB, VB)):
                    (f.keys, f.values)[plane][layer].reshape(-1, width)[-PAGE:].fill_(stamp + plane * 2 + layer)

        def check_put(mode, accepted, dirty, stamp, before):
            torch.npu.synchronize()
            f.backend.check_step()
            eligible = accepted == 4 and dirty
            assert f.backend.stats["put_descriptors"] - before == (4 if eligible else 0)
            assert bool((m.tail_dirty[..., 0].cpu() == int(dirty)).all())
            assert bool((m.tail_dirty[..., 1].cpu() == int(dirty and not eligible)).all())
            for layer in range(2):
                for plane in range(2):
                    if eligible:
                        expected[layer][plane].fill_(stamp + plane * 2 + layer)
                    torch.testing.assert_close(read_remote_block(f, layer, plane, 1), expected[layer][plane])
                    torch.testing.assert_close(
                        read_remote_block(f, layer, plane, 2), f.source[layer][plane][2].reshape(PAGE, (KB, VB)[plane])
                    )
            records.append(
                dict(
                    operation="accepted_block_put",
                    mode=mode,
                    accepted=accepted,
                    dirty=dirty,
                    descriptors=4 if eligible else 0,
                    status="PASS",
                )
            )

        for step, (accepted, dirty) in enumerate(((0, True), (3, True), (4, True), (4, False))):
            reset_put(accepted, dirty, 41 + step * 4)
            before = f.backend.stats["put_descriptors"]
            writeback()
            check_put("eager", accepted, dirty, 41 + step * 4, before)
        reset_put(0, True, 60)
        stream.wait_event(torch.npu.current_stream().record_event())
        with torch.npu.stream(stream):
            writeback()
        stream.synchronize()
        put_graph = torch.npu.NPUGraph()
        f.graphs.append(put_graph)
        with f.backend.primitive.capture_scope(), torch.npu.graph(put_graph, stream=stream):
            writeback()
        for step, (accepted, dirty) in enumerate(((4, True), (1, True), (4, False), (0, True), (4, True))):
            stamp = 81 + step * 4
            reset_put(accepted, dirty, stamp)
            before = f.backend.stats["put_descriptors"]
            f.backend.primitive.replay(put_graph)
            check_put("graph", accepted, dirty, stamp, before)
        result = dict(
            status="PASS_COMMON_MODEL_TAIL_AND_WRITEBACK",
            records=records,
            minimum_remote_bytes=2 * f.tokens * (KB + VB),
            max_memory_allocated=torch.npu.max_memory_allocated(),
            scope="two-layer model storage; no full model or UMC hardware claim",
        )
        a.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    finally:
        f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("endpoint", "library", "kernel"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--urma-device", default="udmac0d1e2")
    parser.add_argument("--aivs", type=int, default=2)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--exclusive-pool", action="store_true")
    run(parser.parse_args())
