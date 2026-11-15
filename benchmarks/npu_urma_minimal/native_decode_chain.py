#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Two-layer synthetic Decode KV lifecycle using actual URMA and A5 SFA.

No model weights, model scheduler, Graph or distributed ranks are involved.
CPU tensors form an independent oracle; they never replace the remote payload.
"""

import argparse
import zlib
from types import SimpleNamespace

import numpy as np
import torch
import torch_npu  # noqa: F401
from native_validation import REMOTE_BYTES, Peer, config, emit

import vllm_ascend.ops  # noqa: F401
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import NativeUrmaStorage
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager
from vllm_ascend.ops.triton.sparse_offload_plan import resident_plan_inputs
from vllm_ascend.utils import enable_custom_op

PAGE = 128
TOKENS = 1024
STRIDE = 4352
LAYERS = 2
HEADS = 16
CONTROL = 2080
WIDTH = 512
ROPE_WIDTH = 64
TOPK = 2048


def payload(packed, count, seed):
    index = torch.arange(count * WIDTH).reshape(count, WIDTH)
    nope = ((index * 3 + seed * 7).remainder(31).float() - 15) / 32
    rope = ((torch.arange(count * ROPE_WIDTH).reshape(count, ROPE_WIDTH) + seed).remainder(13).float() - 6) / 64
    rope = rope.bfloat16()
    if not packed:
        return [nope.bfloat16(), rope]
    nope = nope.to(torch.float8_e4m3fn)
    scales = torch.full((count, WIDTH // PAGE), 0.5, dtype=torch.float32)
    raw = torch.cat((nope.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), dim=-1)
    return [raw.view(torch.float8_e4m3fn), torch.empty((count, 0), dtype=torch.float8_e4m3fn)]


def unpack(gold, packed):
    if not packed:
        return gold[0].float(), gold[1].float()
    raw = gold[0].view(torch.uint8)
    return (
        raw[:, :WIDTH].contiguous().view(torch.float8_e4m3fn).float() * 0.5,
        raw[:, WIDTH : WIDTH + ROPE_WIDTH * 2].contiguous().view(torch.bfloat16).float(),
    )


def attention(query, rope, caches, indices, table, tokens):
    return DeviceOperator.execute_sparse_flash_attention_process(
        SimpleNamespace(scale=(WIDTH + ROPE_WIDTH) ** -0.5, sfa_qsfa_tile_size=PAGE, qk_rope_head_dim=ROPE_WIDTH),
        query,
        rope,
        tuple(t.reshape(-1, PAGE, 1, t.shape[-1]) for t in caches if t.numel()),
        indices,
        None,
        torch.tensor([1], dtype=torch.int32, device="npu"),
        torch.tensor([tokens], dtype=torch.int32, device="npu"),
        block_table=table,
    )


def run_layout(args, peer, packed):
    peer.command("CLEAR 1 0")
    expected_remote = bytearray([0xA5]) * REMOTE_BYTES
    dtype, widths = (torch.float8_e4m3fn, (656, 0)) if packed else (torch.bfloat16, (WIDTH, ROPE_WIDTH))
    names = [f"model.layers.{i}" for i in range(LAYERS)]
    # All layers/planes alias one owner allocation while preserving logical boundaries.
    lengths = [STRIDE * width for _ in names for width in widths]
    parent = torch.empty(sum(lengths) + 128, dtype=dtype, device="npu")
    parent.view(torch.uint8).fill_(0xA5)
    local, offset = [], 64
    for _ in names:
        pair = []
        for width in widths:
            count = STRIDE * width
            pair.append(parent[offset : offset + count].reshape(1, STRIDE, 1, width))
            offset += count
        local.append(pair)
    host = [
        [torch.empty((TOKENS // PAGE, PAGE, 1, width), dtype=dtype, device="meta") for width in widths] for _ in names
    ]
    backend = NativeUrmaStorage(
        names,
        [p[0] for p in local],
        [p[1] for p in local],
        [p[0] for p in host],
        [p[1] for p in host],
        1,
        native_config=config(args),
    )
    backend.configure_writeback(1, PAGE)
    gold = [payload(packed, TOKENS, i + 1) for i in range(LAYERS)]
    state_shape = (2, LAYERS, 1, 2)
    owner = SimpleNamespace(
        _get_offload_layer_id=names.index,
        topk_buffers_k=[p[0] for p in local],
        topk_buffers_v=[p[1] for p in local],
        offload_layer_names=names,
        block_size=PAGE,
        tail_tags=torch.full(state_shape, -1, dtype=torch.int32, device="npu"),
        tail_valid=torch.zeros((*state_shape, PAGE), dtype=torch.uint8, device="npu"),
        tail_dirty=torch.zeros(state_shape, dtype=torch.int32, device="npu"),
        tail_errors=torch.zeros((LAYERS, 1), dtype=torch.int32, device="npu"),
        tail_confirmed=torch.zeros(1, dtype=torch.int32, device="npu"),
        tail_origin=torch.full((1,), -1, dtype=torch.int32, device="npu"),
        tail_request_pools=torch.full((1,), -1, dtype=torch.int32, device="npu"),
        tail_host_blocks=torch.full((1, 2), -1, dtype=torch.int32, device="npu"),
        tail_addresses=torch.zeros((4, LAYERS), dtype=torch.int64, device="npu"),
        indexshare_prefetch=None,
        hidden_state_prefetch=None,
        tail_writeback_done=None,
        plan_backend=SimpleNamespace(npu_request_pools={}, npu_capture_needs_reset=False),
    )

    def assign_single_pool(requests):
        owner.plan_backend.npu_request_pools = {request: 0 for request in requests}
        return [1 for _ in requests]

    owner.plan_backend.assign_npu_request_pools = assign_single_pool
    table_local = torch.arange(STRIDE // PAGE, dtype=torch.int32, device="npu")[None]
    topk = torch.full((1, TOPK), -1, dtype=torch.int32, device="npu")
    membership = torch.zeros((1, 1, CONTROL + 16), dtype=torch.int16, device="npu")
    membership[..., CONTROL + 6] = STRIDE
    table = torch.empty((1, TOKENS // PAGE), dtype=torch.int32, device="npu")
    plan = SimpleNamespace(
        topk=topk,
        control_offset=CONTROL,
        block_table=table_local,
        common_inputs=SimpleNamespace(
            stable_prefix_lens=torch.tensor([TOKENS], dtype=torch.int32, device="npu"), full_kv_block_table=table
        ),
    )
    query_rope = torch.full((1, HEADS, ROPE_WIDTH), 1 / 64, dtype=torch.bfloat16, device="npu")
    max_cpu_error = 0.0

    def crc():
        for name, planes in zip(names, gold):
            for data, metadata in zip(planes, backend.host_metadata(name)):
                raw = data.contiguous().view(torch.uint8).numpy().tobytes()
                begin = int(metadata[0])
                expected_remote[begin : begin + len(raw)] = raw
        assert peer.command("CRC") == f"CRC {zlib.crc32(expected_remote):08x}"

    try:
        for name, planes in zip(names, gold):
            sources = [p.reshape(TOKENS // PAGE, PAGE, 1, p.shape[-1]).to("npu") for p in planes]
            backend.upload_snapshot(name, *sources)
        backend.check_step()
        crc()
        stats = backend.primitive.registration_stats
        assert stats["physical_mrs"] < stats["logical_regions"], stats
        for step, count in enumerate((1, 3, 129, 128, 257, 0, 65, 7)):
            # Each case is a new request reusing one pool, with a new physical page map.
            # Execute the manager's real tail-generation reset rather than retaining stale tags.
            pools = SparseKVOffloadManager.assign_npu_request_pools(owner, [f"synthetic-{step}"])
            permutation = torch.roll(torch.tensor([6, 2, 7, 1, 5, 0, 4, 3]), step)
            table.copy_(permutation[None].to(torch.int32))
            current_logical = (17 + step * 73) % TOKENS
            current_physical = int(permutation[current_logical // PAGE]) * PAGE + current_logical % PAGE
            # Actual current-KV PUT, distinct layer payloads and changing block mapping.
            for layer, name in enumerate(names):
                current = payload(packed, 1, 41 + step * 3 + layer)
                backend.write_tokens(
                    name, torch.tensor([current_physical], device="npu"), current[0].to("npu"), current[1].to("npu")
                )
                for target, source in zip(gold[layer], current):
                    target[current_physical : current_physical + 1].view(torch.uint8).copy_(source.view(torch.uint8))
            selected = (torch.arange(count) * 37 + step * 13) % TOKENS
            if count:
                selected[0] = current_logical
            if count > 1:
                selected[1] = 2 * PAGE - 1
            physical = permutation[selected // PAGE] * PAGE + selected % PAGE
            slots = (torch.arange(count) * 3 + step * 7) % TOPK
            topk.fill_(-1)
            topk[0, :count].copy_(selected)
            membership[..., 32:CONTROL].zero_()
            membership[0, 0, 32 : 32 + count].copy_((-slots - 1).to(torch.int16))
            # Evaluate before and after accepted-tail writeback to expose stale remote KV.
            for phase in ("before_accept", "after_accept"):
                query = torch.full((1, HEADS, WIDTH), 1 / 32, dtype=torch.bfloat16, device="npu")
                for layer, name in enumerate(names):
                    for tensor in local[layer]:
                        tensor.view(torch.uint8).fill_(0xA5)
                    ready = backend.gather(name, plan, membership, *local[layer], PAGE)
                    resident_indices, resident_table = resident_plan_inputs(topk, ready, table_local, CONTROL)
                    output = attention(query, query_rope, local[layer], resident_indices, resident_table, STRIDE)
                    backend.check_step()
                    # Byte-exact payload and whole logical-window guards.
                    for actual, expected_plane in zip(local[layer], gold[layer]):
                        if not actual.numel():
                            continue
                        token_bytes = actual.shape[-1] * actual.element_size()
                        expected = np.full((STRIDE, token_bytes), 0xA5, dtype=np.uint8)
                        expected[slots.numpy()] = expected_plane.contiguous().view(torch.uint8)[physical].numpy()
                        assert np.array_equal(
                            actual.view(torch.uint8).cpu().numpy().reshape(STRIDE, token_bytes), expected
                        )
                    indices = torch.full((1, 1, TOPK), -1, dtype=torch.int32, device="npu")
                    indices[0, 0, :count].copy_(physical.to(torch.int32))
                    baseline = attention(
                        query,
                        query_rope,
                        [p.to("npu") for p in gold[layer]],
                        indices,
                        torch.arange(TOKENS // PAGE, dtype=torch.int32, device="npu")[None],
                        TOKENS,
                    )
                    torch.testing.assert_close(output, baseline, atol=0.002, rtol=0.008)
                    key, rope = unpack(gold[layer], packed)
                    if count:
                        logits = (
                            query.cpu().float()[0] @ key[physical].T + query_rope.cpu().float()[0] @ rope[physical].T
                        ) * (WIDTH + ROPE_WIDTH) ** -0.5
                        reference = logits.softmax(-1) @ key[physical]
                    else:
                        reference = torch.zeros((HEADS, WIDTH))
                    actual = output.cpu().float().reshape(HEADS, WIDTH)
                    torch.testing.assert_close(actual, reference, atol=0.002, rtol=0.008)
                    max_cpu_error = max(max_cpu_error, float((actual - reference).abs().max()))
                    query = (output.reshape(1, HEADS, WIDTH) + 1 / 64).to(torch.bfloat16)
                if phase == "after_accept":
                    continue
                # Historical prefix GET + new last token -> accepted full-page PUT.
                meta = SimpleNamespace(
                    req_ids_tensor=torch.tensor(pools, dtype=torch.int32, device="npu"),
                    seq_lens=torch.tensor([2 * PAGE], dtype=torch.int32, device="npu"),
                    cum_query_lens=torch.tensor([1], dtype=torch.int32, device="npu"),
                    block_table=table,
                    num_decodes=1,
                )
                target_page = int(permutation[1])
                for layer, name in enumerate(names):
                    backend.prepare_native_tail_pages(name, meta, owner)
                    backend.check_step()
                    newest = payload(packed, 1, 111 + step * 3 + layer)
                    for plane, (cache, source) in enumerate(zip(local[layer], newest)):
                        if not cache.numel():
                            continue
                        flat = cache.reshape(STRIDE, -1)
                        historical = gold[layer][plane][target_page * PAGE : target_page * PAGE + PAGE - 1]
                        assert torch.equal(
                            flat[STRIDE - PAGE : STRIDE - 1].view(torch.uint8).cpu(), historical.view(torch.uint8)
                        )
                        flat[STRIDE - 1 :].view(torch.uint8).copy_(source.view(torch.uint8).to("npu"))
                        owner.tail_valid[plane, layer, 0, 1].fill_(1)
                        owner.tail_dirty[plane, layer, 0, 1] = 1
                        owner.tail_tags[plane, layer, 0, 1] = 1
                        gold[layer][plane][target_page * PAGE + PAGE - 1 :].view(torch.uint8)[:1].copy_(
                            source.view(torch.uint8)
                        )
                owner.tail_confirmed.fill_(2 * PAGE - 1)
                backend.writeback_completed_blocks(
                    owner.tail_tags,
                    owner.tail_valid,
                    owner.tail_dirty,
                    owner.tail_request_pools,
                    owner.tail_host_blocks,
                    owner.tail_confirmed,
                    torch.tensor([[42]], dtype=torch.int64, device="npu"),
                    1,
                    PAGE,
                )
                backend.check_step()
                assert not bool(owner.tail_dirty.cpu().any())
                crc()
                assert bool((parent[:64].view(torch.uint8).cpu() == 0xA5).all())
                assert bool((parent[-64:].view(torch.uint8).cpu() == 0xA5).all())
            assert backend.primitive.registration_stats == stats
            emit(event="decode_chain_step", packed=packed, step=step, selected_tokens=count, status="PASS")
        emit(
            event="decode_chain",
            packed=packed,
            layers=LAYERS,
            steps=8,
            attention_calls=32,
            max_cpu_attention_error=max_cpu_error,
            registration=stats,
            status="PASS",
            current_kv_put=True,
            historical_tail_get=True,
            accepted_tail_put=True,
            changing_page_mapping=True,
            local_sfa_parity=True,
            independent_cpu_oracle=True,
            remote_full_crc=True,
            scope="synthetic_two_layer_eager_KV_attention_chain",
        )
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--aivs", type=int, default=8)
    parser.add_argument("--server", default="192.168.0.214")
    parser.add_argument("--port", type=int, default=29765)
    args = parser.parse_args()
    torch.npu.set_device(0)
    if not enable_custom_op():
        raise RuntimeError("The installed A5 custom SFA operators are required for this test")
    peer = Peer(args)
    try:
        for packed in (False, True):
            run_layout(args, peer, packed)
    finally:
        peer.close()


if __name__ == "__main__":
    main()
