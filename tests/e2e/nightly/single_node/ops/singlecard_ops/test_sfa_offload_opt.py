# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A3 SfaOffloadOpt consumes actual fused Lookup plans, including dynamic pools."""

import socket

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import enable_custom_op

PAGE = 128
TOPK = 2048
SLOTS = 10240
STRIDE = SLOTS + 3 * PAGE
RECORD = 656


@pytest.fixture(scope="module")
def mapped_host_pool():
    if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "sfa_offload_opt"):
        pytest.skip("Build SfaOffloadOpt and its Torch binding first")
    offload = pytest.importorskip("memfabric_hybrid").offload
    torch.npu.set_device(0)
    config = offload.OffloadConfig()
    config.device_id, config.rank_id, config.world_size = 0, 0, 1
    config.scene = offload.Scene.SHARED
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        config.store_url = f"tcp://127.0.0.1:{listener.getsockname()[1]}"
    config.reserve_size = config.alloc_size = 128 * 1024 * 1024
    assert offload.initialize(config) == 0
    yield offload
    torch.npu.synchronize()
    offload.uninitialize()


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("touch_host_boundary", [False, True])
@pytest.mark.parametrize("query_counts", [(1,), (4,), (1, 4), (4, 4, 4, 4)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("graph_mode", [False, True])
def test_fused_lookup_attention_and_host_commit(
    mapped_host_pool, query_counts, dtype, graph_mode, touch_host_boundary, compact
):
    torch.manual_seed(8192)
    batch, rows = len(query_counts), sum(query_counts)
    options = {"dtype": torch.int32, "device": "npu"}
    index = torch.full((batch, 131072), -1, **options)
    reverse = torch.full((batch, SLOTS), -1, **options)
    reverse[:, 8192:] = -2
    free = torch.arange(8192, SLOTS, **options).repeat(batch, 1)
    heads = torch.zeros((batch, 16), **options)
    heads[:, 3] = TOPK
    ids = torch.arange(batch, 0, -1, dtype=torch.int64, device="npu")
    cumulative = torch.tensor(query_counts, **options).cumsum(0).int()
    token_to_req = torch.repeat_interleave(torch.arange(batch), torch.tensor(query_counts)).int().npu()
    prefix = 4096 + (PAGE if touch_host_boundary else 0)
    pages = prefix // PAGE + 1
    lengths = torch.tensor([prefix + count for count in query_counts], **options)
    table = torch.arange(batch * pages, **options).view(batch, pages).flip(0).contiguous()
    if touch_host_boundary:
        # Put the last historical token on the final allocated physical row.
        # The current-token page remains valid and distinct for Host commit.
        table[:, -2:] = table[:, -2:].flip(1)
    topk = torch.randint(prefix, (rows, TOPK), **options)
    if touch_host_boundary:
        topk[:, 0] = prefix - 1
    if batch == 4:
        topk[-1].fill_(-1)
    query = torch.randn((rows, 16, 576), dtype=dtype, device="npu") * 0.1
    host = mapped_host_pool.empty([batch * pages, PAGE, RECORD], dtype=torch.int8)
    host[:, :, :512].copy_(torch.randint(-60, 60, (batch * pages, PAGE, 512), dtype=torch.int8))
    host[:, :, 512:640].copy_((torch.randn(batch * pages, PAGE, 64).to(dtype) * 0.1).view(torch.int8))
    host[:, :, 640:].copy_(torch.full((batch * pages, PAGE, 4), 0.01).view(torch.int8))
    saved_host = host.clone()
    cache_stride = 16768 if compact else STRIDE
    hot = host[0, 0].npu().repeat(batch * cache_stride, 1).view(-1, PAGE, RECORD)
    graph = None
    try:
        # Second transaction sees hits populated by the first one. The negative
        # pool order and unequal query counts prohibit tokenRow/MTP inference.
        for step in range(3):
            if step == 2:
                topk[:, ::2] = torch.randint(prefix, (rows, TOPK // 2), **options)
                if batch == 4:
                    topk[-1].fill_(-1)
            outputs = torch.ops._C_ascend.dsa_lookup_update(
                index, reverse, free, heads, ids, cumulative, topk, lengths, token_to_req, table, PAGE, 0, True
            )
            mapped, _, membership, attention_topk, query_table, info, host_table, _ = outputs
            torch.npu.synchronize()
            if compact:
                membership = membership.reshape(rows, -1)
                membership = torch.cat((membership[:, :32], membership[:, 14336:]), dim=-1).contiguous()
                # Exercise turbo's larger pool with high miss/hit slots; Lookup
                # state stays unchanged and the consumer maps all slots equally.
                routes = membership[:, 32:2080]
                routes.copy_(torch.where(routes > 0, routes + 4096, torch.where(routes < 0, routes - 4096, routes)))
                membership[:, 2083] = 32
                membership[:, 2086] = cache_stride
                membership[:, 2094] += 4096
                query_table = (
                    membership[:, 2084].int().view(rows, 1) * (cache_stride // PAGE)
                    + torch.arange(cache_stride // PAGE, **options).view(1, -1)
                ).contiguous()
            initial_hot = hot.clone()
            args = dict(
                query=query,
                kv_cache=hot,
                host_kv_cache=host,
                topk_indices=attention_topk,
                membership=membership,
                block_table=query_table,
                block_status=torch.zeros((rows, 1, TOPK + 16), **options),
                host_block_table=host_table,
                actual_seq_lengths_query=info[6],
                actual_seq_lengths_kv=info[4],
                stable_prefix_lens=info[3],
                scale_value=576**-0.5,
                resident_indices=mapped.unsqueeze(1),
                resident_seq_lengths=torch.full((rows,), cache_stride, **options),
                membership_control_offset=2080 if compact else 16384,
                output_tokens=rows + 2,
            )
            host.copy_(saved_host)
            expected = torch.ops._C_ascend.sfa_offload(**args)
            torch.npu.synchronize()
            expected_host, expected_hot = host.clone(), hot.clone()
            host.copy_(saved_host)
            hot.copy_(initial_hot)
            if graph_mode:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    actual = torch.ops._C_ascend.sfa_offload_opt(**args)
                for _ in range(3):
                    graph.replay()
            else:
                actual = torch.ops._C_ascend.sfa_offload_opt(**args)
            torch.npu.synchronize()
            torch.testing.assert_close(actual.float(), expected.float(), rtol=0.01, atol=1e-3)
            if batch == 4:
                assert torch.count_nonzero(actual[rows - 1]) == 0
            assert torch.isfinite(actual).all()
            assert torch.count_nonzero(actual[rows:]) == 0
            torch.testing.assert_close(host, expected_host, rtol=0, atol=0)
            torch.testing.assert_close(hot, expected_hot, rtol=0, atol=0)
            if graph is not None:
                graph.reset()
                graph = None
    finally:
        if graph is not None:
            graph.reset()


@pytest.mark.parametrize("control", [2080, 16384])
def test_opt_meta_shape_and_layout_rejection(control):
    if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "sfa_offload_opt"):
        pytest.skip("Build the SfaOffloadOpt binding first")
    args = dict(
        query=torch.empty((4, 16, 576), dtype=torch.bfloat16, device="meta"),
        kv_cache=torch.empty((STRIDE // PAGE, PAGE, RECORD), dtype=torch.int8, device="meta"),
        host_kv_cache=torch.empty((33, PAGE, RECORD), dtype=torch.int8, device="meta"),
        topk_indices=torch.empty((4, TOPK), dtype=torch.int32, device="meta"),
        membership=torch.empty((4, 1, control + 16), dtype=torch.int16, device="meta"),
        block_table=torch.empty((4, STRIDE // PAGE), dtype=torch.int32, device="meta"),
        block_status=torch.empty((4, 1, TOPK + 16), dtype=torch.int32, device="meta"),
        host_block_table=torch.empty((4, 33), dtype=torch.int32, device="meta"),
        actual_seq_lengths_query=torch.empty(4, dtype=torch.int32, device="meta"),
        actual_seq_lengths_kv=torch.empty(4, dtype=torch.int32, device="meta"),
        stable_prefix_lens=torch.empty(4, dtype=torch.int32, device="meta"),
        scale_value=576**-0.5,
        output_tokens=16,
        membership_control_offset=control,
    )
    output = torch.ops._C_ascend.sfa_offload_opt(**args)
    assert output.shape == (16, 16, 512)
    assert output.dtype == torch.bfloat16
    assert output.device.type == "meta"
    with pytest.raises(RuntimeError, match="cover query rows"):
        torch.ops._C_ascend.sfa_offload_opt(**(args | {"output_tokens": 2}))
    with pytest.raises(RuntimeError, match="656B"):
        torch.ops._C_ascend.sfa_offload_opt(
            **(args | {"kv_cache": torch.empty((83, PAGE, 672), dtype=torch.int8, device="meta")})
        )


@pytest.mark.parametrize("graph_mode", [False, True])
def test_fused_lookup_one_million_index_space(graph_mode):
    """Tokens beyond 128K must update their own entries, including graph replay."""
    if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "dsa_lookup_update"):
        pytest.skip("Build DsaLookupUpdate and its Torch binding first")
    torch.npu.set_device(0)
    options = {"dtype": torch.int32, "device": "npu"}
    capacity = 1024 * 1024
    index = torch.full((1, capacity), -1, **options)
    reverse = torch.full((1, SLOTS), -1, **options)
    reverse[:, 8192:] = -2
    free = torch.arange(8192, SLOTS, **options).unsqueeze(0)
    heads = torch.zeros((1, 16), **options)
    heads[:, 3] = TOPK
    selected = torch.tensor([131071, 131072, 524288, capacity - 257], **options)
    topk = selected.repeat(TOPK // selected.numel()).unsqueeze(0)
    ids = torch.ones(1, dtype=torch.int64, device="npu")
    cumulative = torch.ones(1, **options)
    lengths = torch.full((1,), capacity - PAGE + 1, **options)
    token_to_req = torch.zeros(1, **options)
    table = torch.arange(capacity // PAGE, **options).unsqueeze(0)
    graph = None
    try:

        def lookup():
            return torch.ops._C_ascend.dsa_lookup_update(
                index, reverse, free, heads, ids, cumulative, topk, lengths, token_to_req, table, PAGE, 0, False
            )

        if graph_mode:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                outputs = lookup()
            graph.replay()
        else:
            outputs = lookup()
        torch.npu.synchronize()
        assert outputs[0].shape == topk.shape
        slots = index[0, selected.long()].cpu().long()
        assert (slots >= 8192).all() and (slots < SLOTS).all()
        assert slots.unique().numel() == selected.numel()
        torch.testing.assert_close(reverse.cpu()[0, slots], selected.cpu(), rtol=0, atol=0)
        previous = slots.clone()
        if graph_mode:
            graph.replay()
        else:
            lookup()
        torch.npu.synchronize()
        torch.testing.assert_close(index[0, selected.long()].cpu().long(), previous, rtol=0, atol=0)
    finally:
        if graph is not None:
            graph.reset()
