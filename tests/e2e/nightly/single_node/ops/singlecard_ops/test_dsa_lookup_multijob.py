# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Dynamic regression for miss-slot collisions in successive Lookup VF jobs."""

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")

from vllm_ascend.utils import enable_custom_op  # noqa: E402

TOPK = 2048
HALF_TOPK = TOPK // 2
QUERY_ROWS = 4
RESIDENT_SLOTS = 8192
INDEX_WIDTH = 81920
PREFIX_TOKENS = 65536
BLOCK_SIZE = 128
COMPACT_BODY_OFFSET = 32
FREE_HEAD_STRIDE = 16


@pytest.mark.parametrize("batch", [8, 12])
@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("async_maintain", [False, True])
def test_dynamic_lookup_multijob_misses(batch, graph_mode, async_maintain):
    # A5 replay fixtures can preload the matching extension before enabling
    # the general custom-op capability. Never substitute an installed binding.
    required = ("dsa_lookup_prepare_plan", "dsa_maintain")
    if not all(hasattr(torch.ops._C_ascend, name) for name in required):
        if not enable_custom_op():
            pytest.skip("custom ops are unavailable")
    if not all(hasattr(torch.ops._C_ascend, name) for name in required):
        pytest.skip("Lookup/Maintain operators are unavailable")
    torch.npu.set_device(0)
    rows = batch * QUERY_ROWS
    slots = RESIDENT_SLOTS + QUERY_ROWS * TOPK
    stride = slots + 3 * BLOCK_SIZE
    options = {"dtype": torch.int32, "device": "npu"}
    index = torch.full((batch, INDEX_WIDTH), -1, **options)
    reverse = torch.full((batch, slots), -1, **options)
    initial_free = (
        torch.arange(QUERY_ROWS, **options)[:, None, None] * HALF_TOPK
        + torch.arange(2, **options)[None, :, None] * (slots // 2)
        + torch.arange(HALF_TOPK, **options)[None, None, :]
        + RESIDENT_SLOTS // 2
    ).flatten()
    free = initial_free.repeat(batch, 1)
    heads = torch.zeros((batch, QUERY_ROWS * 2 * FREE_HEAD_STRIDE), **options)
    state = (index, reverse, free, heads)
    queries = torch.zeros((rows, TOPK), **options)
    ids = torch.arange(1, batch + 1, dtype=torch.int64, device="npu").flip(0).contiguous()
    lengths = torch.full((batch,), PREFIX_TOKENS + QUERY_ROWS, **options)
    cumulative = torch.arange(1, batch + 1, **options) * QUERY_ROWS
    table = torch.arange(INDEX_WIDTH // BLOCK_SIZE, **options)[None].repeat(batch, 1)
    side_stream = torch.npu.Stream()
    ready, done = torch.npu.Event(), torch.npu.Event()

    def run():
        resident, membership, packed = torch.ops._C_ascend.dsa_lookup_prepare_plan(
            *state, queries, ids, lengths, cumulative, table, QUERY_ROWS - 1, stride, False, False, True, 0
        )
        offset = rows * TOPK
        pools = packed[offset : offset + rows]
        modes = packed[offset + rows * 5 : offset + rows * 6]

        def maintain():
            torch.ops._C_ascend.dsa_maintain(*state, pools, resident, modes, rows, 0, QUERY_ROWS - 1)

        if async_maintain:
            ready.record()
            with torch.npu.stream(side_stream):
                side_stream.wait_event(ready)
                maintain()
                done.record()
            torch.npu.current_stream().wait_event(done)
        else:
            maintain()
        return resident, membership, pools

    graph = None
    if graph_mode:
        initial = [tensor.clone() for tensor in state]
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = run()
        torch.npu.synchronize()
        for tensor, saved in zip(state, initial):
            tensor.copy_(saved)

    generator = torch.Generator().manual_seed(240025)
    previous = None
    try:
        for step in range(16):
            if step % 2 == 0:
                logical = torch.randint(PREFIX_TOKENS, (rows, TOPK), generator=generator, dtype=torch.int32)
            else:
                logical = previous.clone()
                logical[:, ::2] = torch.randint(
                    PREFIX_TOKENS, (rows, HALF_TOPK), generator=generator, dtype=torch.int32
                )
            previous = logical
            queries.copy_(logical)
            if graph is None:
                output = run()
            else:
                graph.replay()
            torch.npu.synchronize()
            resident, membership, pools = [tensor.cpu() for tensor in output]
            encoded = membership.view(rows, -1)[:, COMPACT_BODY_OFFSET : COMPACT_BODY_OFFSET + TOPK].int()
            torch.testing.assert_close(pools, (ids.cpu().int() - 1).repeat_interleave(QUERY_ROWS), rtol=0, atol=0)
            routed = encoded != 0
            torch.testing.assert_close(encoded.abs()[routed] - 1, resident[routed], rtol=0, atol=0)
            for pool in range(batch):
                allocated = (-encoded[pools == pool][encoded[pools == pool] < 0] - 1).long()
                assert allocated.unique().numel() == allocated.numel(), (
                    f"step={step}, pool={pool}: different misses share a resident slot"
                )
                assert bool(((allocated >= 0) & (allocated < slots)).all())
    finally:
        if graph is not None:
            graph.reset()


@pytest.mark.parametrize("graph_mode", [False, True])
def test_dsa_maintain_update_only_preserves_free_lists(graph_mode):
    if not hasattr(torch.ops._C_ascend, "dsa_maintain"):
        if not enable_custom_op():
            pytest.skip("custom ops are unavailable")
    torch.npu.set_device(0)
    options = {"dtype": torch.int32, "device": "npu"}
    slots = RESIDENT_SLOTS + QUERY_ROWS * TOPK
    index = torch.full((1, INDEX_WIDTH), -1, **options)
    reverse = torch.full((1, slots), -1, **options)
    free = (
        torch.arange(QUERY_ROWS, **options)[:, None, None] * HALF_TOPK
        + torch.arange(2, **options)[None, :, None] * (slots // 2)
        + torch.arange(HALF_TOPK, **options)[None, None, :]
        + RESIDENT_SLOTS // 2
    ).flatten()[None]
    heads = torch.zeros((1, QUERY_ROWS * 2 * FREE_HEAD_STRIDE), **options)
    allocated_slot, token = RESIDENT_SLOTS // 2, 123
    reverse[0, allocated_slot] = token
    heads[0, 0] = 1
    pools = torch.zeros(QUERY_ROWS, **options)
    resident = torch.full((QUERY_ROWS, TOPK), -1, **options)
    resident[0, 0] = allocated_slot
    modes = torch.zeros(QUERY_ROWS, **options)
    modes[0] = 3  # Metadata-only consumer: payload ownership stays with SFA.
    saved_free, saved_heads = free.clone(), heads.clone()

    def commit():
        torch.ops._C_ascend.dsa_maintain(
            index, reverse, free, heads, pools, resident, modes, QUERY_ROWS, 0, QUERY_ROWS - 1, True
        )

    graph = None
    try:
        if graph_mode:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                commit()
            for _ in range(3):
                graph.replay()
        else:
            commit()
        torch.npu.synchronize()
        assert int(index[0, token].cpu()) == allocated_slot
        assert int(reverse[0, allocated_slot].cpu()) == token
        torch.testing.assert_close(free, saved_free, rtol=0, atol=0)
        torch.testing.assert_close(heads, saved_heads, rtol=0, atol=0)
    finally:
        if graph is not None:
            graph.reset()
