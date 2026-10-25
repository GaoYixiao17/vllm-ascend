from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import DsaAttentionInputs  # noqa: E402
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_prefetch import DsaIndexSharePrefetch  # noqa: E402
from vllm_ascend.utils import enable_custom_op  # noqa: E402

ROWS = 4
TOPK = 8
CAPACITY = 16
MAX_TOKEN = 64
THREADS = 1
MEMBERSHIP_CONTROL_OFFSET = 16384
MEMBERSHIP_STORAGE_SIZE = 16400
EXTERNAL_PLAN_READY_MARKER = 0x5A45
DIRECT_SELECTION_LAYOUT_MARKER = 0x5A44
PAIRED_SELECTION_COPY_MARKER = 0x5A56


def _load_sparse_kv_ops():
    if not enable_custom_op():
        pytest.skip("custom ops are unavailable")

    required = {
        "sparse_kv_warmup_lru_resident_threads",
        "sparse_kv_lru_resident_compact",
        "sparse_kv_lru_resident_compact_with_plan_stable_rows",
        "sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows",
        "sparse_kv_compute_lru_resident_addrs",
        "sparse_kv_restore_bfloat16_tensor",
        "sparse_kv_restore_int16_tensor",
    }
    missing = [name for name in required if not hasattr(torch.ops._C_ascend, name)]
    if missing:
        pytest.skip(f"sparse KV ops are unavailable: {missing}")
    return torch.ops._C_ascend


@pytest.fixture(scope="module")
def sparse_kv_ops():
    return _load_sparse_kv_ops()


class PlannerState:
    def __init__(self):
        self.req_ids = torch.empty(ROWS, dtype=torch.int64)
        self.last_req_ids = torch.full((ROWS,), -1, dtype=torch.int64)
        self.topk = torch.empty((ROWS, TOPK), dtype=torch.int32)
        self.stable_prefix_lens = torch.empty(ROWS, dtype=torch.int32)
        self.visible_seq_lens = torch.empty(ROWS, dtype=torch.int32)
        self.slot_to_token = torch.full((ROWS, CAPACITY), -1, dtype=torch.int32)
        self.lru_slots = torch.arange(CAPACITY, dtype=torch.int32).repeat(ROWS, 1)
        self.current_slots = torch.empty((ROWS, TOPK), dtype=torch.int32)
        self.miss_count = torch.empty(ROWS, dtype=torch.int32)
        self.miss_tokens = torch.empty((ROWS, TOPK), dtype=torch.int32)
        self.miss_slots = torch.empty((ROWS, TOPK), dtype=torch.int32)
        self.token_mark = torch.zeros((THREADS, MAX_TOKEN), dtype=torch.int32)
        self.token_pos = torch.full((THREADS, MAX_TOKEN), -1, dtype=torch.int32)
        self.slot_workspace = torch.empty((THREADS, CAPACITY * 3), dtype=torch.int32)
        self.miss_position = torch.empty((THREADS, TOPK), dtype=torch.int32)
        self.epochs = torch.zeros(THREADS, dtype=torch.int32)
        self.physical_rows = torch.empty(ROWS * 3, dtype=torch.int32)
        self.membership = torch.full((ROWS, MEMBERSHIP_STORAGE_SIZE), -1, dtype=torch.int16)
        control = self.membership[
            :,
            MEMBERSHIP_CONTROL_OFFSET : MEMBERSHIP_CONTROL_OFFSET + 8,
        ]
        control[:, 1] = EXTERNAL_PLAN_READY_MARKER
        control[:, 2] = TOPK
        control[:, 3] = MEMBERSHIP_CONTROL_OFFSET - TOPK
        control[:, 7] = PAIRED_SELECTION_COPY_MARKER

    @staticmethod
    def ptr(tensor):
        return tensor.data_ptr()

    def set_inputs(self, req_ids, topk, stable_prefix_lens, visible_seq_lens=None):
        num_rows = len(req_ids)
        if visible_seq_lens is None:
            visible_seq_lens = [MAX_TOKEN] * num_rows
        self.req_ids[:num_rows].copy_(torch.tensor(req_ids, dtype=torch.int64))
        self.topk[:num_rows].copy_(topk)
        self.stable_prefix_lens[:num_rows].copy_(torch.tensor(stable_prefix_lens, dtype=torch.int32))
        self.visible_seq_lens[:num_rows].copy_(torch.tensor(visible_seq_lens, dtype=torch.int32))

    def call(self, ops, req_ids, topk, stable_prefix_lens, visible_seq_lens=None, enqueue=False):
        num_rows = len(req_ids)
        self.set_inputs(req_ids, topk, stable_prefix_lens, visible_seq_lens)
        planner = (
            ops.sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows
            if enqueue
            else ops.sparse_kv_lru_resident_compact_with_plan_stable_rows
        )
        plan = self.membership[:, MEMBERSHIP_CONTROL_OFFSET - TOPK :]
        planner(
            self.ptr(self.req_ids),
            self.ptr(self.last_req_ids),
            self.ptr(self.topk),
            self.ptr(self.stable_prefix_lens),
            self.ptr(self.slot_to_token),
            self.ptr(self.lru_slots),
            self.ptr(self.current_slots),
            self.ptr(self.miss_count),
            self.ptr(self.miss_tokens),
            self.ptr(self.miss_slots),
            self.ptr(self.token_mark),
            self.ptr(self.token_pos),
            self.ptr(self.slot_workspace),
            self.ptr(self.miss_position),
            self.ptr(self.epochs),
            self.ptr(self.physical_rows),
            ROWS,
            plan.data_ptr(),
            self.membership.stride(0),
            num_rows,
            TOPK,
            CAPACITY,
            MAX_TOKEN,
            THREADS,
            THREADS,
            self.ptr(self.visible_seq_lens),
        )

    @property
    def plan(self):
        return self.membership[
            :,
            MEMBERSHIP_CONTROL_OFFSET - TOPK : MEMBERSHIP_CONTROL_OFFSET + 8,
        ]


def test_sparse_kv_warmup_threads(sparse_kv_ops):
    assert sparse_kv_ops.sparse_kv_warmup_lru_resident_threads(1) == 1


def test_sparse_kv_restore_tensor_views(sparse_kv_ops):
    bf16 = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    int16 = torch.tensor([3, 4], dtype=torch.int16)

    bf16_view = sparse_kv_ops.sparse_kv_restore_bfloat16_tensor(bf16.data_ptr(), list(bf16.shape))
    int16_view = sparse_kv_ops.sparse_kv_restore_int16_tensor(int16.data_ptr(), list(int16.shape))

    assert bf16_view.data_ptr() == bf16.data_ptr()
    assert int16_view.data_ptr() == int16.data_ptr()
    assert bf16_view.dtype == torch.bfloat16
    assert int16_view.dtype == torch.int16


def test_sparse_kv_compute_lru_resident_addrs(sparse_kv_ops):
    miss_count = torch.tensor([2, 1], dtype=torch.int32)
    miss_tokens = torch.tensor([[1, 6, -1], [4, -1, -1]], dtype=torch.int32)
    miss_slots = torch.tensor([[0, 2, -1], [1, -1, -1]], dtype=torch.int32)
    block_table = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32)
    gvas_buffer = torch.full((12,), -1, dtype=torch.int64)
    addr_buffer = torch.full((12,), -1, dtype=torch.int64)
    size_buffer = torch.full((12,), -1, dtype=torch.int32)
    num_tokens_buffer = torch.zeros(1, dtype=torch.int32)

    num_tokens_to_load = sparse_kv_ops.sparse_kv_compute_lru_resident_addrs(
        miss_count,
        miss_tokens,
        miss_slots,
        block_table,
        4,
        8,
        12,
        1000,
        2000,
        3000,
        4000,
        4,
        2,
        gvas_buffer,
        addr_buffer,
        size_buffer,
        num_tokens_buffer,
    )

    assert num_tokens_to_load == 3
    assert num_tokens_buffer.item() == 6
    assert gvas_buffer[:6].tolist() == [1328, 1368, 1672, 2492, 2552, 3008]
    assert addr_buffer[:6].tolist() == [3000, 3016, 3040, 4000, 4024, 4060]
    assert size_buffer[:6].tolist() == [8, 8, 8, 12, 12, 12]


def test_stable_rows_suffix_invalidation_and_plan_encoding(sparse_kv_ops):
    state = PlannerState()
    first = torch.stack([torch.arange(0, TOPK), torch.arange(TOPK, TOPK * 2)]).to(torch.int32)

    state.call(sparse_kv_ops, [101, 202], first, [MAX_TOKEN, MAX_TOKEN])
    assert state.miss_count[:2].tolist() == [TOPK, TOPK]
    assert bool((state.plan[:2, :TOPK] < 0).all())
    assert state.plan[:2, TOPK + 4].tolist() == [0, 1]
    assert state.plan[:2, TOPK + 5].tolist() == [
        DIRECT_SELECTION_LAYOUT_MARKER,
        DIRECT_SELECTION_LAYOUT_MARKER,
    ]
    assert state.plan[:2, TOPK + 6].tolist() == [CAPACITY, CAPACITY]
    assert state.plan[:2, TOPK + 7].tolist() == [
        PAIRED_SELECTION_COPY_MARKER,
        PAIRED_SELECTION_COPY_MARKER,
    ]

    swapped = first.flip(0)
    state.call(sparse_kv_ops, [202, 101], swapped, [MAX_TOKEN, MAX_TOKEN])
    assert state.miss_count[:2].tolist() == [0, 0]
    assert bool((state.plan[:2, :TOPK] > 0).all())
    assert state.plan[:2, TOPK + 4].tolist() == [1, 0]
    assert state.plan[:2, TOPK + 7].tolist() == [
        PAIRED_SELECTION_COPY_MARKER,
        PAIRED_SELECTION_COPY_MARKER,
    ]

    state.call(sparse_kv_ops, [202, 101], swapped, [12, MAX_TOKEN])
    assert state.miss_count[:2].tolist() == [4, 0]
    assert bool((state.plan[0, :4] > 0).all())
    assert bool((state.plan[0, 4:TOPK] < 0).all())
    assert bool((state.plan[1, :TOPK] > 0).all())
    assert state.plan[:2, TOPK + 4].tolist() == [1, 0]


def test_mtp_future_tokens_are_not_encoded_before_visible(sparse_kv_ops):
    state = PlannerState()
    topk = torch.arange(8, 16, dtype=torch.int32).repeat(ROWS, 1)
    visible_seq_lens = [9, 10, 11, 12]

    state.call(
        sparse_kv_ops,
        [101] * ROWS,
        topk,
        [8] * ROWS,
        visible_seq_lens,
    )

    assert state.miss_count[:ROWS].tolist() == [1, 2, 3, 4]
    for row, visible_seq_len in enumerate(visible_seq_lens):
        visible_count = visible_seq_len - 8
        assert bool((state.plan[row, : visible_count - 1] < 0).all())
        assert state.plan[row, visible_count - 1] > 0
        assert bool((state.plan[row, visible_count:TOPK] == 0).all())
        assert state.physical_rows[ROWS * 2 + row] == (row * CAPACITY + state.plan[row, visible_count - 1] - 1)


def test_missing_current_token_uses_reserved_row_sentinel(sparse_kv_ops):
    state = PlannerState()
    topk = torch.arange(TOPK, dtype=torch.int32).repeat(ROWS, 1)

    state.call(
        sparse_kv_ops,
        [101] * ROWS,
        topk,
        [8] * ROWS,
        [12] * ROWS,
    )

    assert state.physical_rows[ROWS * 2 : ROWS * 3].tolist() == [row * CAPACITY + CAPACITY - 1 for row in range(ROWS)]


def test_enqueued_planner_callback_owns_payload_until_stream_completion(sparse_kv_ops):
    if not torch_npu.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    state = PlannerState()
    topk = torch.arange(TOPK, dtype=torch.int32).view(1, TOPK)
    state.call(
        sparse_kv_ops,
        [101],
        topk,
        [MAX_TOKEN],
        enqueue=True,
    )
    torch_npu.npu.synchronize()
    assert state.miss_count[0].item() == TOPK
    assert bool((state.plan[0, :TOPK] < 0).all())


def test_enqueued_planner_callback_survives_graph_replays(sparse_kv_ops):
    if not torch_npu.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")

    states = [PlannerState(), PlannerState()]
    first = torch.arange(TOPK, dtype=torch.int32).view(1, TOPK)
    for state in states:
        state.set_inputs([101], first, [MAX_TOKEN])
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            for state in states:
                state.call(
                    sparse_kv_ops,
                    [101],
                    first,
                    [MAX_TOKEN],
                    enqueue=True,
                )
        torch_npu.npu.synchronize()

        graph.replay()
        torch_npu.npu.synchronize()
        for state in states:
            assert state.miss_count[0].item() == TOPK
            assert bool((state.plan[0, :TOPK] < 0).all())

        for state in states:
            state.set_inputs([101], first.flip(1), [MAX_TOKEN])
        graph.replay()
        torch_npu.npu.synchronize()
        for state in states:
            assert state.miss_count[0].item() == 0
            assert bool((state.plan[0, :TOPK] > 0).all())

        for state in states:
            state.set_inputs([202], first, [MAX_TOKEN])
        graph.replay()
        torch_npu.npu.synchronize()
        for state in states:
            assert state.miss_count[0].item() == TOPK
            assert bool((state.plan[0, :TOPK] < 0).all())
    finally:
        graph.reset()
        torch_npu.npu.synchronize()


@pytest.fixture(scope="module")
def indexshare_host_pool():
    if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "dsa_kv_gather"):
        pytest.skip("IndexShare Gather custom op is unavailable")
    offload = pytest.importorskip("memfabric_hybrid").offload
    torch.npu.set_device(0)
    config = offload.OffloadConfig()
    config.device_id = 0
    config.rank_id = 0
    config.world_size = 1
    config.scene = offload.Scene.LOCAL
    config.reserve_size = config.alloc_size = 128 * 1024 * 1024
    assert offload.initialize(config) == 0
    return offload


@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("control", [2080, 16384])
def test_indexshare_prefetch_payload_and_changed_input_graph(dtype, control, indexshare_host_pool):
    page, rows, topk_width = 128, 3, 2048
    width, rope_width = (656, 0) if dtype == torch.int8 else (512, 64)
    host_k = indexshare_host_pool.empty((2, page, width), dtype=dtype)
    host_v = (
        indexshare_host_pool.empty((2, page, rope_width), dtype=dtype)
        if rope_width
        else torch.empty((2, page, 0), dtype=dtype)
    )
    host_k.copy_(torch.arange(host_k.numel()).reshape(host_k.shape).remainder(31).to(dtype))
    host_v.fill_(7)
    hot_k = torch.full((2, page, width), -3, dtype=dtype, device="npu")
    hot_v = torch.full((2, page, rope_width), -3, dtype=dtype, device="npu")
    topk = torch.full((rows, topk_width), -1, dtype=torch.int32, device="npu")
    topk[:, :8] = torch.tensor([[4, 4, 7, 99, 101, -1, 0, 2], [5, 6, 9, 79, 85, -1, 0, 2], [-1] * 8]).npu()
    member = torch.zeros((rows, 1, control + 16), dtype=torch.int16, device="npu")
    member[:, 0, control - topk_width : control - topk_width + 8] = torch.tensor(
        [[-1, -1, -3, 4, -4, 0, 5, 0], [-1, -2, -3, 4, -4, 0, 5, 0], [0] * 8], dtype=torch.int16, device="npu"
    )
    historical_ranks = [0, 1, 2, 16, 255, 2047]
    for rank in historical_ranks[3:]:
        topk[:2, rank] = topk[:2, 2]
        member[:2, 0, control - topk_width + rank] = -3
    member[:, 0, control + 4] = torch.tensor([0, 1, 0], device="npu")
    member[:, 0, control + 6] = page
    table = torch.tensor([[1], [0], [0]], dtype=torch.int32, device="npu")
    prefix = torch.tensor([100, 80, 0], dtype=torch.int32, device="npu")
    original = member.clone()
    ready = torch.empty_like(member)
    stream = torch.npu.Stream()

    def run():
        stream.wait_event(torch.npu.current_stream().record_event())
        with torch.npu.stream(stream):
            torch.ops._C_ascend.dsa_kv_gather(
                topk, member, prefix, table, hot_k, hot_v, host_k, host_v, ready, page, control, 32
            )
            event = stream.record_event()
        torch.npu.current_stream().wait_event(event)

    def check():
        expected = original.cpu()
        body = expected[:, 0, control - topk_width : control]
        body[:2, historical_ranks] *= -1
        expected[:, 0, control + 7] = 0x5A52
        torch.testing.assert_close(ready.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(member, original, rtol=0, atol=0)
        for row, slot, rank in [(0, 0, 0), (0, 2, 2), (1, 0, 0), (1, 1, 1), (1, 2, 2)]:
            token, physical_page = int(topk.cpu()[row, rank]), int(table.cpu()[row, 0])
            torch.testing.assert_close(hot_k[row, slot].cpu(), host_k[physical_page, token], rtol=0, atol=0)
            if rope_width:
                torch.testing.assert_close(hot_v[row, slot].cpu(), host_v[physical_page, token], rtol=0, atol=0)
        assert (hot_k[:, 3:] == -3).all()  # hit, tail, fallback and padding have no destination.

    run()
    check()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    for iteration in range(4):
        host_k.fill_(iteration)
        host_v.fill_(iteration + 1)
        topk[:2, historical_ranks] += 1
        table[:2] = 1 - table[:2]
        hot_k.fill_(-3)
        hot_v.fill_(-3)
        graph.replay()
        check()
    topk[:, historical_ranks] = torch.iinfo(torch.int32).max
    hot_k.fill_(-3)
    hot_v.fill_(-3)
    graph.replay()
    expected = original.cpu()
    expected[:, 0, control + 7] = 0x5A52
    torch.testing.assert_close(ready.cpu(), expected, rtol=0, atol=0)
    assert (hot_k == -3).all()
    assert (hot_v == -3).all()
    graph.reset()
    torch.npu.synchronize()


@pytest.mark.parametrize("query_rows", [1, 2, 3, 4])
@pytest.mark.parametrize("resident_per_half", [0, 256, 920, 1024])
@pytest.mark.parametrize("invalid_history", [False, True])
def test_prediction_pending_slots_reconcile_across_graph_replays(query_rows, resident_per_half, invalid_history):
    """Cover capacity reclaim and deferred pending cleanup across Graph replays."""
    if not enable_custom_op() or not all(
        hasattr(torch.ops._C_ascend, name) for name in ("dsa_lookup_prepare_plan", "dsa_maintain")
    ):
        pytest.skip("NPU DSA Lookup/Maintain operators are unavailable")

    torch.npu.set_device(0)
    topk_width = 2048
    index_width = 128 * 1024
    resident_capacity = 8 * 1024
    slot_count = resident_capacity + query_rows * topk_width
    free_head_segment = 16
    free_head_stride = query_rows * 2 * free_head_segment
    half_width = topk_width // 2
    token_mask = (1 << 30) - 1
    device = torch.device("npu:0")

    index = torch.full((1, index_width), -1, dtype=torch.int32, device=device)
    reverse = torch.full((1, slot_count), -1, dtype=torch.int32, device=device)
    free_slots = (
        (
            torch.arange(query_rows, dtype=torch.int32, device=device)[:, None, None] * half_width
            + torch.arange(2, dtype=torch.int32, device=device)[None, :, None] * (slot_count // 2)
            + torch.arange(half_width, dtype=torch.int32, device=device)[None, None, :]
            + resident_capacity // 2
        )
        .flatten()
        .unsqueeze(0)
    )
    initial_free_slots = free_slots.clone()
    free_head = torch.zeros((1, free_head_stride), dtype=torch.int32, device=device)
    predicted = torch.arange(query_rows * topk_width, dtype=torch.int32, device=device).view(query_rows, topk_width)

    def make_prediction():
        candidates = torch.arange(query_rows * topk_width, dtype=torch.int32, device=device).view_as(predicted) + 20000
        for half in range(2):
            begin = half * half_width
            candidates[:, begin : begin + resident_per_half] = torch.arange(
                resident_per_half, dtype=torch.int32, device=device
            ) + half * (resident_capacity // 2)
        return candidates

    resident_tokens = torch.arange(resident_capacity, dtype=torch.int32, device=device)
    resident_slots = torch.cat(
        (resident_tokens[: resident_capacity // 2], resident_tokens[resident_capacity // 2 :] + query_rows * half_width)
    )
    index[:, :resident_capacity] = resident_slots
    reverse[:, resident_slots.long()] = resident_tokens
    predicted.copy_(make_prediction())
    exact = predicted.clone()
    request_ids = torch.ones(1, dtype=torch.int64, device=device)
    sequence_lengths = torch.full((1,), 65536, dtype=torch.int32, device=device)
    cumulative = torch.full((1,), query_rows, dtype=torch.int32, device=device)
    block_table = torch.zeros((1, 8), dtype=torch.int32, device=device)

    def lookup(topk, phase):
        return torch.ops._C_ascend.dsa_lookup_prepare_plan(
            index,
            reverse,
            free_slots,
            free_head,
            topk,
            request_ids,
            sequence_lengths,
            cumulative,
            block_table,
            query_rows - 1,
            slot_count + 128,
            False,
            False,
            True,
            phase,
        )

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        lookup(predicted, 1)
        formal = lookup(exact, 2)
        metadata_offset = query_rows * topk_width
        pools = formal[2][metadata_offset : metadata_offset + query_rows]
        mode_offset = metadata_offset + query_rows * 5
        modes = formal[2][mode_offset : mode_offset + query_rows]
        torch.ops._C_ascend.dsa_maintain(
            index, reverse, free_slots, free_head, pools, formal[0], modes, query_rows, 0, query_rows - 1
        )
    torch.npu.synchronize()

    for offset, swap_halves in ((5000, False), (20000, True), (0, False)):
        predicted.copy_(make_prediction())
        exact.copy_(predicted)
        for half in range(2):
            begin = half * half_width + resident_per_half
            end = (half + 1) * half_width
            exact[:, begin:end].add_(offset)
        if swap_halves:
            exact.copy_(exact.reshape(query_rows, 2, half_width).flip(1).reshape_as(exact))
        if invalid_history:
            exact[:, -4:] = torch.tensor([-1, -2, index_width, 65536], dtype=torch.int32, device=device)
        graph.replay()
        torch.npu.synchronize()
        resident_slots = formal[0]
        history = (exact >= 0) & (exact < 65536)
        assert bool(((resident_slots[history] >= 0) & (resident_slots[history] < slot_count)).all())
        assert not bool((index < -1).any())
        assert not bool((reverse < -1).any())
        reverse_tokens = reverse[0, resident_slots[history]] & token_mask
        torch.testing.assert_close(reverse_tokens, exact[history], rtol=0, atol=0)
        torch.testing.assert_close(index[0, exact[history]], resident_slots[history], rtol=0, atol=0)
    # Padded requests must never borrow pool zero or mutate its transactions.
    preserved = [value.clone() for value in (index, reverse, free_slots, free_head)]
    request_ids.zero_()
    graph.replay()
    torch.npu.synchronize()
    for value, expected in zip((index, reverse, free_slots, free_head), preserved):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    assert not bool(formal[1][:, 32 : 32 + topk_width].any())

    # Reentry starts from fresh state while reusing the captured graph/buffers.
    index.fill_(-1)
    reverse.fill_(-1)
    free_slots.copy_(initial_free_slots)
    free_head.zero_()
    request_ids.fill_(1)
    predicted.add_(3000)
    exact.copy_(predicted)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(index[0, exact.flatten()], formal[0].flatten(), rtol=0, atol=0)
    assert not bool((index < -1).any())
    assert not bool((reverse < -1).any())
    graph.reset()
    torch.npu.synchronize()


@pytest.mark.parametrize("query_rows", [1, 4])
def test_prediction_reservations_invalidated_before_reconcile(query_rows):
    """An invalidated pending slot is empty capacity, not a lost reservation."""
    if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "dsa_lookup_prepare_plan"):
        pytest.skip("NPU DSA operators are unavailable")
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    topk_width, half_width, resident_capacity = 2048, 1024, 8192
    slot_count = resident_capacity + query_rows * topk_width
    index = torch.full((1, 128 * 1024), -1, dtype=torch.int32, device=device)
    reverse = torch.full((1, slot_count), -1, dtype=torch.int32, device=device)
    free_slots = (
        (
            torch.arange(query_rows, dtype=torch.int32, device=device)[:, None, None] * half_width
            + torch.arange(2, dtype=torch.int32, device=device)[None, :, None] * (slot_count // 2)
            + torch.arange(half_width, dtype=torch.int32, device=device)[None, None, :]
            + resident_capacity // 2
        )
        .flatten()
        .unsqueeze(0)
    )
    heads = torch.zeros((1, query_rows * 32), dtype=torch.int32, device=device)
    predicted = (
        torch.arange(query_rows * topk_width, dtype=torch.int32, device=device).view(query_rows, topk_width) + 20000
    )
    exact = predicted.remainder(4000)
    ids = torch.ones(1, dtype=torch.int64, device=device)
    prediction_lengths = torch.full((1,), 65536, dtype=torch.int32, device=device)
    exact_lengths = torch.full((1,), 4000 + query_rows, dtype=torch.int32, device=device)
    cumulative = torch.full((1,), query_rows, dtype=torch.int32, device=device)
    table = torch.zeros((1, 8), dtype=torch.int32, device=device)

    def lookup(topk, lengths, invalidate, phase):
        return torch.ops._C_ascend.dsa_lookup_prepare_plan(
            index,
            reverse,
            free_slots,
            heads,
            topk,
            ids,
            lengths,
            cumulative,
            table,
            query_rows - 1,
            slot_count + 128,
            invalidate,
            False,
            True,
            phase,
        )

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        lookup(predicted, prediction_lengths, False, 1)
        formal = lookup(exact, exact_lengths, True, 2)
        reverse_before_maintain = reverse.clone()
        offset = query_rows * topk_width
        pools = formal[2][offset : offset + query_rows]
        offset += query_rows * 5
        modes = formal[2][offset : offset + query_rows]
        torch.ops._C_ascend.dsa_maintain(
            index, reverse, free_slots, heads, pools, formal[0], modes, query_rows, 0, query_rows - 1
        )
    for _ in range(3):
        graph.replay()
        torch.npu.synchronize()
        slots = formal[0]
        assert bool(((slots >= 0) & (slots < slot_count)).all())
        assert not bool((formal[1][:, 32 : 32 + topk_width] == 0).any())
        tokens = reverse_before_maintain[0, slots.flatten()] & ((1 << 30) - 1)
        torch.testing.assert_close(tokens, exact.flatten(), rtol=0, atol=0)
        assert bool((index[0, exact.flatten()] >= 0).all())
        assert not bool((index < -1).any())
        assert not bool((reverse < -1).any())
    graph.reset()
    torch.npu.synchronize()


@pytest.mark.parametrize("compact", [False, True])
def test_lookup_trailing_graph_padding_clears_previous_consumer_plan(compact):
    """An effective Q4 -> Q2 replay must not publish stale routes or Host writes."""
    if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "dsa_lookup_prepare_plan"):
        pytest.skip("NPU DSA operators are unavailable")
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    query_rows, topk_width, half_width, slot_count = 4, 2048, 1024, 16384
    index = torch.full((1, 128 * 1024), -1, dtype=torch.int32, device=device)
    reverse = torch.full((1, slot_count), -1, dtype=torch.int32, device=device)
    free_slots = (
        (
            torch.arange(query_rows, dtype=torch.int32, device=device)[:, None, None] * half_width
            + torch.arange(2, dtype=torch.int32, device=device)[None, :, None] * (slot_count // 2)
            + torch.arange(half_width, dtype=torch.int32, device=device)[None, None, :]
            + 4096
        )
        .flatten()
        .unsqueeze(0)
    )
    heads = torch.zeros((1, query_rows * 32), dtype=torch.int32, device=device)
    topk = torch.arange(query_rows * topk_width, dtype=torch.int32, device=device).view(query_rows, topk_width)
    ids = torch.ones(1, dtype=torch.int64, device=device)
    lengths = torch.full((1,), 65536, dtype=torch.int32, device=device)
    cumulative = torch.full((1,), query_rows, dtype=torch.int32, device=device)
    table = torch.ones((1, 8), dtype=torch.int32, device=device)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        formal = torch.ops._C_ascend.dsa_lookup_prepare_plan(
            index,
            reverse,
            free_slots,
            heads,
            topk,
            ids,
            lengths,
            cumulative,
            table,
            query_rows - 1,
            slot_count + 128,
            False,
            True,
            compact,
            0,
        )
        offset = query_rows * topk_width
        pools = formal[-1][offset : offset + query_rows]
        offset += query_rows * 5
        modes = formal[-1][offset : offset + query_rows]
        torch.ops._C_ascend.dsa_maintain(
            index, reverse, free_slots, heads, pools, formal[0], modes, query_rows, 0, query_rows - 1
        )
    graph.replay()
    torch.npu.synchronize()
    cumulative.fill_(2)
    topk.add_(10000)
    graph.replay()
    torch.npu.synchronize()
    membership = formal[1] if compact else formal[3]
    begin, control = (32, 2080) if compact else (14336, 16384)
    assert not bool(membership[2:, begin : begin + topk_width].any())
    assert not bool(membership[2:, control + 13].any())
    packed = formal[-1]
    offset = query_rows * (topk_width + 6)
    torch.testing.assert_close(
        packed[offset:].view(-1)[: query_rows * topk_width].view_as(topk)[2:],
        torch.full_like(topk[2:], -1),
        rtol=0,
        atol=0,
    )
    offset += query_rows * topk_width
    expected_sink = torch.tensor(
        [slot_count + query_rows + 2, slot_count + query_rows + 3], dtype=torch.int32, device=device
    )
    torch.testing.assert_close(packed[offset : offset + query_rows][2:], expected_sink, rtol=0, atol=0)
    offset += query_rows
    assert not bool(packed[offset : offset + query_rows][2:].any())  # lengths
    offset += query_rows
    assert not bool(packed[offset : offset + 2 * query_rows].view(query_rows, 2)[2:].any())  # request IDs
    offset += query_rows * 2
    common = packed[offset : offset + 3 * query_rows].view(3, query_rows)
    assert not bool(common[:2, 2:].any())  # prefix and visibility
    assert bool((common[2, 2:] == 2).all())  # zero query length in each padded row
    assert not bool(packed[offset + 3 * query_rows :].view(query_rows, -1)[2:].any())
    graph.reset()
    torch.npu.synchronize()


@pytest.mark.parametrize("query_rows", [1, 2, 3, 4])
@pytest.mark.parametrize("batch", [1, 12, 32])
def test_prediction_mtp_rows_probe_before_publishing_each_half(query_rows, batch):
    """Q3 requests must keep their snapshot even across flattened job iterations."""
    if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "dsa_lookup_prepare_plan"):
        pytest.skip("NPU DSA operators are unavailable")
    torch.npu.set_device(0)
    device, topk_width, half_width = "npu:0", 2048, 1024
    slots = 8192 + query_rows * topk_width
    half_slots = slots // 2
    rows = query_rows * batch
    index = torch.empty((batch, 131072), dtype=torch.int32, device=device)
    reverse = torch.empty((batch, slots), dtype=torch.int32, device=device)
    initial_free = (
        (
            torch.arange(query_rows)[:, None, None] * half_width
            + torch.arange(2)[None, :, None] * half_slots
            + torch.arange(half_width)[None, None, :]
            + 4096
        )
        .flatten()
        .int()
        .to(device)
        .expand(batch, -1)
        .clone()
    )
    free = torch.empty_like(initial_free)
    heads = torch.empty((batch, query_rows * 32), dtype=torch.int32, device=device)
    topk = torch.full((rows, topk_width), -1, dtype=torch.int32, device=device)
    ids = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    lengths = torch.full((batch,), 65536, dtype=torch.int32, device=device)
    cumulative = torch.arange(1, batch + 1, dtype=torch.int32, device=device) * query_rows
    table = torch.zeros((batch, 8), dtype=torch.int32, device=device)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        index.fill_(-1)
        reverse.fill_(-1)
        free.copy_(initial_free)
        heads.zero_()
        output = torch.ops._C_ascend.dsa_lookup_prepare_plan(
            index,
            reverse,
            free,
            heads,
            topk,
            ids,
            lengths,
            cumulative,
            table,
            query_rows - 1,
            slots + 128,
            False,
            False,
            True,
            1,
        )
    for offset in (0, 100):
        topk[:, :3].copy_(torch.tensor([10, 10, 20], dtype=torch.int32) + offset)
        topk[:, half_width : half_width + 3].copy_(torch.tensor([10, 30, 30], dtype=torch.int32) + offset)
        graph.replay()
        torch.npu.synchronize()
        actual = output[0].cpu().view(batch, query_rows, topk_width)
        expected_first = (
            4096
            + torch.arange(query_rows, dtype=torch.int32)[:, None] * half_width
            + torch.arange(3, dtype=torch.int32)
        )
        expected_second = expected_first.clone() + half_slots
        expected_second[:, 0] = 4096
        expected_second[:, 1:] -= 1
        torch.testing.assert_close(actual[:, :, :3], expected_first.expand(batch, -1, -1), rtol=0, atol=0)
        torch.testing.assert_close(
            actual[:, :, half_width : half_width + 3], expected_second.expand(batch, -1, -1), rtol=0, atol=0
        )
        expected_index = (torch.tensor([4096, 4098, half_slots + 4096], dtype=torch.int64) - (1 << 31)).int()
        torch.testing.assert_close(
            index[:, [10 + offset, 20 + offset, 30 + offset]].cpu(), expected_index.expand(batch, -1), rtol=0, atol=0
        )
        torch.testing.assert_close(
            heads.cpu().view(batch, query_rows, 2, 16)[..., 0],
            torch.tensor([3, 2], dtype=torch.int32).expand(batch, query_rows, -1),
            rtol=0,
            atol=0,
        )
    graph.reset()


@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("query_rows", [1, 4])
@pytest.mark.parametrize("compressed", [False, True])
def test_prediction_ready_is_private_to_leader(dtype, query_rows, compressed, indexshare_host_pool):
    """Predicted L0 payload must remain a miss for poisoned follower caches."""
    torch.npu.set_device(0)
    slots, stride, page, columns = 8192 + query_rows * 2048, 8192 + query_rows * 2048 + 128, 128, 65
    width, rope = (656, 0) if dtype == torch.int8 else (512, 64)
    index = torch.full((1, 131072), -1, dtype=torch.int32, device="npu")
    reverse = torch.full((1, slots), -1, dtype=torch.int32, device="npu")
    index[0, 1] = 1
    reverse[0, 1] = 1
    free_slots = (
        (
            torch.arange(query_rows, dtype=torch.int32, device="npu")[:, None, None] * 1024
            + torch.arange(2, dtype=torch.int32, device="npu")[None, :, None] * (slots // 2)
            + torch.arange(1024, dtype=torch.int32, device="npu")[None, None, :]
            + 4096
        )
        .flatten()
        .unsqueeze(0)
    )
    initial = (index.clone(), reverse.clone(), free_slots.clone())
    heads = torch.zeros((1, query_rows * 32), dtype=torch.int32, device="npu")
    topk = torch.full((query_rows, 2048), -1, dtype=torch.int32, device="npu")
    topk[:, :4] = torch.tensor([2, 3, 4, 5], dtype=torch.int32, device="npu")
    exact = topk.clone()
    exact[:, :6] = torch.tensor([1, 2, 3, 99, -1, 8192], dtype=torch.int32, device="npu")
    exact[:, 1024:1026] = torch.tensor([2, 3], dtype=torch.int32, device="npu")
    ids = torch.ones(1, dtype=torch.int64, device="npu")
    lengths = torch.tensor([8192 + query_rows], dtype=torch.int32, device="npu")
    cumulative = torch.tensor([query_rows], dtype=torch.int32, device="npu")
    table = torch.arange(columns, dtype=torch.int32, device="npu").unsqueeze(0)
    host_k = indexshare_host_pool.empty((columns, page, width), dtype=dtype)
    host_v = (
        indexshare_host_pool.empty((columns, page, rope), dtype=dtype)
        if rope
        else torch.empty(columns, page, 0, dtype=dtype)
    )
    host_k.copy_(torch.arange(columns * page).remainder(89).to(dtype).view(columns, page, 1).expand_as(host_k))
    host_v.fill_(7)
    leader_k = torch.full((1, stride, width), -3, dtype=dtype, device="npu")
    leader_v = torch.full((1, stride, rope), -3, dtype=dtype, device="npu")
    follower_k, follower_v = torch.full_like(leader_k, -9), torch.full_like(leader_v, -9)
    leader_k[0, 1].copy_(host_k[0, 1])
    follower_k[0, 1].copy_(host_k[0, 1])
    ready = [torch.empty(query_rows, 1, 2096, dtype=torch.int16, device="npu") for _ in range(3)]

    def lookup(candidates, phase):
        return torch.ops._C_ascend.dsa_lookup_prepare_plan(
            index,
            reverse,
            free_slots,
            heads,
            candidates,
            ids,
            lengths,
            cumulative,
            table,
            query_rows - 1,
            stride,
            False,
            False,
            True,
            phase,
        )

    def gather(plan, membership, key, value, output):
        packed = plan[2]
        tokens = membership.shape[0]
        offset = query_rows * 2054
        query = packed[offset : offset + tokens * 2048].view(tokens, 2048)
        offset += tokens * 2048 + tokens * 4
        prefix = packed[offset : offset + tokens]
        offset += tokens * 3
        tables = packed[offset : offset + tokens * columns].view(tokens, columns)
        return torch.ops._C_ascend.dsa_kv_gather(
            query,
            membership.unsqueeze(1) if membership.ndim == 2 else membership,
            prefix,
            tables,
            key,
            value,
            host_k,
            host_v,
            output[:tokens],
            page,
            2080,
            32,
        )

    def run():
        predicted = lookup(topk[:1] if compressed else topk, 1)
        gather(predicted, predicted[1], leader_k, leader_v, ready[0])
        formal = lookup(exact, 2)
        base_size = query_rows * 2054 + query_rows * (2055 + columns)
        leader_plan = formal[2][(base_size + 7) // 8 * 8 :].view(torch.int16).view(query_rows, 1, 2096)
        gather(formal, leader_plan, leader_k, leader_v, ready[1])
        gather(formal, formal[1], follower_k, follower_v, ready[2])
        return formal, leader_plan

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        formal, leader_plan = run()
    for _ in range(3):
        index.copy_(initial[0])
        reverse.copy_(initial[1])
        free_slots.copy_(initial[2])
        heads.zero_()
        follower_k[:, 4096:].fill_(-9)
        graph.replay()
        torch.npu.synchronize()
        shared_body = formal[1][:, 32:2080].cpu()
        leader_body = leader_plan[:, 0, 32:2080].cpu()
        assert bool((shared_body[:, 1:3] < 0).all())
        assert bool((leader_body[:, 1:3] > 0).all())
        assert bool((shared_body[:, 0] > 0).all())
        assert bool((leader_body[:, 0] > 0).all())
        assert bool((shared_body[:, 3] < 0).all())
        assert bool((leader_body[:, 3] < 0).all())
        assert bool((shared_body[:, 4] == 0).all())
        for row in range(query_rows):
            for rank in (0, 1, 2, 3, 1024, 1025):
                token = int(exact[row, rank].cpu())
                leader_slot = abs(int(leader_body[row, rank])) - 1
                shared_slot = abs(int(shared_body[row, rank])) - 1
                assert leader_slot == shared_slot
                expected = host_k[token // page, token % page]
                torch.testing.assert_close(leader_k[0, leader_slot].cpu(), expected, rtol=0, atol=0)
                torch.testing.assert_close(follower_k[0, shared_slot].cpu(), expected, rtol=0, atol=0)
    graph.reset()
    torch.npu.synchronize()


@pytest.mark.parametrize("query_rows", [1, 2, 3, 4])
@pytest.mark.parametrize("phase", [0, 1, 2])
def test_lookup_prediction_meta_preserves_normal_contract(query_rows, phase):
    assert enable_custom_op()
    tokens, columns = query_rows, 65
    options = {"dtype": torch.int32, "device": "meta"}
    index = torch.empty(1, 131072, **options)
    reverse = torch.empty(1, 8192 + query_rows * 2048, **options)
    free_slots = torch.empty(1, query_rows * 2048, **options)
    heads = torch.empty(1, query_rows * 32, **options)
    topk = torch.empty(tokens, 2048, **options)
    ids = torch.empty(1, dtype=torch.int64, device="meta")
    lengths, cumulative = torch.empty(1, **options), torch.empty(1, **options)
    table = torch.empty(1, columns, **options)
    slots, shared, prepared = torch.ops._C_ascend.dsa_lookup_prepare_plan(
        index,
        reverse,
        free_slots,
        heads,
        topk,
        ids,
        lengths,
        cumulative,
        table,
        query_rows - 1,
        reverse.shape[1] + 128,
        False,
        False,
        True,
        phase,
    )
    base_size = query_rows * 2054 + tokens * (2055 + columns)
    expected_size = (base_size + 7) // 8 * 8 + tokens * 1048 if phase == 2 else base_size
    assert slots.shape == (query_rows, 2048)
    assert shared.shape == (tokens, 2096)
    assert shared.dtype == torch.int16
    assert prepared.shape == (expected_size,)
    if phase:
        with pytest.raises(RuntimeError, match="compact"):
            torch.ops._C_ascend.dsa_lookup_prepare_plan(
                index,
                reverse,
                free_slots,
                heads,
                topk,
                ids,
                lengths,
                cumulative,
                table,
                query_rows - 1,
                reverse.shape[1] + 128,
                False,
                False,
                False,
                phase,
            )


@pytest.mark.parametrize("query_rows", [2, 3, 4])
@pytest.mark.parametrize("batch", [1, 3, 24, 25])
def test_compressed_prediction_matches_expanded_first_query(query_rows, batch):
    """One prediction per request must preserve the full-Q formal transaction."""
    if not enable_custom_op() or not all(
        hasattr(torch.ops._C_ascend, name) for name in ("dsa_lookup_prepare_plan", "dsa_maintain")
    ):
        pytest.skip("NPU DSA operators are unavailable")
    torch.npu.set_device(0)
    device, width, half = "npu:0", 2048, 1024
    rows, slots = batch * query_rows, 8192 + query_rows * width
    initial_free = (
        (
            torch.arange(query_rows)[:, None, None] * half
            + torch.arange(2)[None, :, None] * (slots // 2)
            + torch.arange(half)[None, None, :]
            + 4096
        )
        .flatten()
        .int()
        .to(device)
        .expand(batch, -1)
        .clone()
    )
    images = (
        torch.full((batch, 131072), -1, dtype=torch.int32, device=device),
        torch.full((batch, slots), -1, dtype=torch.int32, device=device),
        initial_free,
        torch.zeros((batch, query_rows * 32), dtype=torch.int32, device=device),
    )
    states = [[x.clone() for x in images] for _ in range(2)]
    predictions = [
        torch.full((batch, width), -1, dtype=torch.int32, device=device),
        torch.full((rows, width), -1, dtype=torch.int32, device=device),
    ]
    exact = torch.full((rows, width), -1, dtype=torch.int32, device=device)
    ids = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    lengths = torch.full((batch,), 65536, dtype=torch.int32, device=device)
    cumulative = torch.arange(1, batch + 1, dtype=torch.int32, device=device) * query_rows
    table = torch.arange(batch * 8, dtype=torch.int32, device=device).view(batch, 8)
    graphs, outputs, prediction_outputs = [], [], []
    for state, predicted in zip(states, predictions):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for dst, image in zip(state, images):
                dst.copy_(image)
            predicted_output = torch.ops._C_ascend.dsa_lookup_prepare_plan(
                *state,
                predicted,
                ids,
                lengths,
                cumulative,
                table,
                query_rows - 1,
                slots + 128,
                False,
                False,
                True,
                1,
            )
            formal = torch.ops._C_ascend.dsa_lookup_prepare_plan(
                *state,
                exact,
                ids,
                lengths,
                cumulative,
                table,
                query_rows - 1,
                slots + 128,
                False,
                False,
                True,
                2,
            )
            pools = formal[2][rows * width : rows * width + rows]
            modes = formal[2][rows * width + rows * 5 : rows * width + rows * 6]
            torch.ops._C_ascend.dsa_maintain(*state, pools, formal[0], modes, rows, 0, query_rows - 1)
        graphs.append(graph)
        outputs.append(formal)
        prediction_outputs.append(predicted_output)
    selected = list(range(5)) + list(range(16, 21)) + list(range(32, 2096))
    for wrong, padding in ((False, False), (True, False), (True, True)):
        counts = [query_rows] * batch
        raw_ids = list(range(1, batch + 1))
        if padding and batch > 1:
            counts[1], raw_ids[1], counts[-1] = 0, -1, 1
        ends = torch.tensor(counts, dtype=torch.int32).cumsum(0).int()
        starts = [0] + ends.tolist()[:-1]
        candidates = torch.arange(width, dtype=torch.int32)[None, :] + 20000 + torch.arange(batch)[:, None] * 5000
        expanded = torch.full((rows, width), -1, dtype=torch.int32)
        formal_tokens = expanded.clone()
        for request, (start, count) in enumerate(zip(starts, counts)):
            if count:
                expanded[start] = candidates[request]
                for q in range(count):
                    formal_tokens[start + q] = candidates[request] + (10000 + q * width if wrong else 0)
        predictions[0].copy_(candidates)
        predictions[1].copy_(expanded)
        exact.copy_(formal_tokens)
        cumulative.copy_(ends)
        ids.copy_(torch.tensor(raw_ids, dtype=torch.int64))
        for graph in graphs:
            graph.replay()
        torch.npu.synchronize()
        for left, right in zip(states[0], states[1]):
            torch.testing.assert_close(left.cpu(), right.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(outputs[0][0].cpu(), outputs[1][0].cpu(), rtol=0, atol=0)
        torch.testing.assert_close(outputs[0][1][:, selected].cpu(), outputs[1][1][:, selected].cpu(), rtol=0, atol=0)
        leader_offset = (rows * 2054 + rows * 2063 + 7) // 8 * 8
        for_left = outputs[0][2][leader_offset:].view(torch.int16).reshape(rows, 2096)
        for_right = outputs[1][2][leader_offset:].view(torch.int16).reshape(rows, 2096)
        torch.testing.assert_close(for_left[:, selected].cpu(), for_right[:, selected].cpu(), rtol=0, atol=0)
        for request, (start, count) in enumerate(zip(starts, counts)):
            if count and raw_ids[request] > 0:
                torch.testing.assert_close(
                    prediction_outputs[0][1][request, selected].cpu(),
                    prediction_outputs[1][1][start, selected].cpu(),
                    rtol=0,
                    atol=0,
                )
    for graph in graphs:
        graph.reset()


@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16])
@pytest.mark.parametrize("control", [2080, 16384])
def test_indexshare_group_gathers_and_next_leader_graph(dtype, control, indexshare_host_pool):
    """Three private follower plans precede the next leader's payload copy."""
    page, rows, width = 128, 2, 656 if dtype == torch.int8 else 512
    rope_width = 0 if dtype == torch.int8 else 64
    group = tuple(f"layer.{i}" for i in range(4))
    hosts = [
        (
            indexshare_host_pool.empty((2, page, width), dtype=dtype),
            indexshare_host_pool.empty((2, page, rope_width), dtype=dtype)
            if rope_width
            else torch.empty((2, page, 0), dtype=dtype),
        )
        for _ in range(5)
    ]
    keys = [torch.full((2, page, width), -3, dtype=dtype, device="npu") for _ in hosts]
    values = [torch.full((2, page, rope_width), -3, dtype=dtype, device="npu") for _ in hosts]
    topk = torch.full((rows, 2048), -1, dtype=torch.int32, device="npu")
    topk[:, :2] = torch.tensor([[7, 9], [11, 13]], dtype=torch.int32, device="npu")
    member = torch.zeros((rows, 1, control + 16), dtype=torch.int16, device="npu")
    member[:, 0, control - 2048 : control - 2048 + 2] = torch.tensor([-1, -3], device="npu")
    member[:, 0, control + 4] = torch.tensor([0, 1], device="npu")
    member[:, 0, control + 6] = page
    prefix = torch.full((rows,), 100, dtype=torch.int32, device="npu")
    table = torch.tensor([[1], [0]], dtype=torch.int32, device="npu")
    common = DsaAttentionInputs(prefix, prefix, prefix, table, prefix, prefix)
    plan = SimpleNamespace(group=group, topk=topk, membership=member, common_inputs=common, control_offset=control)
    manager = SimpleNamespace(
        lookup_backend="turbo_lookup" if control == 2080 else "fused_lookup_update",
        plan_backend=SimpleNamespace(npu_layer_groups={group[0]: group}),
        max_num_topk_rows=rows,
        topk_buffers_k=keys,
        topk_buffers_v=values,
        block_size=page,
        _get_offload_layer_id=group.index,
        get_fused_overlap_cpu_kv_inputs=lambda name: hosts[group.index(name)],
    )
    prefetch = DsaIndexSharePrefetch(manager)
    transfer = torch.npu.Stream()
    next_ready = torch.empty_like(member)
    observed = [torch.empty_like(member) for _ in range(3)]
    context = SimpleNamespace(capturing=False)

    def run():
        done = prefetch.submit_group(group[0], plan)
        transfer.wait_event(done)
        with torch.npu.stream(transfer):
            torch.ops._C_ascend.dsa_kv_gather(
                topk, member, prefix, table, keys[4], values[4], *hosts[4], next_ready, page, control, 32
            )
            next_done = transfer.record_event()
        for i, name in enumerate(group[1:]):
            observed[i].copy_(prefetch.consume(name, plan))
        torch.npu.current_stream().wait_event(next_done)

    def check():
        expected = member.cpu()
        expected[:, 0, control - 2048 : control - 2048 + 2] *= -1
        expected[:, 0, control + 7] = 0x5A52
        for ready in (*observed, next_ready):
            torch.testing.assert_close(ready.cpu(), expected, rtol=0, atol=0)
        for layer in range(1, 5):
            for row, host_page in enumerate((1, 0)):
                for slot, rank in ((0, 0), (2, 1)):
                    token = int(topk.cpu()[row, rank])
                    torch.testing.assert_close(
                        keys[layer][row, slot].cpu(), hosts[layer][0][host_page, token], rtol=0, atol=0
                    )
                    if rope_width:
                        torch.testing.assert_close(
                            values[layer][row, slot].cpu(), hosts[layer][1][host_page, token], rtol=0, atol=0
                        )
            assert bool((keys[layer][:, 3:] == -3).all())
        assert not prefetch.pending

    graph = torch.npu.NPUGraph()
    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_prefetch.get_forward_context",
            return_value=context,
        ),
        patch("vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_prefetch.wait_for_kv_layer_from_connector"),
    ):
        for i, (key, value) in enumerate(hosts):
            key.fill_(i + 1)
            value.fill_(i + 2)
        run()
        check()
        context.capturing = True
        with torch.npu.graph(graph), ExitStack() as finalizers:
            context._graph_capture_finalizers = finalizers
            run()
        context.capturing = False
        for iteration in range(4):
            for i, (key, value) in enumerate(hosts):
                key.fill_(iteration + i + 1)
                value.fill_(iteration + i + 2)
            for cache in (*keys, *values):
                cache.fill_(-3)
            topk[:, :2] += 1
            graph.replay()
            check()
        graph.reset()
        torch.npu.synchronize()


@pytest.mark.parametrize("dtype,dimension", [(torch.int8, 656), (torch.bfloat16, 512), (torch.bfloat16, 64)])
@pytest.mark.parametrize("graph_mode", [False, True])
def test_confirmed_block_writeback_and_rejected_tail(dtype, dimension, graph_mode, indexshare_host_pool):
    """Partial admission, MTP rejection and repeated physical-page reuse."""
    from vllm_ascend.ops.triton.sparse_offload_plan import (
        commit_completed_tail_blocks,
        prepare_tail_pages,
        prolog_slots,
    )

    page, slots, stride = 128, 16384, 16768
    cache = torch.zeros((2, stride, dimension), dtype=dtype, device="npu")
    host = indexshare_host_pool.empty([16 * page * dimension], dtype=dtype).reshape(16, page, dimension)
    tags = torch.full((2, 2), -1, dtype=torch.int32, device="npu")
    valid = torch.zeros((2, 2, page), dtype=torch.uint8, device="npu")
    dirty = torch.zeros((2, 2), dtype=torch.int32, device="npu")
    errors = torch.zeros(2, dtype=torch.int32, device="npu")
    confirmed = torch.zeros(2, dtype=torch.int32, device="npu")
    origin = torch.full((2,), -1, dtype=torch.int32, device="npu")
    ids = torch.tensor([2, 1, 0], dtype=torch.int64, device="npu")
    cumulative = torch.tensor([4, 8, 8], dtype=torch.int32, device="npu")
    lengths = torch.tensor([127, 127, 0], dtype=torch.int32, device="npu")
    table_storage = torch.zeros((3, 8), dtype=torch.int32, device="npu")
    table = table_storage[:, :4]
    table.copy_(torch.tensor([[3, 7, 5, 9], [2, 6, 4, 8], [0, 0, 0, 0]], dtype=torch.int32))
    mapping = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device="npu")
    positions = torch.tensor([123, 124, 125, 126] * 2, dtype=torch.int64, device="npu")
    current = torch.ones((8, dimension), dtype=dtype, device="npu")
    metadata = SimpleNamespace(req_ids_tensor=ids, seq_lens=lengths, cum_query_lens=cumulative, block_table=table)
    initial = torch.arange(page * dimension, dtype=torch.int32).remainder(97).to(dtype).reshape(page, dimension)
    host[3].copy_(initial)
    host[2].copy_(initial)
    request_pools = torch.full((3,), -1, dtype=torch.int32, device="npu")
    host_blocks = torch.full((2, 2), -1, dtype=torch.int32, device="npu")
    sampled = torch.full((3, 4), -1, dtype=torch.int32, device="npu")
    side = torch.npu.Stream()
    addresses = torch.tensor([[cache.data_ptr()], [0], [host.data_ptr()], [0]], dtype=torch.int64, device="npu")

    def work():
        commit_completed_tail_blocks(
            addresses,
            tags[None, None],
            valid[None, None],
            dirty[None, None],
            request_pools,
            host_blocks,
            confirmed,
            sampled,
            3,
            cache,
            0,
            page,
            True,
        )
        prepare_tail_pages(
            cache,
            host,
            metadata,
            tags,
            valid,
            dirty,
            errors,
            confirmed,
            origin,
            request_pools,
            host_blocks,
            page,
            True,
        )
        physical = prolog_slots(
            mapping,
            ids,
            cumulative,
            8,
            4,
            slots,
            stride,
            2,
            positions=positions,
            fused_layout=True,
            page_size=page,
        )
        ready = torch.npu.current_stream().record_event()
        with torch.npu.stream(side):
            side.wait_event(ready)
            torch_npu.npu_scatter_nd_update_(cache.view(-1, dimension), physical.view(-1, 1), current)
        # The validity mask is prepared before the payload. Commit on the next
        # step must still wait for the producer, including on a side stream.
        torch.npu.current_stream().wait_stream(side)

    work()
    torch.npu.synchronize()
    graph = None
    if graph_mode:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            work()
    tags.fill_(-1)
    valid.zero_()
    dirty.zero_()
    origin.fill_(-1)
    golden = [initial.clone(), initial.clone()]
    host_table = table.cpu().tolist()
    previous_prefix = 123
    try:
        for step, prefix in enumerate([123, 124, 126, 128, 129, 132, *range(136, 396, 4)]):
            sampled.fill_(-1)
            sampled[:2, : prefix - previous_prefix].fill_(42)
            previous_prefix = prefix
            lengths[:2].fill_(prefix + 4)
            positions.copy_(torch.tensor(list(range(prefix, prefix + 4)) * 2))
            value = (prefix + step) % 97
            current.fill_(value)
            work() if graph is None else graph.replay()
            torch.npu.synchronize()
            assert errors.cpu().tolist() == [0, 0]
            for request in range(2):
                while golden[request].shape[0] < prefix + 4:
                    golden[request] = torch.cat((golden[request], torch.zeros((page, dimension), dtype=dtype)))
                golden[request][prefix : prefix + 4].fill_(value)
                for logical in range(prefix // page):
                    torch.testing.assert_close(
                        host[host_table[request][logical]],
                        golden[request][logical * page : (logical + 1) * page],
                        rtol=0,
                        atol=0,
                    )
    finally:
        if graph is not None:
            graph.reset()
        torch.npu.synchronize()


@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16])
def test_last_accepted_token_commits_full_block_without_another_decode(dtype, indexshare_host_pool):
    from vllm_ascend.ops.triton.sparse_offload_plan import (
        commit_completed_tail_blocks,
        prepare_tail_pages,
    )

    page, dimension, stride = 128, 32, 16768
    cache = torch.zeros((1, stride, dimension), dtype=dtype, device="npu")
    host = indexshare_host_pool.empty([4 * page * dimension], dtype=dtype).reshape(4, page, dimension)
    initial = torch.arange(page * dimension).remainder(97).to(dtype).reshape(page, dimension)
    host[3].copy_(initial)
    tags = torch.full((1, 2), -1, dtype=torch.int32, device="npu")
    valid = torch.zeros((1, 2, page), dtype=torch.uint8, device="npu")
    dirty = torch.zeros((1, 2), dtype=torch.int32, device="npu")
    errors = torch.zeros(1, dtype=torch.int32, device="npu")
    confirmed = torch.zeros(1, dtype=torch.int32, device="npu")
    origin = torch.full((1,), -1, dtype=torch.int32, device="npu")
    metadata = SimpleNamespace(
        req_ids_tensor=torch.tensor([1], dtype=torch.int64, device="npu"),
        seq_lens=torch.tensor([128], dtype=torch.int32, device="npu"),
        cum_query_lens=torch.tensor([1], dtype=torch.int32, device="npu"),
        block_table=torch.tensor([[3, 2]], dtype=torch.int32, device="npu"),
    )
    addresses = torch.tensor([[cache.data_ptr()], [0], [host.data_ptr()], [0]], dtype=torch.int64, device="npu")
    request_pools = torch.full((1,), -1, dtype=torch.int32, device="npu")
    host_blocks = torch.full((1, 2), -1, dtype=torch.int32, device="npu")
    prepare_tail_pages(
        cache,
        host,
        metadata,
        tags,
        valid,
        dirty,
        errors,
        confirmed,
        origin,
        request_pools,
        host_blocks,
        page,
        True,
    )
    cache[0, 16384 + 127].fill_(85)
    torch.npu.synchronize()
    torch.testing.assert_close(host[3], initial, rtol=0, atol=0)
    # Async input preparation may already recycle all borrowed metadata.
    metadata.req_ids_tensor.zero_()
    metadata.seq_lens.zero_()
    metadata.cum_query_lens.zero_()
    metadata.block_table.fill_(-1)
    commit_completed_tail_blocks(
        addresses,
        tags[None, None],
        valid[None, None],
        dirty[None, None],
        request_pools,
        host_blocks,
        confirmed,
        torch.tensor([[42, -1, -1, -1]], dtype=torch.int32, device="npu"),
        1,
        cache,
        0,
        page,
        True,
    )
    torch.npu.synchronize()
    initial[127].fill_(85)
    torch.testing.assert_close(host[3], initial, rtol=0, atol=0)
    assert dirty.cpu().tolist() == [[0, 0]]


def _normal_turbo_lookup_state(query_rows, batch, hits_per_half):
    """Build deterministic input for both four-way and grouped vector Lookup."""
    assert enable_custom_op()
    torch.npu.set_device(0)
    width, half, resident = 2048, 1024, 8192
    slots = resident + query_rows * width
    options = {"dtype": torch.int32, "device": "npu"}
    index = torch.full((batch, 131072), -1, **options)
    reverse = torch.full((batch, slots), -1, **options)
    free = (
        (
            torch.arange(query_rows, **options)[:, None, None] * half
            + torch.arange(2, **options)[None, :, None] * (slots // 2)
            + torch.arange(half, **options)[None, None, :]
            + resident // 2
        )
        .flatten()[None]
        .repeat(batch, 1)
    )
    heads = torch.zeros((batch, query_rows * 32), **options)
    if hits_per_half:
        tokens = torch.arange(resident, **options)
        locations = torch.cat((tokens[: resident // 2], tokens[resident // 2 :] + query_rows * half))
        index[:, :resident] = locations
        reverse[:, locations.long()] = tokens
    queries = torch.empty((batch * query_rows, width), dtype=torch.int32)
    for request in range(batch):
        for row in range(query_rows):
            for part in range(2):
                values = torch.arange(half, dtype=torch.int32) + 20000 + row * width + part * half + request * 100
                values[:hits_per_half] = (torch.arange(hits_per_half) + row * 607) % (resident // 2) + part * (
                    resident // 2
                )
                queries[request * query_rows + row, part * half : (part + 1) * half] = values
    queries = queries.npu()
    ids = torch.arange(1, batch + 1, dtype=torch.int64, device="npu").flip(0).contiguous()
    lengths = torch.full((batch,), 65536, **options)
    cumulative = torch.arange(1, batch + 1, **options) * query_rows
    table = torch.arange(528, **options)[None].repeat(batch, 1)
    state = (index, reverse, free, heads)

    def lookup():
        return torch.ops._C_ascend.dsa_lookup_prepare_plan(
            *state, queries, ids, lengths, cumulative, table, query_rows - 1, slots + 384, False, False, True, 0
        )

    return SimpleNamespace(
        state=state,
        queries=queries,
        ids=ids,
        lookup=lookup,
        rows=batch * query_rows,
        slots=slots,
        query_rows=query_rows,
    )


def _assert_normal_turbo_plan(state, output):
    slots, membership, packed = [tensor.cpu() for tensor in output]
    reverse = state.state[1].cpu()
    queries = state.queries.cpu()
    pools = packed[state.rows * 2048 : state.rows * 2048 + state.rows]
    for row, pool in enumerate(pools.tolist()):
        body = membership[row, 32:2080].int()
        if pool < 0:
            assert not bool(body.any())
            continue
        assert bool(((slots[row] >= 0) & (slots[row] < state.slots)).all())
        torch.testing.assert_close(body.abs() - 1, slots[row], rtol=0, atol=0)
        torch.testing.assert_close(reverse[pool, slots[row].long()] & ((1 << 30) - 1), queries[row], rtol=0, atol=0)
        for half in range(2):
            assert int(membership[row, half * 16]) == int((body[half * 1024 : (half + 1) * 1024] < 0).sum())


def _maintain_normal_turbo_plan(state, output):
    offset = state.rows * 2048
    pools = output[2][offset : offset + state.rows]
    modes = output[2][offset + state.rows * 5 : offset + state.rows * 6]
    torch.ops._C_ascend.dsa_maintain(*state.state, pools, output[0], modes, state.rows, 0, state.query_rows - 1)


@pytest.mark.parametrize("query_rows", [1, 2, 3, 4])
@pytest.mark.parametrize("batch", [1, 3, 12, 32])
@pytest.mark.parametrize("hits_per_half", [0, 921, 1024])
def test_normal_turbo_lookup_lane_slices(query_rows, batch, hits_per_half):
    """History masks and miss scratch must survive both 512- and 1024-lane paths."""
    state = _normal_turbo_lookup_state(query_rows, batch, hits_per_half)
    original_index = state.state[0].clone()
    output = state.lookup()
    torch.npu.synchronize()
    _assert_normal_turbo_plan(state, output)
    torch.testing.assert_close(state.state[0], original_index, rtol=0, atol=0)
    if query_rows > 1 and batch == 1 and hits_per_half == 0:
        # These small requests must actually exercise both four-way sub heads.
        assert bool((state.state[3][:, 8::16].cpu() == 512).all())
    _maintain_normal_turbo_plan(state, output)
    torch.npu.synchronize()
    index, reverse, free, _ = [tensor.cpu() for tensor in state.state]
    for pool in range(batch):
        tokens = torch.where(index[pool] >= 0)[0]
        torch.testing.assert_close(
            reverse[pool, index[pool, tokens].long()] & ((1 << 30) - 1), tokens.int(), rtol=0, atol=0
        )
        assert free[pool].unique().numel() == free.shape[1]
        assert bool((reverse[pool, free[pool].long()] == -1).all())


@pytest.mark.parametrize("query_rows", [1, 2, 3, 4])
def test_normal_turbo_lookup_changed_input_graph(query_rows):
    state = _normal_turbo_lookup_state(query_rows, 2, 0)
    initial = [tensor.clone() for tensor in state.state]
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = state.lookup()
        _maintain_normal_turbo_plan(state, output)
    torch.npu.synchronize()
    for tensor, original in zip(state.state, initial):
        tensor.copy_(original)
    for _ in range(4):
        state.queries.add_(2048)
        graph.replay()
        torch.npu.synchronize()
        _assert_normal_turbo_plan(state, output)
    state.ids.zero_()
    previous = [tensor.cpu().clone() for tensor in state.state]
    graph.replay()
    torch.npu.synchronize()
    for tensor, original in zip(state.state, previous):
        torch.testing.assert_close(tensor.cpu(), original, rtol=0, atol=0)
    state.ids.copy_(torch.tensor([2, 1], dtype=torch.int64, device="npu"))
    for tensor, original in zip(state.state, initial):
        tensor.copy_(original)
    graph.replay()
    torch.npu.synchronize()
    _assert_normal_turbo_plan(state, output)
    graph.reset()
