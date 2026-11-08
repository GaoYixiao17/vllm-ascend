# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Three independent request pools, native sparse attention and accepted KVIO PUT.

Verification rows are grouped by actual request metadata; they do not stand in
for multiple requests. The transport remains a device-copy mock.
"""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch_npu

import vllm_ascend.ops  # noqa: F401 - register native operators before attention imports
from tests.e2e.nightly.single_node.ops.singlecard_ops.test_dsa_kvio_mock_tail import REMOTE_PAGE_TABLE, _TailCase
from vllm_ascend.attention.sfa_kv_offload import DeviceOperator
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import dsa_plan_backend, dsa_prefetch
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import DsaPlanBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_prefetch import (
    DsaHiddenStatePrefetch,
    DsaIndexSharePrefetch,
    _PendingPrediction,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_backend import KVIOBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager
from vllm_ascend.ops.triton.sparse_offload_plan import prolog_slots, resident_plan_inputs
from vllm_ascend.utils import enable_custom_op

PAGE = 128
POOLS = 3
VERIFY = 4
TOPK = 2048
CONTROL = 2080
RESIDENT = 8192
SLOTS = RESIDENT + VERIFY * TOPK
STRIDE = SLOTS + 3 * PAGE
PAGES_PER_POOL = 8
MAX_ROWS = POOLS * VERIFY
NAMES = tuple(f"model.layers.{index}.self_attn" for index in (2, 3, 6, 7))
PAGE_PERMUTATION = (7, 2, 5, 0, 6, 1, 4, 3)
READBACK_LENGTH = 900


def _payload(positions, seed, packed):
    """Construct finite, owner-specific KV records including valid packed-C8 scales."""
    positions = torch.as_tensor(positions, dtype=torch.int64).reshape(-1, 1)
    if packed:
        key = torch.empty((positions.shape[0], 656), dtype=torch.int8)
        key[:, :512] = ((positions + torch.arange(512) + seed).remainder(17) - 8).to(torch.int8)
        key[:, 512:640].view(torch.bfloat16).copy_(((positions + seed).remainder(23) / 128).expand(-1, 64))
        key[:, 640:].view(torch.float32).fill_(1)
        return key, torch.empty((positions.shape[0], 0), dtype=torch.int8)
    key = ((positions + torch.arange(512) + seed).remainder(37) / 128).to(torch.bfloat16)
    value = ((positions + torch.arange(64) + seed).remainder(29) / 128).to(torch.bfloat16)
    return key, value


class _BatchCase:
    def __init__(self, packed):
        self.packed = packed
        self.dtype, self.kw, self.vw = (torch.int8, 656, 0) if packed else (torch.bfloat16, 512, 64)
        self.keys = [torch.zeros((POOLS, STRIDE, self.kw), dtype=self.dtype, device="npu") for _ in NAMES]
        self.values = [torch.zeros((POOLS, STRIDE, self.vw), dtype=self.dtype, device="npu") for _ in NAMES]
        self.remote_expected = [
            [torch.zeros((POOLS * PAGES_PER_POOL, PAGE, width), dtype=self.dtype) for width in (self.kw, self.vw)]
            for _ in NAMES
        ]
        self.backend = KVIOBackend(
            list(NAMES),
            self.keys,
            self.values,
            [pair[0] for pair in self.remote_expected],
            [pair[1] for pair in self.remote_expected],
            MAX_ROWS,
        )
        model = SimpleNamespace(
            max_model_len=2048,
            hf_text_config=SimpleNamespace(
                model_type="glm_moe_dsa",
                num_hidden_layers=8,
                index_topk_pattern=["F", "F", "F", "S", "F", "F", "F", "S"],
            ),
        )
        self.planner = DsaPlanBackend(
            model_config=model,
            lookup_backend="turbo_lookup",
            block_size=PAGE,
            geometry=(VERIFY, SLOTS, STRIDE),
            pool_capacity=POOLS,
            max_num_topk_rows=MAX_ROWS,
            layer_names=list(NAMES),
            topk_buffers_k=self.keys,
            topk_buffers_v=self.values,
            tp_rank=0,
            async_maintain=False,
            device=torch.device("npu:0"),
        )
        self.manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
        self.manager.num_layers, self.manager.npu_pool_capacity = len(NAMES), POOLS
        self.manager.npu_width, self.manager.max_num_topk_rows = VERIFY, MAX_ROWS
        self.manager.tp_size, self.manager.tp_rank = 1, 0
        self.manager.lookup_backend, self.manager.block_size = "turbo_lookup", PAGE
        self.manager.offload_layer_names = list(NAMES)
        self.manager.layer_name_to_offload_id = {name: index for index, name in enumerate(NAMES)}
        self.manager.topk_buffers_k, self.manager.topk_buffers_v = self.keys, self.values
        self.manager.kvio_backend, self.manager.plan_backend = self.backend, self.planner
        self.manager.kvio_stream = torch.npu.Stream()
        self.manager.sparse_kv_offload_config = SimpleNamespace(use_gather_sfa=True)
        self.manager.addr_k_bases = [tensor.data_ptr() for tensor in self.keys]
        self.manager.addr_v_bases = [tensor.data_ptr() for tensor in self.values]
        self.manager.gvas_k_bases = [self.backend.remote_caches(name)[0].data_ptr() for name in NAMES]
        self.manager.gvas_v_bases = [self.backend.remote_caches(name)[1].data_ptr() for name in NAMES]
        self.manager._initialize_tail_pages(torch.device("npu:0"))
        self.followers = DsaIndexSharePrefetch(self.manager)
        self.hidden = DsaHiddenStatePrefetch.__new__(DsaHiddenStatePrefetch)
        self.hidden.manager, self.hidden.pairs = self.manager, {NAMES[0]: NAMES[2]}
        self.hidden.stream, self.hidden.transfer_stream = torch.npu.Stream(), torch.npu.Stream()
        self.hidden.pending = {}
        self.hidden.targets = {
            NAMES[2]: SimpleNamespace(
                layer_id=2, consumer_plan=torch.empty((MAX_ROWS, 1, CONTROL + 16), dtype=torch.int16, device="npu")
            )
        }
        self.manager.indexshare_prefetch, self.manager.hidden_state_prefetch = self.followers, self.hidden
        self.actual = torch.full((MAX_ROWS, TOPK), -1, dtype=torch.int32, device="npu")
        self.predicted = torch.full((POOLS, TOPK), -1, dtype=torch.int32, device="npu")
        self.request_ids = torch.empty(POOLS, dtype=torch.int64, device="npu")
        self.cumulative = torch.empty(POOLS, dtype=torch.int32, device="npu")
        self.sequence = torch.empty(POOLS, dtype=torch.int32, device="npu")
        self.remote_table = torch.empty((POOLS, PAGES_PER_POOL), dtype=torch.int32, device="npu")
        self.mapping = torch.empty(MAX_ROWS, dtype=torch.int32, device="npu")
        self.positions = torch.empty(MAX_ROWS, dtype=torch.int64, device="npu")
        self.current = [
            [torch.empty((MAX_ROWS, width), dtype=self.dtype, device="npu") for width in (self.kw, self.vw)]
            for _ in NAMES
        ]
        self.ready = [torch.empty((MAX_ROWS, 1, CONTROL + 16), dtype=torch.int16, device="npu") for _ in NAMES]
        self.query = torch.full((MAX_ROWS, 16, 512), 1 / 32, dtype=torch.bfloat16, device="npu")
        self.rope = torch.full((MAX_ROWS, 16, 64), 1 / 64, dtype=torch.bfloat16, device="npu")
        self.impl = SimpleNamespace(scale=576**-0.5, sfa_qsfa_tile_size=PAGE, qk_rope_head_dim=64)
        self.context = SimpleNamespace(capturing=False)
        self.history, self.seeds, self.last_committed, self.owner_pools = {}, {}, {}, {}
        self.outputs, self.plans = {}, {}
        self.target_graphs, self.target_replays = {}, []

    def contexts(self):
        stack = ExitStack()
        stack.enter_context(patch.object(dsa_plan_backend, "get_forward_context", return_value=self.context))
        stack.enter_context(patch.object(dsa_plan_backend, "is_forward_context_available", return_value=True))
        stack.enter_context(patch.object(dsa_prefetch, "get_forward_context", return_value=self.context))
        stack.enter_context(patch.object(dsa_prefetch, "wait_for_kv_layer_from_connector"))
        return stack

    @staticmethod
    def physical_pages(pool):
        return [pool * PAGES_PER_POOL + page for page in PAGE_PERMUTATION]

    def admit(self, owners):
        """Replace completed owners without clearing surviving requests' hot payload."""
        previous = dict(self.planner.npu_request_pools)
        self.pool_ids = self.manager.assign_npu_request_pools(list(owners))
        self.owners = owners
        assert len(set(self.pool_ids)) == POOLS
        for owner, pool_id in zip(owners, self.pool_ids):
            self.owner_pools[owner] = pool_id
            if owner in previous:
                assert pool_id - 1 == previous[owner]
                continue
            seed = 11 + len(self.seeds) * 13
            self.seeds[owner], self.history[owner], self.last_committed[owner] = seed, [], None
            physical = self.physical_pages(pool_id - 1)
            for layer, name in enumerate(NAMES):
                pair = _payload(torch.arange(PAGES_PER_POOL * PAGE), seed + layer, self.packed)
                self.history[owner].append([tensor.clone() for tensor in pair])
                for plane, source in enumerate(pair):
                    if not source.numel():
                        continue
                    pages = source.reshape(PAGES_PER_POOL, PAGE, -1)
                    for logical, page in enumerate(physical):
                        self.remote_expected[layer][plane][page].copy_(pages[logical])
                        self.backend.remote_caches(name)[plane][page].copy_(pages[logical].to("npu"))

    def prepare(self, owners, prefixes, widths, accepted, iteration):
        self.admit(owners)
        self.prefixes, self.widths, self.accepted = prefixes, widths, accepted
        self.rows = sum(widths)
        assert len(set(widths)) > 1 and self.rows <= MAX_ROWS
        self.row_requests = [request for request, width in enumerate(widths) for _ in range(width)]
        positions = [position for prefix, width in zip(prefixes, widths) for position in range(prefix, prefix + width)]
        self.request_ids.copy_(torch.tensor(self.pool_ids, dtype=torch.int64, device="npu"))
        self.cumulative.copy_(torch.tensor(widths, dtype=torch.int32, device="npu").cumsum(0))
        self.sequence.copy_(
            torch.tensor([prefix + width for prefix, width in zip(prefixes, widths)], dtype=torch.int32, device="npu")
        )
        self.remote_table.copy_(
            torch.tensor([self.physical_pages(pool - 1) for pool in self.pool_ids], dtype=torch.int32, device="npu")
        )
        self.mapping[: self.rows].copy_(torch.tensor(self.row_requests, dtype=torch.int32, device="npu"))
        self.positions[: self.rows].copy_(torch.tensor(positions, dtype=torch.int64, device="npu"))
        self.current_cpu = []
        for layer in range(len(NAMES)):
            parts = [
                _payload(range(prefix, prefix + width), self.seeds[owner] + layer + 97 * (iteration + 1), self.packed)
                for owner, prefix, width in zip(owners, prefixes, widths)
            ]
            pair = [torch.cat([part[plane] for part in parts]) for plane in range(2)]
            self.current_cpu.append(pair)
            for destination, source in zip(self.current[layer], pair):
                if source.numel():
                    destination[: self.rows].copy_(source.to("npu"))
        self.metadata = SimpleNamespace(
            num_decodes=POOLS,
            req_ids_tensor=self.request_ids,
            seq_lens=self.sequence,
            cum_query_lens=self.cumulative,
            block_table=self.remote_table,
        )
        self.set_candidates(0)

    def set_candidates(self, shift):
        self.tokens = (2 + shift, 33 + shift, 65 + shift)
        self.actual.fill_(-1)
        self.actual[: self.rows, : len(self.tokens)].copy_(torch.tensor(self.tokens, dtype=torch.int32, device="npu"))
        self.predicted.fill_(-1)
        self.predicted[:, :2].copy_(torch.tensor(self.tokens[:2], dtype=torch.int32, device="npu"))

    def produce(self, layer):
        self.manager.prepare_npu_tail_pages(NAMES[layer], self.metadata)
        slots = prolog_slots(
            self.mapping[: self.rows],
            self.request_ids,
            self.cumulative,
            self.rows,
            VERIFY,
            SLOTS,
            STRIDE,
            POOLS,
            positions=self.positions[: self.rows],
            fused_layout=True,
            page_size=PAGE,
        )
        for cache, payload in zip((self.keys[layer], self.values[layer]), self.current[layer]):
            if cache.numel():
                torch_npu.npu_scatter_nd_update_(cache.view(-1, cache.shape[-1]), slots[:, None], payload[: self.rows])

    def predict(self, after_event):
        self.hidden.stream.wait_event(torch.npu.current_stream().record_event())
        with torch.npu.stream(self.hidden.stream):
            plan = self.planner.prepare_npu_prediction_plan(
                NAMES[2],
                self.predicted,
                self.cumulative,
                self.request_ids,
                self.sequence,
                self.remote_table,
            )
            event = self.hidden.stream.record_event()
        self.hidden.pending[NAMES[2]] = _PendingPrediction(
            event, plan, self.planner._capture_generation(), plan_ready=event
        )
        self.hidden.submit_transfer(NAMES[0], after_event)

    def sfa(self, layer, plan, ready, keys=None, values=None):
        rows = ready.shape[0]
        indices, table = resident_plan_inputs(plan.topk, ready, plan.block_table, CONTROL)
        keys = self.keys[layer] if keys is None else keys
        values = self.values[layer] if values is None else values
        return DeviceOperator.execute_sparse_flash_attention_process(
            self.impl,
            self.query[:rows],
            self.rope[:rows],
            (keys.reshape(-1, PAGE, 1, self.kw), values.reshape(POOLS * STRIDE // PAGE, PAGE, 1, self.vw)),
            indices,
            None,
            plan.common_inputs.full_q_actual_seq,
            self.planner.npu_qsfa_cache_lengths[:rows],
            block_table=table,
        )

    def target(self):
        for layer, name in enumerate(NAMES):
            self.produce(layer)
            plan = self.planner.prepare_npu_fused_plan(
                name,
                self.actual[: self.rows],
                self.cumulative,
                self.request_ids,
                self.sequence,
                self.remote_table,
            )
            if name == plan.group[0]:
                member = self.hidden.consume(name, plan)
                ready = self.manager.gather_kv(name, plan, member, consumer_plan=self.ready[layer][: self.rows])
            else:
                ready = self.followers.consume(name, plan)
                self.ready[layer][: self.rows].copy_(ready)
            self.outputs[layer] = self.backend.guard_attention_output(self.sfa(layer, plan, ready))
            self.plans[layer] = plan
            done = self.followers.submit_group(name, plan)
            if name == NAMES[0]:
                self.predict(done)
            self.planner.finish_npu_fused_layer(name, plan)

    def execute(self, operation, graph_mode):
        """Reuse a target bucket's graph and its original capture output tensors."""
        target = operation == self.target
        if graph_mode and target and self.rows in self.target_graphs:
            graph, outputs, plans = self.target_graphs[self.rows]
            # Python prepares no new native plan on replay. These exact tensors
            # were produced by the original capture and are filled by its tasks.
            self.outputs, self.plans = dict(outputs), dict(plans)
            self.set_candidates(1)
            graph.replay()
            torch.npu.synchronize()
            self.backend.check_step()
            self.record_target_replay(graph)
            return
        operation()
        torch.npu.synchronize()
        self.backend.check_step()
        if not graph_mode:
            return
        graph = torch.npu.NPUGraph()
        for name in ("_dsa_prefetch_finalizer", "_dsa_hidden_prefetch_finalizer"):
            setattr(self.context, name, False)
        try:
            self.context.capturing = True
            with torch.npu.graph(graph), ExitStack() as finalizers:
                self.context._graph_capture_finalizers = finalizers
                if target:
                    # Readback never forks hidden prediction streams. Joining
                    # one would capture a wait without a matching record task.
                    finalizers.callback(self.hidden._join_pending)
                operation()
            self.context.capturing = False
            if target:
                self.target_graphs[self.rows] = graph, dict(self.outputs), dict(self.plans)
                self.set_candidates(1)
            graph.replay()
            torch.npu.synchronize()
            self.backend.check_step()
            if target:
                self.record_target_replay(graph)
        finally:
            self.context.capturing = False
            if not target or self.rows not in self.target_graphs:
                graph.reset()
            self.drain()

    def record_target_replay(self, graph):
        self.target_replays.append(
            dict(
                graph=id(graph),
                rows=self.rows,
                widths=self.widths,
                owners=self.owners,
                pool_ids=tuple(self.pool_ids),
                outputs=tuple(self.outputs[layer].data_ptr() for layer in range(len(NAMES))),
                ready=tuple(tensor.data_ptr() for tensor in self.ready),
            )
        )

    def check_attention(self, row_requests, tokens):
        """Verify each active row's pool, byte payload and native SFA oracle independently."""
        torch.npu.synchronize()
        rows = len(row_requests)
        for layer in range(len(NAMES)):
            ready = self.ready[layer][:rows]
            codes = ready.cpu()[:, 0, CONTROL - TOPK : CONTROL]
            pools = ready.cpu()[:, 0, CONTROL + 4]
            gold = [torch.zeros_like(tensor) for tensor in (self.keys[layer], self.values[layer])]
            for row, request in enumerate(row_requests):
                owner, pool = self.owners[request], self.pool_ids[request] - 1
                assert int(pools[row]) == pool
                for rank, token in enumerate(tokens[row]):
                    slot = int(codes[row, rank]) - 1
                    assert 0 <= slot < STRIDE
                    for actual, expected, destination in zip(
                        (self.keys[layer], self.values[layer]), self.history[owner][layer], gold
                    ):
                        if actual.numel():
                            torch.testing.assert_close(actual[pool, slot].cpu(), expected[token], atol=0, rtol=0)
                            destination[pool, slot].copy_(expected[token].to("npu"))
            oracle = self.sfa(layer, self.plans[layer], ready, *gold)
            torch.testing.assert_close(self.outputs[layer].cpu(), oracle.cpu(), atol=0, rtol=0)

    def commit(self):
        sampled = torch.full((POOLS, VERIFY), -1, dtype=torch.int32, device="npu")
        for request, count in enumerate(self.accepted):
            assert count <= self.widths[request]
            sampled[request, :count].fill_(42)
        before = self.backend.stats
        self.manager.writeback_completed_blocks(SimpleNamespace(num_decodes=POOLS), sampled)
        torch.npu.synchronize()
        self.backend.check_step()
        assert not self.manager.tail_errors.cpu().any()
        completed = 0
        row = 0
        for owner, pool, prefix, width, count in zip(
            self.owners, self.pool_ids, self.prefixes, self.widths, self.accepted
        ):
            for layer in range(len(NAMES)):
                for accepted, payload in zip(self.history[owner][layer], self.current_cpu[layer]):
                    if accepted.numel():
                        accepted[prefix : prefix + count].copy_(payload[row : row + count])
            if (prefix + count) // PAGE > prefix // PAGE:
                logical = prefix // PAGE
                self.last_committed[owner] = (logical + 1) * PAGE - 1
                completed += 1
                physical = self.physical_pages(pool - 1)[logical]
                for layer in range(len(NAMES)):
                    for expected, accepted in zip(self.remote_expected[layer], self.history[owner][layer]):
                        if expected.numel():
                            expected[physical].copy_(accepted[logical * PAGE : (logical + 1) * PAGE])
            row += width
        planes = 1 if self.packed else 2
        stats = self.backend.stats
        assert stats["put_descriptors"] - before["put_descriptors"] == completed * len(NAMES) * planes
        assert (
            stats["put_bytes"] - before["put_bytes"]
            == completed * len(NAMES) * PAGE * (self.kw + self.vw) * torch.empty((), dtype=self.dtype).element_size()
        )
        for layer, name in enumerate(NAMES):
            for actual, expected in zip(self.backend.remote_caches(name), self.remote_expected[layer]):
                torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)

    def reset_lookup(self):
        for state in self.planner.npu_states.values():
            state.index.fill_(-1)
            state.reverse.fill_(-1)
            state.free_slots.copy_(self.planner.npu_initial_free_slots.expand_as(state.free_slots))
            state.free_head.zero_()

    def readback(self):
        """Force completed pages out of the recent-tail shortcut, then GET from the PUT destination."""
        self.reset_lookup()
        for key, value in zip(self.keys, self.values):
            key[:, :SLOTS].fill_(19)
            value[:, :SLOTS].fill_(23)
        for layer, name in enumerate(NAMES):
            plan = self.planner.prepare_npu_fused_plan(
                name,
                self.readback_topk,
                self.readback_cumulative,
                self.request_ids,
                self.readback_lengths,
                self.remote_table,
            )
            ready = self.manager.gather_kv(name, plan, plan.membership, consumer_plan=self.ready[layer][:POOLS])
            self.outputs[layer], self.plans[layer] = self.sfa(layer, plan, ready), plan
            self.planner.finish_npu_fused_layer(name, plan)

    def check_fresh_get(self, graph_mode):
        selected = [
            self.last_committed[owner] if self.last_committed[owner] is not None else 5 for owner in self.owners
        ]
        self.readback_topk = torch.full((POOLS, TOPK), -1, dtype=torch.int32, device="npu")
        self.readback_topk[:, 0].copy_(torch.tensor(selected, dtype=torch.int32, device="npu"))
        self.readback_cumulative = torch.arange(1, POOLS + 1, dtype=torch.int32, device="npu")
        self.readback_lengths = torch.full((POOLS,), READBACK_LENGTH, dtype=torch.int32, device="npu")
        self.planner.prediction_targets = frozenset()
        before = self.backend.stats["get_descriptors"]
        self.execute(self.readback, graph_mode)
        assert self.backend.stats["get_descriptors"] > before
        self.check_attention(list(range(POOLS)), [[token] for token in selected])

    def drain(self):
        self.hidden.drain()
        self.followers.drain()
        self.manager.kvio_stream.synchronize()

    def close(self):
        self.drain()
        for graph, _, _ in self.target_graphs.values():
            graph.reset()
        self.target_graphs.clear()
        torch.npu.synchronize()


@pytest.fixture(autouse=True)
def native_operators():
    torch.npu.set_device(0)
    assert enable_custom_op(), "Matching native Lookup and resident SFA bindings are required"
    assert hasattr(torch.ops._C_ascend, "dsa_lookup_prepare_plan")


@pytest.mark.parametrize("packed", [False, True], ids=["bf16", "c8-packed"])
@pytest.mark.parametrize("graph_mode", [False, True], ids=["eager", "full-graph"])
def test_three_request_batch_prefetch_acceptance_writeback_and_fresh_get(packed, graph_mode):
    """Different request widths/acceptance, two owner replacements and descriptor PUT-to-GET integrity."""
    case = _BatchCase(packed)
    steps = (
        (("A", "B", "C"), (125, 254, 383), (4, 3, 1), (0, 1, 1)),
        (("C", "A", "B"), (384, 125, 255), (2, 4, 2), (2, 3, 1)),
        (("B", "D", "A"), (256, 127, 128), (4, 4, 2), (4, 1, 2)),
        (("D", "B", "E"), (128, 260, 126), (3, 2, 4), (3, 2, 2)),
    )
    with case.contexts():
        try:
            for iteration, (owners, prefixes, widths, accepted) in enumerate(steps):
                case.prepare(owners, prefixes, widths, accepted, iteration)
                case.planner.prediction_targets = frozenset((NAMES[2],))
                case.execute(case.target, graph_mode)
                case.check_attention(case.row_requests, [case.tokens] * case.rows)
                case.commit()
                case.check_fresh_get(graph_mode)
            assert set(case.seeds) == {"A", "B", "C", "D", "E"}
            assert case.owner_pools["D"] == case.owner_pools["C"]
            assert case.owner_pools["E"] == case.owner_pools["A"]
            assert case.backend.stats["hidden_state_gather_calls"] > 0
            assert case.backend.stats["indexshare_gather_calls"] > 0
            assert case.backend.stats["hidden_state_get_descriptors"] > 0
            assert case.backend.stats["indexshare_get_descriptors"] > 0
            assert not case.followers.pending and not case.hidden.pending
            if graph_mode:
                first, second = case.target_replays[:2]
                assert first["rows"] == second["rows"] == 8
                assert first["owners"] != second["owners"] and first["widths"] != second["widths"]
                assert first["pool_ids"] != second["pool_ids"]
                assert first["graph"] == second["graph"]
                assert first["outputs"] == second["outputs"] and first["ready"] == second["ready"]
                assert len(case.target_graphs) == 3  # Actual total-row buckets: 8, 10 and 9.
        finally:
            case.close()


@pytest.mark.parametrize("packed", [False, True], ids=["bf16", "c8-packed"])
@pytest.mark.parametrize("graph_mode", [False, True], ids=["eager", "full-graph"])
@pytest.mark.parametrize("failure", ["host-page", "wait"], ids=["invalid-host-page", "wait-completion-error"])
def test_failed_put_preserves_dirty_and_rejects_same_step_publication(packed, graph_mode, failure):
    """A failed accepted writeback must fail before this step's publication boundary."""
    case = _BatchCase(packed)
    published = MagicMock()
    with case.contexts():
        try:
            case.prepare(("A", "B", "C"), (127, 254, 383), (4, 3, 1), (1, 2, 1), 0)
            case.planner.prediction_targets = frozenset((NAMES[2],))
            case.execute(case.target, graph_mode)
            case.check_attention(case.row_requests, [case.tokens] * case.rows)
            dirty_before = case.manager.tail_dirty.clone()
            remote_before = case.backend.remote_pool.clone()
            host_blocks = case.manager.tail_host_blocks.clone()
            assert bool(dirty_before.cpu().any())
            sampled = torch.full((POOLS, VERIFY), -1, dtype=torch.int32, device="npu")
            for request, accepted in enumerate(case.accepted):
                sampled[request, :accepted].fill_(42)
            if failure == "host-page":
                # C's accepted page is logical page two / even tail parity.
                case.manager.tail_host_blocks[case.pool_ids[2] - 1, 0] = POOLS * PAGES_PER_POOL
            original_wait = case.backend.primitive.send_wait

            def wait(*args):
                output = original_wait(*args)
                if failure == "wait":
                    # Inject a completion failure after real device PUT/Wait
                    # submission. Already-copied bytes cannot be rolled back;
                    # the context must retain dirty state and reject the step.
                    case.backend.primitive.workspace.error_code.fill_(-52)
                return output

            with (
                patch.object(case.backend.primitive, "send_wait", side_effect=wait) as waited,
                pytest.raises(RuntimeError, match="poisoned"),
            ):
                case.manager.writeback_completed_blocks(SimpleNamespace(num_decodes=POOLS), sampled)
                published(sampled)
            torch.npu.synchronize()
            waited.assert_called_once()
            published.assert_not_called()
            assert case.manager.tail_writeback_done is None
            assert case.backend.stats["put_descriptors"] == 0
            assert case.backend.stats["put_bytes"] == 0
            torch.testing.assert_close(case.manager.tail_dirty.cpu(), dirty_before.cpu(), atol=0, rtol=0)
            if failure == "host-page":
                torch.testing.assert_close(case.backend.remote_pool.cpu(), remote_before.cpu(), atol=0, rtol=0)
            case.manager.tail_host_blocks.copy_(host_blocks)
            with pytest.raises(RuntimeError, match="poisoned"):
                case.manager.writeback_completed_blocks(SimpleNamespace(num_decodes=POOLS), sampled)
                published(sampled)
            published.assert_not_called()
            torch.testing.assert_close(case.manager.tail_dirty.cpu(), dirty_before.cpu(), atol=0, rtol=0)
            guarded = case.backend.guard_attention_output(torch.ones((POOLS, 16, 512), device="npu"))
            assert not guarded.cpu().any()
        finally:
            case.close()


@pytest.mark.parametrize("packed", [False, True], ids=["bf16", "c8-packed"])
def test_put_graph_dynamic_acceptance_updates_descriptors_wait_and_dirty(packed):
    """Replay the direct PUT ABI with stable inputs and device-updated accepted lengths.

    These are independent complete-page snapshots for the transfer ABI. The
    multi-request test above separately establishes a continuous acceptance
    timeline through real target Lookup, prefetch and resident attention.
    """
    case = _TailCase(packed)
    backend, manager = case.backend, case.manager
    layer_name = manager.offload_layer_names[0]
    caches = manager.topk_buffers_k[0], manager.topk_buffers_v[0]
    sampled = torch.full((1, VERIFY), -1, dtype=torch.int32, device="npu")
    manager.tail_tags.fill_(-1)
    manager.tail_valid.zero_()
    manager.tail_dirty.zero_()
    manager.tail_request_pools.fill_(0)
    manager.tail_host_blocks.fill_(-1)
    manager.tail_host_blocks[0, 0] = REMOTE_PAGE_TABLE[0]
    for plane, cache in enumerate(caches):
        if cache.numel():
            manager.tail_tags[plane, 0, 0, 0] = 0
            manager.tail_valid[plane, 0, 0, 0].fill_(1)

    def update(prefix, accepted, seed):
        manager.tail_confirmed.fill_(prefix)
        sampled.fill_(-1)
        sampled[:, :accepted].fill_(42)
        manager.tail_dirty.zero_()
        payload = _payload(range(PAGE), seed, packed)
        for plane, (cache, source) in enumerate(zip(caches, payload)):
            if cache.numel():
                manager.tail_dirty[plane, 0, 0, 0] = 1
                cache[0, -3 * PAGE : -2 * PAGE].copy_(source.to("npu"))
        return payload

    def put():
        # Configuration and all synchronizing host checks stay outside this
        # capture. The direct backend path launches only device operations.
        backend.writeback_completed_blocks(
            manager.tail_tags,
            manager.tail_valid,
            manager.tail_dirty,
            manager.tail_request_pools,
            manager.tail_host_blocks,
            manager.tail_confirmed,
            sampled,
            1,
            PAGE,
        )

    def addresses():
        return tuple(
            tensor.data_ptr()
            for tensor in (
                sampled,
                manager.tail_tags,
                manager.tail_valid,
                manager.tail_dirty,
                manager.tail_request_pools,
                manager.tail_host_blocks,
                manager.tail_confirmed,
                backend.remote_pool,
                backend.put_counters,
                backend._writeback_geometry,
                backend._writeback_snapshot,
                *backend.primitive.local_regions,
                *vars(backend.primitive.workspace).values(),
            )
        )

    update(PAGE - 1, 0, 1)
    put()
    torch.npu.synchronize()
    backend.check_step()
    graph = torch.npu.NPUGraph()
    try:
        # No auxiliary stream is joined here: PUT and its Wait are captured on
        # the same stream, including the initial empty descriptor batch.
        with torch.npu.graph(graph):
            put()
        frozen = addresses()
        backend.put_counters.zero_()
        descriptors = 0
        byte_count = 0
        planes = 1 if packed else 2
        bytes_per_page = PAGE * sum(cache.shape[-1] * cache.element_size() for cache in caches)
        steps = ((127, 0), (127, 1), (126, 1), (126, 2), (125, 3), (124, 4), (127, 0), (124, 4))
        for step, (prefix, accepted) in enumerate(steps):
            payload = update(prefix, accepted, step + 2)
            complete = prefix + accepted >= PAGE
            graph.replay()
            torch.npu.synchronize()
            backend.check_step()
            actual = planes if complete else 0
            descriptors += actual
            byte_count += bytes_per_page if complete else 0
            assert backend.primitive.workspace.io_nums.cpu().tolist() == [actual, 0]
            assert backend.primitive.workspace.wait_out.cpu().tolist() == [actual]
            assert backend.stats["put_calls"] == step + 1
            assert backend.stats["put_descriptors"] == descriptors
            assert backend.stats["put_bytes"] == byte_count
            for plane, (cache, source) in enumerate(zip(caches, payload)):
                if cache.numel():
                    assert int(manager.tail_dirty[plane, 0, 0, 0].cpu()) == int(not complete)
                    if complete:
                        case.expected_remote[plane][REMOTE_PAGE_TABLE[0]].copy_(source)
            for remote, expected in zip(backend.remote_caches(layer_name), case.expected_remote):
                torch.testing.assert_close(remote.cpu(), expected, atol=0, rtol=0)
            assert addresses() == frozen
    finally:
        graph.reset()
        manager.kvio_stream.synchronize()
        torch.npu.synchronize()
