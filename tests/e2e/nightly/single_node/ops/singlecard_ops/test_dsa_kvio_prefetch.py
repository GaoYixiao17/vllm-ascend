# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Real Lookup/reconcile, shared KVIO GET and resident SFA with explicit predictions.

Predicted token IDs are deliberate inputs, allowing exact hit/fallback counts.
The online model cases separately exercise hidden-state prediction arithmetic.
No MemFabric allocation or native RDMA transport participates in these tests.
"""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401

import vllm_ascend.ops  # noqa: F401 - initialize custom operators before attention imports
from vllm_ascend.attention.sfa_kv_offload import DeviceOperator
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import dsa_plan_backend, dsa_prefetch
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import DsaPlanBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_prefetch import (
    DsaHiddenStatePrefetch,
    DsaIndexSharePrefetch,
    _PendingPrediction,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import NativeUrmaStorage
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager
from vllm_ascend.ops.triton.sparse_offload_plan import resident_plan_inputs
from vllm_ascend.utils import enable_custom_op

PAGE = 128
TOPK = 2048
CONTROL = 2080
RESIDENT = 8192
REMOTE_PAGES = (7, 5, 3, 1, 6, 4, 2, 0)
NAMES = tuple(f"model.layers.{index}.self_attn" for index in (2, 3, 6, 7))


class _PrefetchCase:
    def __init__(self, packed, rows):
        self.packed, self.rows = packed, rows
        self.dtype, self.kw, self.vw = (torch.int8, 656, 0) if packed else (torch.bfloat16, 512, 64)
        self.slots, self.stride = RESIDENT + rows * TOPK, RESIDENT + rows * TOPK + 3 * PAGE
        self.keys = [torch.zeros((1, self.stride, self.kw), dtype=self.dtype, device="npu") for _ in NAMES]
        self.values = [torch.zeros((1, self.stride, self.vw), dtype=self.dtype, device="npu") for _ in NAMES]
        host_keys = [torch.zeros((len(REMOTE_PAGES), PAGE, self.kw), dtype=self.dtype) for _ in NAMES]
        host_values = [torch.zeros((len(REMOTE_PAGES), PAGE, self.vw), dtype=self.dtype) for _ in NAMES]
        self.backend = NativeUrmaStorage(list(NAMES), self.keys, self.values, host_keys, host_values, max_rows=rows)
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
            geometry=(rows, self.slots, self.stride),
            pool_capacity=1,
            max_num_topk_rows=rows,
            layer_names=list(NAMES),
            topk_buffers_k=self.keys,
            topk_buffers_v=self.values,
            tp_rank=0,
            async_maintain=False,
            device=torch.device("npu:0"),
        )
        self.planner.prediction_targets = frozenset((NAMES[2],))
        self.planner.assign_npu_request_pools(["original"])
        self.manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
        self.manager.lookup_backend, self.manager.block_size = "turbo_lookup", PAGE
        self.manager.max_num_topk_rows = rows
        self.manager.offload_layer_names = list(NAMES)
        self.manager.layer_name_to_offload_id = {name: index for index, name in enumerate(NAMES)}
        self.manager.topk_buffers_k, self.manager.topk_buffers_v = self.keys, self.values
        self.manager.native_storage, self.manager.plan_backend = self.backend, self.planner
        self.manager.kvio_stream = torch.npu.Stream()
        self.manager.sparse_kv_offload_config = SimpleNamespace(use_gather_sfa=True)
        self.followers = DsaIndexSharePrefetch(self.manager)
        # Supply explicit prediction IDs to the actual transfer/consume path.
        # Initializing the model's projection weights is outside this fixture.
        self.hidden = DsaHiddenStatePrefetch.__new__(DsaHiddenStatePrefetch)
        self.hidden.manager, self.hidden.pairs = self.manager, {NAMES[0]: NAMES[2]}
        self.hidden.stream, self.hidden.transfer_stream = torch.npu.Stream(), torch.npu.Stream()
        self.hidden.pending = {}
        self.hidden.targets = {
            NAMES[2]: SimpleNamespace(
                layer_id=2, consumer_plan=torch.empty((rows, 1, CONTROL + 16), dtype=torch.int16, device="npu")
            )
        }
        self.leader_ready = [torch.empty((rows, 1, CONTROL + 16), dtype=torch.int16, device="npu") for _ in range(2)]
        self.actual = torch.full((rows, TOPK), -1, dtype=torch.int32, device="npu")
        self.predicted = torch.full_like(self.actual, -1)
        self.request_ids = torch.ones(1, dtype=torch.int64, device="npu")
        self.sequence = torch.tensor([1024 + rows], dtype=torch.int32, device="npu")
        self.cumulative = torch.tensor([rows], dtype=torch.int32, device="npu")
        self.remote_table = torch.tensor([REMOTE_PAGES], dtype=torch.int32, device="npu")
        self.query = torch.full((rows, 16, 512), 1 / 32, dtype=torch.bfloat16, device="npu")
        self.rope = torch.full((rows, 16, 64), 1 / 64, dtype=torch.bfloat16, device="npu")
        self.impl = SimpleNamespace(scale=576**-0.5, sfa_qsfa_tile_size=PAGE, qk_rope_head_dim=64)
        self.context = SimpleNamespace(capturing=False)
        self.snapshots = {
            name: torch.empty((rows, 1, CONTROL + 16), dtype=torch.int16, device="npu")
            for name in ("predicted", "reconciled", "master", "source_master", "source_ready", "follower3")
        }
        self.observed = [torch.empty_like(tensor) for tensor in self.keys]
        self.observed_values = [torch.empty_like(tensor) for tensor in self.values]
        self.outputs = {}
        self.plans = {}

    def contexts(self):
        stack = ExitStack()
        stack.enter_context(patch.object(dsa_plan_backend, "get_forward_context", return_value=self.context))
        stack.enter_context(patch.object(dsa_plan_backend, "is_forward_context_available", return_value=True))
        stack.enter_context(patch.object(dsa_prefetch, "get_forward_context", return_value=self.context))
        stack.enter_context(patch.object(dsa_prefetch, "wait_for_kv_layer_from_connector"))
        return stack

    def reset_state(self):
        for state in self.planner.npu_states.values():
            state.index.fill_(-1)
            state.reverse.fill_(-1)
            state.free_slots.copy_(self.planner.npu_initial_free_slots.expand_as(state.free_slots))
            state.free_head.zero_()
        for tensor in (*self.keys, *self.values):
            tensor.zero_()

    def payload(self, seed):
        self.references = []
        for layer, name in enumerate(NAMES):
            tokens = torch.arange(len(REMOTE_PAGES) * PAGE).reshape(len(REMOTE_PAGES), PAGE, 1)
            if self.packed:
                key = torch.zeros((len(REMOTE_PAGES), PAGE, self.kw), dtype=self.dtype)
                key[..., :512] = ((tokens + layer + seed).remainder(19) - 9).to(self.dtype)
                key[..., 512:640].view(torch.bfloat16).copy_(
                    ((tokens + layer + seed).remainder(23) / 128).expand(-1, -1, 64)
                )
                key[..., 640:].view(torch.float32).fill_(1)
            else:
                key = (
                    (
                        torch.arange(len(REMOTE_PAGES) * PAGE * self.kw)
                        .reshape(len(REMOTE_PAGES), PAGE, self.kw)
                        .remainder(37)
                        + layer * 7
                        + seed
                    )
                    / 128
                ).to(self.dtype)
            value = ((tokens + layer + seed).remainder(29) / 128).to(self.dtype).expand(-1, -1, self.vw).contiguous()
            self.references.append((key, value))
            for actual, expected in zip(self.backend.remote_caches(name), (key, value)):
                actual.copy_(expected.to(actual.device))

    def inputs(self, mode, count, shift):
        actual, predicted = (
            torch.full((self.rows, TOPK), -1, dtype=torch.int32),
            torch.full((self.rows, TOPK), -1, dtype=torch.int32),
        )
        self.actual_tokens, self.predicted_tokens = [], []
        for row in range(self.rows):
            width = (
                count
                if row == 0
                else (max(count - 1, 1) if row == 1 else (min(count, 2) if row == 2 else min(count, 1)))
            )
            exact = [row * 256 + shift + token for token in (0, 2, 127, 128, 144)[:width]]
            candidates = (
                (exact if mode == "correct" else exact[: min(2, width)])
                if mode != "wrong"
                else [row * 256 + 200, row * 256 + 201]
            )
            if mode == "empty":
                candidates = []
            actual[row, : len(exact)] = torch.tensor(exact, dtype=torch.int32)
            predicted[row, : len(candidates)] = torch.tensor(candidates, dtype=torch.int32)
            self.actual_tokens.append(exact)
            self.predicted_tokens.append(candidates)
        self.actual.copy_(actual.to(self.actual.device))
        self.predicted.copy_(predicted.to(self.predicted.device))

    def prediction(self, after_event=None):
        # Match production's prediction fork. A capture may only join streams
        # that participated in that same graph, including hidden._join_pending.
        self.hidden.stream.wait_event(torch.npu.current_stream().record_event())
        with torch.npu.stream(self.hidden.stream):
            plan = self.planner.prepare_npu_prediction_plan(
                NAMES[2], self.predicted, self.cumulative, self.request_ids, self.sequence, self.remote_table
            )
            event = self.hidden.stream.record_event()
        for tensor in (self.predicted, self.cumulative, self.request_ids, self.sequence, self.remote_table):
            tensor.record_stream(self.hidden.stream)
        self.hidden.pending[NAMES[2]] = _PendingPrediction(
            event, plan, self.planner._capture_generation(), plan_ready=event
        )
        self.hidden.submit_transfer(NAMES[0], after_event)

    def sfa(self, layer, plan, ready, key=None, value=None):
        indices, table = resident_plan_inputs(plan.topk, ready, plan.block_table, CONTROL)
        key = self.keys[layer] if key is None else key
        value = self.values[layer] if value is None else value
        return DeviceOperator.execute_sparse_flash_attention_process(
            self.impl,
            self.query,
            self.rope,
            (key.reshape(-1, PAGE, 1, self.kw), value.reshape(self.stride // PAGE, PAGE, 1, self.vw)),
            indices,
            None,
            plan.common_inputs.full_q_actual_seq,
            self.planner.npu_qsfa_cache_lengths[: self.rows],
            block_table=table,
        )

    def run(self, cold=True):
        """Exercise two groups and two prefetch streams through one real workspace."""
        if cold:
            self.reset_state()
        source = self.planner.prepare_npu_fused_plan(
            NAMES[0], self.actual, self.cumulative, self.request_ids, self.sequence, self.remote_table
        )
        self.snapshots["source_master"].copy_(source.membership)
        ready = self.manager.gather_kv(NAMES[0], source, source.membership, consumer_plan=self.leader_ready[0])
        self.snapshots["source_ready"].copy_(ready)
        self.planner.finish_npu_fused_layer(NAMES[0], source)
        done = self.followers.submit_group(NAMES[0], source)
        self.prediction(done)
        follower = self.followers.consume(NAMES[1], source)
        self.snapshots["follower3"].copy_(follower)
        self.observed[1].copy_(self.keys[1])
        self.observed_values[1].copy_(self.values[1])
        self.planner.finish_npu_fused_layer(NAMES[1], source)
        formal = self.planner.prepare_npu_fused_plan(
            NAMES[2], self.actual, self.cumulative, self.request_ids, self.sequence, self.remote_table
        )
        membership = self.hidden.consume(NAMES[2], formal)
        self.snapshots["predicted"].copy_(self.hidden.targets[NAMES[2]].consumer_plan)
        self.snapshots["reconciled"].copy_(membership)
        self.snapshots["master"].copy_(formal.membership)
        ready = self.manager.gather_kv(NAMES[2], formal, membership, consumer_plan=self.leader_ready[1])
        self.outputs[2] = self.sfa(2, formal, ready)
        self.planner.finish_npu_fused_layer(NAMES[2], formal)
        self.followers.submit_group(NAMES[2], formal)
        follower = self.followers.consume(NAMES[3], formal)
        self.outputs[3] = self.sfa(3, formal, follower)
        for layer in (0, 2, 3):
            self.observed[layer].copy_(self.keys[layer])
            self.observed_values[layer].copy_(self.values[layer])
        self.planner.finish_npu_fused_layer(NAMES[3], formal)
        self.plans = {0: source, 1: source, 2: formal, 3: formal}

    def check(self):
        torch.npu.synchronize()
        self.backend.check_step()
        route = slice(CONTROL - TOPK, CONTROL)
        predicted = self.hidden.targets[NAMES[2]].consumer_plan
        torch.testing.assert_close(predicted.cpu(), self.snapshots["predicted"].cpu(), atol=0, rtol=0)
        torch.testing.assert_close(
            self.plans[0].membership.cpu(), self.snapshots["source_master"].cpu(), atol=0, rtol=0
        )
        torch.testing.assert_close(self.plans[2].membership.cpu(), self.snapshots["master"].cpu(), atol=0, rtol=0)
        private = (self.leader_ready[0], self.leader_ready[1], predicted, self.followers.consumer_plans[0])
        assert len({tensor.data_ptr() for tensor in private}) == 4
        assert all(tensor.data_ptr() != self.backend.consumer_plan.data_ptr() for tensor in private)
        reconciled = self.snapshots["reconciled"].cpu()[:, 0, route]
        expected_hits = sum(
            len(set(exact) & set(candidates)) for exact, candidates in zip(self.actual_tokens, self.predicted_tokens)
        )
        assert int((reconciled > 0).sum()) == expected_hits
        assert int((reconciled < 0).sum()) == sum(map(len, self.actual_tokens)) - expected_hits
        for layer in range(len(NAMES)):
            ready = (
                self.snapshots["source_ready"]
                if layer == 0
                else self.snapshots["follower3"]
                if layer == 1
                else self.leader_ready[1]
                if layer == 2
                else self.followers.consumer_plans[0]
            )
            gold_key, gold_value = torch.zeros_like(self.keys[layer]), torch.zeros_like(self.values[layer])
            codes = ready.cpu()[:, 0, route]
            for row, exact in enumerate(self.actual_tokens):
                for rank, token in enumerate(exact):
                    slot = int(codes[row, rank]) - 1
                    assert 0 <= slot < self.stride
                    physical = REMOTE_PAGES[token // PAGE]
                    for observed, reference, gold in zip(
                        (self.observed[layer], self.observed_values[layer]),
                        self.references[layer],
                        (gold_key, gold_value),
                    ):
                        if not observed.numel():
                            continue
                        expected = reference[physical, token % PAGE]
                        torch.testing.assert_close(observed[0, slot].cpu(), expected, atol=0, rtol=0)
                        gold[0, slot].copy_(expected.to(gold.device))
            if layer in self.outputs:
                expected = self.sfa(layer, self.plans[layer], ready, gold_key, gold_value)
                torch.testing.assert_close(self.outputs[layer].cpu(), expected.cpu(), atol=0, rtol=0)
        assert not self.followers.pending and not self.hidden.pending
        total, predicted_count = sum(map(len, self.actual_tokens)), sum(map(len, self.predicted_tokens))
        planes = 1 if self.packed else 2
        return {
            "demand_get_descriptors": (2 * total - expected_hits) * planes,
            "hidden_state_get_descriptors": predicted_count * planes,
            "indexshare_get_descriptors": 2 * total * planes,
        }

    def drain(self):
        self.hidden.drain()
        self.followers.drain()
        self.manager.kvio_stream.synchronize()


@pytest.fixture(autouse=True)
def native_operators():
    torch.npu.set_device(0)
    assert enable_custom_op(), "Matching native Lookup/SFA bindings are required"
    assert hasattr(torch.ops._C_ascend, "dsa_lookup_prepare_plan")


@pytest.mark.parametrize("packed", [False, True], ids=["bf16", "c8-packed"])
@pytest.mark.parametrize("rows", [1, 4], ids=["decode", "mtp-verify"])
@pytest.mark.parametrize("graph_mode", [False, True], ids=["eager", "graph"])
def test_explicit_prediction_hits_fallback_private_plans_and_dynamic_replay(packed, rows, graph_mode):
    case = _PrefetchCase(packed, rows)
    graph = None
    with case.contexts():
        try:
            case.payload(1)
            case.inputs("partial", 5, 0)
            case.run()
            case.check()
            if graph_mode:
                graph = torch.npu.NPUGraph()
                case.context.capturing = True
                with torch.npu.graph(graph), ExitStack() as finalizers:
                    case.context._graph_capture_finalizers = finalizers
                    finalizers.callback(case.hidden._join_pending)
                    case.run()
                case.context.capturing = False
            case.backend.device_counters.zero_()
            case.backend.prefetch_counters.zero_()
            totals = {
                name: 0
                for name in ("demand_get_descriptors", "hidden_state_get_descriptors", "indexshare_get_descriptors")
            }
            addresses = tuple(tensor.data_ptr() for tensor in vars(case.backend.primitive.workspace).values())
            for step, (mode, count) in enumerate(
                (("partial", 5), ("wrong", 5), ("correct", 5), ("partial", 3), ("empty", 5))
            ):
                case.payload(step + 2)
                case.inputs(mode, count, step)
                graph.replay() if graph is not None else case.run()
                for name, value in case.check().items():
                    totals[name] += value
                stats = case.backend.stats
                assert {name: stats[name] for name in totals} == totals
                assert stats["demand_gather_calls"] == stats["indexshare_gather_calls"] == 2 * (step + 1)
                assert stats["hidden_state_gather_calls"] == step + 1
                assert (
                    tuple(tensor.data_ptr() for tensor in vars(case.backend.primitive.workspace).values()) == addresses
                )
        finally:
            if graph is not None:
                graph.reset()
            case.drain()


@pytest.mark.parametrize("packed", [False, True], ids=["bf16", "c8-packed"])
def test_cancel_prediction_then_reuse_pool_reads_only_new_payload(packed):
    case = _PrefetchCase(packed, 4)
    with case.contexts():
        try:
            case.payload(3)
            case.inputs("correct", 5, 0)
            case.prediction()
            # Join actual outstanding GET before the same physical pool row
            # changes ownership. Do not clear hot bytes to hide stale reuse.
            case.drain()
            case.planner.assign_npu_request_pools(["replacement"])
            case.payload(19)
            case.inputs("empty", 5, 2)
            case.backend.device_counters.zero_()
            case.backend.prefetch_counters.zero_()
            case.run(cold=False)
            expected = case.check()
            assert case.backend.stats["hidden_state_get_descriptors"] == 0
            assert case.backend.stats["demand_get_descriptors"] == expected["demand_get_descriptors"]
        finally:
            case.drain()
