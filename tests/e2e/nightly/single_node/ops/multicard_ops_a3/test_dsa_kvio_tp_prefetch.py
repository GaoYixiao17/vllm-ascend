# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Real prefetch Lookup/GET/resident-SFA across independent TP mappings.

The 36-case matrix is TP2/4/8 x hidden/indexshare/dual x eager/native graph
x BF16/packed C8. Each case rotates rank-specific prediction hits/misses,
changes CPU source bytes and device descriptor counts, reuses a request pool
without clearing hot bytes, then reads owner-only accepted cross-page PUTs.
Prediction IDs are explicit; model projection arithmetic and real RDMA are
outside this device integration test.
"""

import json
import traceback
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.multicard_ops_a3.test_dsa_kvio_tp2 import (
    GROUP_TIMEOUT,
    _payload,
    _run_workers,
)
from tests.e2e.nightly.single_node.ops.singlecard_ops import test_dsa_kvio_prefetch as singlecard
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import DsaPlanBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_backend import KVIOBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_shared_store import KVIOSharedStore
from vllm_ascend.utils import enable_custom_op

PAGE, TOPK, CONTROL = singlecard.PAGE, singlecard.TOPK, singlecard.CONTROL
NAMES, REMOTE_PAGES = singlecard.NAMES, singlecard.REMOTE_PAGES
ROWS = 4
PREDICTIONS = ("correct", "partial", "wrong", "empty")
COUNTERS = ("demand_get_descriptors", "hidden_state_get_descriptors", "indexshare_get_descriptors")


def _cold_bytes(packed):
    dtype, width = (torch.int8, 656) if packed else (torch.bfloat16, 576)
    return len(NAMES) * len(REMOTE_PAGES) * PAGE * width * dtype.itemsize


class _TPPrefetchCase(singlecard._PrefetchCase):
    def __init__(self, rank, world_size, store, packed, prefetch):
        self.rank, self.world_size, self.store = rank, world_size, store
        self.use_hidden = prefetch in ("hidden", "dual")
        self.use_indexshare = prefetch in ("indexshare", "dual")
        device = torch.device(f"npu:{rank}")

        def backend(*args, **kwargs):
            return KVIOBackend(*args, **kwargs, shared_store=store)

        def planner(*args, **kwargs):
            return DsaPlanBackend(*args, **{**kwargs, "tp_rank": rank, "device": device})

        # Reuse the established single-card geometry and native fixtures. Only
        # the cold allocation and per-process planner device differ for TP.
        with (
            patch.object(singlecard, "KVIOBackend", side_effect=backend),
            patch.object(singlecard, "DsaPlanBackend", side_effect=planner),
        ):
            super().__init__(packed, ROWS)
        self.planner.prediction_targets = frozenset((NAMES[2],)) if self.use_hidden else frozenset()
        manager = self.manager
        manager.tp_rank, manager.tp_size = rank, world_size
        manager.tp_group = SimpleNamespace(cpu_group=dist.group.WORLD)
        manager.num_layers, manager.npu_pool_capacity = len(NAMES), 1
        manager.k_caches_cpu = [self.backend.remote_caches(name)[0] for name in NAMES]
        manager.v_caches_cpu = [self.backend.remote_caches(name)[1] for name in NAMES]
        manager.addr_k_bases = [cache.data_ptr() for cache in self.keys]
        manager.addr_v_bases = [cache.data_ptr() for cache in self.values]
        manager.gvas_k_bases = [self.backend.remote_address(name, 0) for name in NAMES]
        manager.gvas_v_bases = [self.backend.remote_address(name, 1) for name in NAMES]
        manager._initialize_tail_pages(device)
        self.demand_followers = [torch.empty_like(self.leader_ready[0]) for _ in range(2)]
        self.ready_by_layer = [None] * len(NAMES)
        self.replays = 0

    def payload(self, seed):
        """Only TP0 changes the shared bytes; every rank computes its CPU oracle."""
        self.references = []
        for layer, name in enumerate(NAMES):
            planes = []
            for plane, width in enumerate((self.kw, self.vw)):
                source = torch.stack(
                    [_payload(self.packed, width, seed + layer * 13 + plane * 7 + page) for page in REMOTE_PAGES]
                )
                planes.append(source)
                if self.rank == 0:
                    self.backend.remote_caches(name)[plane].copy_(source)
            self.references.append(planes)
        dist.barrier()

    def reset_lookup(self):
        # Keep hot bytes intact so CPU updates and request reuse cannot pass by
        # observing zero-filled memory instead of performing a real GET.
        for state in self.planner.npu_states.values():
            state.index.fill_(-1)
            state.reverse.fill_(-1)
            state.free_slots.copy_(self.planner.npu_initial_free_slots.expand_as(state.free_slots))
            state.free_head.zero_()

    def follower(self, layer, plan, ordinal):
        if self.use_indexshare:
            return self.followers.consume(NAMES[layer], plan)
        return self.manager.gather_kv(NAMES[layer], plan, plan.membership, consumer_plan=self.demand_followers[ordinal])

    def observe(self, layer, plan, ready):
        self.ready_by_layer[layer] = ready
        self.outputs[layer] = self.sfa(layer, plan, ready)
        self.observed[layer].copy_(self.keys[layer])
        self.observed_values[layer].copy_(self.values[layer])

    def run(self):
        source = self.planner.prepare_npu_fused_plan(
            NAMES[0], self.actual, self.cumulative, self.request_ids, self.sequence, self.remote_table
        )
        self.snapshots["source_master"].copy_(source.membership)
        ready = self.manager.gather_kv(NAMES[0], source, source.membership, consumer_plan=self.leader_ready[0])
        self.snapshots["source_ready"].copy_(ready)
        self.observe(0, source, ready)
        self.planner.finish_npu_fused_layer(NAMES[0], source)
        done = self.followers.submit_group(NAMES[0], source) if self.use_indexshare else None
        if self.use_hidden:
            self.prediction(done)
        follower = self.follower(1, source, 0)
        self.snapshots["follower3"].copy_(follower)
        self.observe(1, source, follower)
        self.planner.finish_npu_fused_layer(NAMES[1], source)
        formal = self.planner.prepare_npu_fused_plan(
            NAMES[2], self.actual, self.cumulative, self.request_ids, self.sequence, self.remote_table
        )
        membership = self.hidden.consume(NAMES[2], formal) if self.use_hidden else formal.membership
        if self.use_hidden:
            self.snapshots["predicted"].copy_(self.hidden.targets[NAMES[2]].consumer_plan)
        self.snapshots["reconciled"].copy_(membership)
        self.snapshots["master"].copy_(formal.membership)
        ready = self.manager.gather_kv(NAMES[2], formal, membership, consumer_plan=self.leader_ready[1])
        self.observe(2, formal, ready)
        self.planner.finish_npu_fused_layer(NAMES[2], formal)
        if self.use_indexshare:
            self.followers.submit_group(NAMES[2], formal)
        follower = self.follower(3, formal, 1)
        self.observe(3, formal, follower)
        self.planner.finish_npu_fused_layer(NAMES[3], formal)
        self.plans = {0: source, 1: source, 2: formal, 3: formal}

    def check(self):
        torch.npu.synchronize()
        self.manager._check_kvio_tp_step("prefetch SFA output publication")
        for plan, snapshot in ((self.plans[0], "source_master"), (self.plans[2], "master")):
            torch.testing.assert_close(plan.membership.cpu(), self.snapshots[snapshot].cpu(), atol=0, rtol=0)
        route = slice(CONTROL - TOPK, CONTROL)
        hits = (
            sum(len(set(a) & set(b)) for a, b in zip(self.actual_tokens, self.predicted_tokens))
            if self.use_hidden
            else 0
        )
        reconciled = self.snapshots["reconciled"].cpu()[:, 0, route]
        total = sum(map(len, self.actual_tokens))
        assert int((reconciled > 0).sum()) == hits
        assert int((reconciled < 0).sum()) == total - hits
        private = [*self.leader_ready]
        if self.use_indexshare:
            private.append(self.followers.consumer_plans[0])
        else:
            private.extend(self.demand_followers)
        if self.use_hidden:
            predicted = self.hidden.targets[NAMES[2]].consumer_plan
            torch.testing.assert_close(predicted.cpu(), self.snapshots["predicted"].cpu(), atol=0, rtol=0)
            private.append(predicted)
        assert len({tensor.data_ptr() for tensor in private}) == len(private)
        assert all(tensor.data_ptr() != self.backend.consumer_plan.data_ptr() for tensor in private)
        for layer in range(len(NAMES)):
            # The first follower buffer may have been reused by the second
            # group, so validate its snapshot captured before that reuse.
            ready = self.snapshots["follower3"] if layer == 1 else self.ready_by_layer[layer]
            gold_key, gold_value = torch.zeros_like(self.keys[layer]), torch.zeros_like(self.values[layer])
            codes = ready.cpu()[:, 0, route]
            for row, exact in enumerate(self.actual_tokens):
                for ordinal, token in enumerate(exact):
                    slot = int(codes[row, ordinal]) - 1
                    assert 0 <= slot < self.stride
                    for observed, reference, gold in zip(
                        (self.observed[layer], self.observed_values[layer]),
                        self.references[layer],
                        (gold_key, gold_value),
                    ):
                        if observed.numel():
                            expected = reference[REMOTE_PAGES[token // PAGE], token % PAGE]
                            torch.testing.assert_close(observed[0, slot].cpu(), expected, atol=0, rtol=0)
                            gold[0, slot].copy_(expected.to(gold.device))
            expected = self.sfa(layer, self.plans[layer], ready, gold_key, gold_value)
            torch.testing.assert_close(self.outputs[layer].cpu(), expected.cpu(), atol=0, rtol=0)
        assert not self.hidden.pending and not self.followers.pending
        planes = 1 if self.packed else 2
        return {
            "demand_get_descriptors": ((2 if self.use_indexshare else 4) * total - hits) * planes,
            "hidden_state_get_descriptors": sum(map(len, self.predicted_tokens)) * planes if self.use_hidden else 0,
            "indexshare_get_descriptors": 2 * total * planes if self.use_indexshare else 0,
        }

    def addresses(self):
        tensors = [*self.keys, *self.values, *self.leader_ready, *self.demand_followers]
        tensors.extend(vars(self.backend.primitive.workspace).values())
        tensors.extend((self.backend.error_latch, self.backend.device_counters, self.backend.prefetch_counters))
        tensors.extend(self.outputs.values())
        return self.store.device_address, tuple(tensor.data_ptr() for tensor in tensors)

    def owner_put(self):
        """Accept exactly the boundary row: two dirty pages become complete."""
        manager = self.manager
        manager.tail_request_pools.zero_()
        manager.tail_host_blocks.copy_(torch.tensor([[REMOTE_PAGES[0], REMOTE_PAGES[1]]], device=self.actual.device))
        manager.tail_confirmed.fill_(2 * PAGE - 2)
        for layer in range(len(NAMES)):
            for plane, cache in enumerate((self.keys[layer], self.values[layer])):
                if not cache.numel():
                    continue
                for parity in range(2):
                    seed = 191 + layer * 17 + plane * 7 + parity
                    local = _payload(self.packed, cache.shape[-1], seed + self.rank * 113)
                    start = self.stride - 3 * PAGE + parity * 2 * PAGE
                    cache[0, start : start + PAGE].copy_(local.to(cache.device))
                    manager.tail_tags[plane, layer, 0, parity] = parity
                    manager.tail_valid[plane, layer, 0, parity].fill_(1)
                    manager.tail_dirty[plane, layer, 0, parity] = 1
                    self.references[layer][plane][REMOTE_PAGES[parity]].copy_(
                        _payload(self.packed, cache.shape[-1], seed)
                    )
        sampled = torch.tensor([[42, 42, -1, -1]], dtype=torch.int32, device=self.actual.device)
        manager.writeback_completed_blocks(SimpleNamespace(num_decodes=1), sampled)
        torch.npu.synchronize()
        assert not manager.tail_dirty.cpu().any()
        planes = 1 if self.packed else 2
        expected = {
            "put_calls": 1,
            "put_descriptors": 2 * len(NAMES) * planes,
            "put_bytes": 2 * len(NAMES) * PAGE * (self.kw + self.vw) * self.dtype.itemsize,
        }
        stats = self.backend.stats
        assert {name: stats[name] for name in expected} == {
            name: count if self.rank == 0 else 0 for name, count in expected.items()
        }
        dist.barrier()
        for name, references in zip(NAMES, self.references):
            for remote, reference in zip(self.backend.remote_caches(name), references):
                torch.testing.assert_close(remote.view(torch.uint8), reference.view(torch.uint8), atol=0, rtol=0)


def _exercise(case, graph_mode):
    graph = None
    with case.contexts():
        try:
            case.payload(1)
            case.inputs(PREDICTIONS[case.rank % len(PREDICTIONS)], 5, 0)
            case.reset_lookup()
            case.run()
            case.check()
            if graph_mode:
                case.reset_lookup()
                graph = torch.npu.NPUGraph()
                case.context.capturing = True
                with torch.npu.graph(graph), ExitStack() as finalizers:
                    case.context._graph_capture_finalizers = finalizers
                    if case.use_hidden:
                        finalizers.callback(case.hidden._join_pending)
                    case.run()
                case.context.capturing = False
            addresses = case.addresses()
            case.backend.device_counters.zero_()
            case.backend.prefetch_counters.zero_()
            totals = dict.fromkeys(COUNTERS, 0)
            for step, count in enumerate((5, 3, 5, 2)):
                case.payload(step + 11)
                case.inputs(PREDICTIONS[(case.rank + step) % len(PREDICTIONS)], count, step)
                case.reset_lookup()
                graph.replay() if graph is not None else case.run()
                case.replays += int(graph is not None)
                for name, count_ in case.check().items():
                    totals[name] += count_
                stats = case.backend.stats
                assert {name: stats[name] for name in totals} == totals
                assert stats["demand_gather_calls"] == (2 if case.use_indexshare else 4) * (step + 1)
                assert stats["hidden_state_gather_calls"] == int(case.use_hidden) * (step + 1)
                assert stats["indexshare_gather_calls"] == 2 * int(case.use_indexshare) * (step + 1)
                if graph is not None:
                    assert case.addresses() == addresses
            # Leave a real prediction in flight, then replace its pool owner.
            if case.use_hidden:
                case.reset_lookup()
                case.prediction()
            case.drain()
            case.planner.assign_npu_request_pools(["replacement"])
            case.payload(37)
            case.inputs("empty", 5, 0)
            # Do not reset the cache or planner again: assignment must discard
            # the previous owner's speculative slots on every rank.
            graph.replay() if graph is not None else case.run()
            case.replays += int(graph is not None)
            case.check()
            case.drain()
            case.owner_put()
            case.inputs(PREDICTIONS[case.rank % len(PREDICTIONS)], 5, 0)
            case.reset_lookup()
            graph.replay() if graph is not None else case.run()
            case.replays += int(graph is not None)
            case.check()
        finally:
            if graph is not None:
                graph.reset()
            case.drain()


def _worker(rank, rendezvous, path, packed, result_queue, world_size, failure_rank, *, prefetch, graph_mode):
    store, case = None, None
    result = {"rank": rank, "passed": False, "prefetch": prefetch, "graph": graph_mode}
    try:
        torch.npu.set_device(rank)
        assert enable_custom_op(), "Matching native Lookup/SFA bindings are required"
        assert hasattr(torch.ops._C_ascend, "dsa_lookup_prepare_plan")
        dist.init_process_group(
            "gloo",
            init_method=f"file://{rendezvous}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=GROUP_TIMEOUT),
        )
        nbytes = _cold_bytes(packed)
        if rank == 0:
            store = KVIOSharedStore.create(path, nbytes, device=f"npu:{rank}")
        dist.barrier()
        if rank != 0:
            store = KVIOSharedStore.attach(path, nbytes, device=f"npu:{rank}")
        identities = [None] * world_size
        dist.all_gather_object(identities, store.audit_identity)
        assert len({(item["st_dev"], item["st_ino"], item["size"]) for item in identities}) == 1
        if rank == 0:
            Path(path).unlink()
        dist.barrier()
        case = _TPPrefetchCase(rank, world_size, store, packed, prefetch)
        assert case.backend.remote_pool.device.type == "cpu"
        assert case.backend.remote_pool.data_ptr() == store.tensor.data_ptr()
        _exercise(case, graph_mode)
        result.update(passed=True, identity=store.audit_identity, stats=case.backend.stats, replays=case.replays)
    except Exception:
        result["error"] = traceback.format_exc()
        print(f"KVIO TP{world_size} prefetch rank {rank} failed:\n{result['error']}", flush=True)
    finally:
        try:
            if case is not None:
                case.manager.close_kvio_backend()
                case.manager.close_kvio_backend()
            elif store is not None:
                store.close(unlink=False)
            if store is not None:
                assert store.closed
        except Exception:
            result["passed"] = False
            result["cleanup_error"] = traceback.format_exc()
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            result["passed"] = False
            result["distributed_cleanup_error"] = traceback.format_exc()
        Path(path).with_name(f"prefetch-rank-{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
        result_queue.put(result)


@pytest.mark.parametrize("world_size", [2, 4, 8], ids=["tp2", "tp4", "tp8"])
@pytest.mark.parametrize("prefetch", ["hidden", "indexshare", "dual"], ids=["hidden-only", "indexshare-only", "dual"])
@pytest.mark.parametrize("packed", [False, True], ids=["bf16", "c8-packed"])
@pytest.mark.parametrize("graph_mode", [False, True], ids=["eager", "native-full"])
def test_kvio_tp_prefetch_shared_store_replay_reset_and_owner_put(tmp_path, world_size, prefetch, packed, graph_mode):
    _run_workers(
        tmp_path,
        packed,
        world_size=world_size,
        worker=partial(_worker, prefetch=prefetch, graph_mode=graph_mode),
    )
