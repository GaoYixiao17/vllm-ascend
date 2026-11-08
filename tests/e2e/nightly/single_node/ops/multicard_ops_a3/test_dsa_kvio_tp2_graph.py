# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TP2 capture/replay over one CPU cold segment and independent NPU mappings.

Only GET and a device consumer are captured. CPU source changes, owner PUT,
Gloo agreement and the output publication boundary remain outside the graph.
The consumer snapshots test stream ordering; they do not replace model SFA
accuracy coverage or measure native RDMA performance.
"""

import json
import multiprocessing as mp
import queue
import time
import traceback
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.multicard_ops_a3.test_dsa_kvio_tp2 import (
    CONTROL,
    GROUP_TIMEOUT,
    HOST_BLOCKS,
    NAMES,
    PAGE,
    POOLS,
    STRIDE,
    TOPK,
    WORKER_TIMEOUT,
    WORLD_SIZE,
    _layout,
    _payload,
    _TPCase,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_mock_ops import PRIVATE_PLAN
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_shared_store import KVIOSharedStore

GRAPH_TOKENS = (0, PAGE - 1, PAGE, PAGE + 37, 2 * PAGE - 1)
SWAPPED_BLOCKS = ((1, 3), (2, 0))


class _GraphCase:
    def __init__(self, case):
        self.case = case
        self.stream = torch.npu.Stream(device=case.device)
        self.graph = torch.npu.NPUGraph()
        self.plans, self.members, self.ready = [], [], []
        self.observed_ready, self.observed_io, self.observed_caches, self.outputs = [], [], [], []
        for layer in range(len(NAMES)):
            member = torch.zeros((POOLS, 1, CONTROL + 16), dtype=torch.int16, device=case.device)
            self.members.append(member)
            self.ready.append(torch.empty_like(member))
            self.observed_ready.append(torch.empty_like(member))
            self.observed_io.append(torch.empty_like(case.backend.primitive.workspace.io_nums))
            self.plans.append(
                SimpleNamespace(
                    topk=torch.full((POOLS, TOPK), -1, dtype=torch.int32, device=case.device),
                    control_offset=CONTROL,
                    common_inputs=SimpleNamespace(
                        stable_prefix_lens=torch.full((POOLS,), 2 * PAGE, dtype=torch.int32, device=case.device),
                        full_kv_block_table=torch.tensor(HOST_BLOCKS, dtype=torch.int32, device=case.device),
                    ),
                    block_table=torch.arange(POOLS * STRIDE // PAGE, dtype=torch.int32, device=case.device).view(
                        POOLS, -1
                    ),
                )
            )
            caches = (case.keys[layer], case.values[layer])
            self.observed_caches.append([torch.empty_like(cache[:, : len(GRAPH_TOKENS)]) for cache in caches])
            self.outputs.append(torch.empty_like(caches[0][:, : len(GRAPH_TOKENS)], dtype=torch.float32))
        self.calls, self.descriptors = 0, 0

    def prepare(self, misses, blocks=HOST_BLOCKS, *, fail=False):
        """Upload dynamic data without changing any captured tensor address."""
        case = self.case
        self.misses, self.blocks = tuple(misses), blocks
        self.expected_hot = []
        for layer, (plan, member) in enumerate(zip(self.plans, self.members)):
            query = torch.full((POOLS, TOPK), -1, dtype=torch.int32)
            query[:, : len(GRAPH_TOKENS)] = torch.tensor(GRAPH_TOKENS, dtype=torch.int32)
            membership = torch.zeros(member.shape, dtype=torch.int16)
            codes = torch.arange(1, len(GRAPH_TOKENS) + 1, dtype=torch.int16)
            for index in misses:
                codes[index] = -codes[index]
            membership[:, 0, CONTROL - TOPK : CONTROL - TOPK + len(GRAPH_TOKENS)] = codes
            membership[:, 0, CONTROL] = layer + 11
            membership[:, 0, CONTROL + 4] = torch.arange(POOLS, dtype=torch.int16)
            membership[:, 0, CONTROL + 6] = STRIDE
            if fail and case.rank == 1 and layer == 0:
                membership[0, 0, CONTROL - TOPK] = -32768
            plan.topk.copy_(query.to(case.device))
            member.copy_(membership.to(case.device))
            plan.common_inputs.full_kv_block_table.copy_(torch.tensor(blocks, dtype=torch.int32, device=case.device))
            # A failed replay invalidates this table; restore its contents, not its address.
            plan.block_table.copy_(
                torch.arange(POOLS * STRIDE // PAGE, dtype=torch.int32, device=case.device).view(POOLS, -1)
            )
            expected_planes = []
            for plane, cache in enumerate((case.keys[layer], case.values[layer])):
                expected = torch.empty((POOLS, len(GRAPH_TOKENS), 1, cache.shape[-1]), dtype=case.dtype)
                for pool in range(POOLS):
                    baseline = _payload(case.packed, cache.shape[-1], 211 + layer * 19 + plane * 7 + pool)
                    expected[pool, :, 0].copy_(baseline[: len(GRAPH_TOKENS)])
                cache[:, : len(GRAPH_TOKENS)].copy_(expected.to(case.device))
                for pool in range(POOLS):
                    for index in misses:
                        token = GRAPH_TOKENS[index]
                        expected[pool, index].copy_(
                            case.expected[layer][plane][blocks[pool][token // PAGE], token % PAGE]
                        )
                        cache[pool, index].zero_()
                expected_planes.append(expected)
            self.expected_hot.append(expected_planes)

    def run(self):
        case = self.case
        for layer, name in enumerate(NAMES):
            # manager forks from this capture's producer stream, runs the shared
            # descriptor pipeline on KVIO's stream and joins before snapshots.
            ready = case.manager.gather_kv(
                name, self.plans[layer], self.members[layer], consumer_plan=self.ready[layer]
            )
            self.observed_io[layer].copy_(case.backend.primitive.workspace.io_nums)
            for observed, cache in zip(self.observed_caches[layer], (case.keys[layer], case.values[layer])):
                observed.copy_(cache[:, : len(GRAPH_TOKENS)])
            self.outputs[layer].copy_(
                case.backend.guard_attention_output(case.keys[layer][:, : len(GRAPH_TOKENS)].float())
            )
            assert ready is self.ready[layer]
        # Read both private plans after the final layer has reused workspace.
        for observed, ready in zip(self.observed_ready, self.ready):
            observed.copy_(ready)

    def capture(self):
        self.prepare((0,))
        caller = torch.npu.current_stream()
        self.stream.wait_event(caller.record_event())
        with torch.npu.stream(self.stream):
            self.run()
        caller.wait_event(self.stream.record_event())
        torch.npu.synchronize(self.case.device)
        self.case.backend.check_step()
        with torch.npu.graph(self.graph, stream=self.stream):
            self.run()
        torch.npu.synchronize(self.case.device)
        self.case.backend.device_counters.zero_()
        self.addresses = self.stable_addresses()

    def stable_addresses(self):
        backend = self.case.backend
        tensors = [
            backend.remote_pool,
            backend.error_latch,
            backend.device_counters,
            backend.primitive._region_table,
            backend.primitive._remote_address,
            *backend.primitive.local_regions,
            *vars(backend.primitive.workspace).values(),
            *self.members,
            *self.ready,
            *self.observed_ready,
            *self.observed_io,
            *self.outputs,
        ]
        for plan in self.plans:
            tensors.extend(
                (
                    plan.topk,
                    plan.block_table,
                    plan.common_inputs.stable_prefix_lens,
                    plan.common_inputs.full_kv_block_table,
                )
            )
        for caches in self.observed_caches:
            tensors.extend(caches)
        return self.case.store.device_address, tuple(tensor.data_ptr() for tensor in tensors)

    def replay(self):
        caller = torch.npu.current_stream()
        self.stream.wait_event(caller.record_event())
        with torch.npu.stream(self.stream):
            self.graph.replay()
        caller.wait_event(self.stream.record_event())
        torch.npu.synchronize(self.case.device)
        assert self.stable_addresses() == self.addresses

    def check_success(self):
        case = self.case
        # This real whole-group check is an output boundary, outside capture.
        case.manager._check_kvio_tp_step("graph output publication")
        self.calls += len(NAMES)
        per_layer = POOLS * len(self.misses) * (1 if case.packed else 2)
        self.descriptors += len(NAMES) * per_layer
        assert case.backend.device_counters.cpu().tolist() == [self.calls, self.descriptors]
        for layer, (member, ready) in enumerate(zip(self.members, self.observed_ready)):
            assert self.observed_io[layer].cpu().tolist() == [per_layer, 0]
            assert self.ready[layer].data_ptr() != member.data_ptr()
            assert len({tensor.data_ptr() for tensor in self.ready}) == len(NAMES)
            expected_member = member.cpu()
            expected_ready = expected_member.clone()
            expected_ready[:, 0, CONTROL - TOPK : CONTROL - TOPK + len(GRAPH_TOKENS)] = torch.arange(
                1, len(GRAPH_TOKENS) + 1, dtype=torch.int16
            )
            expected_ready[:, 0, CONTROL + 7] = PRIVATE_PLAN
            torch.testing.assert_close(ready.cpu(), expected_ready, rtol=0, atol=0)
            assert (expected_member[:, 0, CONTROL - TOPK : CONTROL - TOPK + len(GRAPH_TOKENS)] < 0).sum() == (
                POOLS * len(self.misses)
            )
            for actual, expected in zip(self.observed_caches[layer], self.expected_hot[layer]):
                torch.testing.assert_close(actual.cpu().view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
            torch.testing.assert_close(self.outputs[layer].cpu(), self.expected_hot[layer][0].float(), rtol=0, atol=0)
        dist.barrier()

    def reject_peer_failure(self):
        case = self.case
        case.arm_tail(phase=2)
        before_dirty = case.manager.tail_dirty.cpu().clone()
        before_put = case.backend.put_counters.cpu().clone()
        before_get = case.backend.device_counters.cpu().clone()
        case.manager.tail_writeback_done = None
        self.prepare((0,), fail=True)
        self.replay()
        # Healthy rank may compute locally, but neither rank may publish output.
        assert (case.backend.error_code() != 0) == (case.rank == 1)
        with pytest.raises(RuntimeError, match="KVIO TP2.*group"):
            case.manager.writeback_completed_blocks(case.common, case.sampled)
        code = case.backend.error_code()
        codes = [None] * WORLD_SIZE
        dist.all_gather_object(codes, code)
        assert code != 0 and len(set(codes)) == 1
        torch.testing.assert_close(case.manager.tail_dirty.cpu(), before_dirty)
        torch.testing.assert_close(case.backend.put_counters.cpu(), before_put)
        assert case.manager.tail_writeback_done is None
        successful_descriptors = case.backend.device_counters.cpu()[1].clone()
        if case.rank == 1:
            assert successful_descriptors == before_get[1]
        # Fix the bad plan: group poison still forbids all new GET and output.
        self.prepare(tuple(range(len(GRAPH_TOKENS))))
        self.replay()
        assert case.backend.error_code() == code
        assert case.backend.device_counters.cpu()[1] == successful_descriptors
        for output, ready, plan in zip(self.outputs, self.observed_ready, self.plans):
            assert torch.isfinite(output.cpu()).all() and not output.cpu().any()
            assert not ready.cpu()[:, 0, CONTROL - TOPK : CONTROL].any()
            assert (ready.cpu()[:, 0, CONTROL + 4] == -1).all()
            assert not plan.block_table.cpu().any()
        with pytest.raises(RuntimeError, match="KVIO TP2.*group"):
            case.manager.writeback_completed_blocks(case.common, case.sampled)
        torch.testing.assert_close(case.manager.tail_dirty.cpu(), before_dirty)
        torch.testing.assert_close(case.backend.put_counters.cpu(), before_put)
        assert case.manager.tail_writeback_done is None

    def close(self):
        torch.npu.synchronize(self.case.device)
        self.graph.reset()
        torch.npu.synchronize(self.case.device)


def _worker(rank, rendezvous, path, packed, result_queue):
    store, case, graph_case = None, None, None
    result = {"rank": rank, "passed": False}
    try:
        torch.npu.set_device(rank)
        dist.init_process_group(
            "gloo",
            init_method=f"file://{rendezvous}",
            rank=rank,
            world_size=WORLD_SIZE,
            timeout=timedelta(seconds=GROUP_TIMEOUT),
        )
        _, _, nbytes = _layout(packed)
        if rank == 0:
            store = KVIOSharedStore.create(path, nbytes, device=f"npu:{rank}")
        dist.barrier()
        if rank == 1:
            store = KVIOSharedStore.attach(path, nbytes, device=f"npu:{rank}")
        identities = [None] * WORLD_SIZE
        dist.all_gather_object(identities, store.audit_identity)
        assert len({(entry["st_dev"], entry["st_ino"], entry["size"]) for entry in identities}) == 1
        assert all(entry["payload_bytes"] == nbytes for entry in identities)
        if rank == 0:
            Path(path).unlink()
        dist.barrier()
        case = _TPCase(rank, store, packed)
        case.cpu_write(phase=0)
        graph_case = _GraphCase(case)
        graph_case.capture()
        for misses, blocks in (((), HOST_BLOCKS), ((0, 2), SWAPPED_BLOCKS)):
            graph_case.prepare(misses, blocks)
            graph_case.replay()
            graph_case.check_success()
        case.cpu_write(phase=1)
        for misses in (tuple(range(len(GRAPH_TOKENS))), ()):
            graph_case.prepare(misses)
            graph_case.replay()
            graph_case.check_success()
        case.arm_tail(phase=1)
        case.successful_put()
        graph_case.prepare(tuple(range(len(GRAPH_TOKENS))))
        graph_case.replay()
        graph_case.check_success()
        # Rewrite cachelines that both mapped NPU readers already touched.
        case.cpu_write(phase=3)
        graph_case.prepare(tuple(range(len(GRAPH_TOKENS))))
        graph_case.replay()
        graph_case.check_success()
        graph_case.reject_peer_failure()
        result.update(passed=True, identity=store.audit_identity, replays=8, put_calls=case.put_calls)
    except Exception:
        result["error"] = traceback.format_exc()
        print(f"KVIO TP2 Graph rank {rank} failed:\n{result['error']}", flush=True)
    finally:
        try:
            if graph_case is not None:
                graph_case.close()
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
        report_path = Path(path).with_name(f"graph-rank-{rank}.json")
        result["report_path"] = str(report_path)
        report_path.write_text(json.dumps(result, indent=2) + "\n")
        result_queue.put(result)


@pytest.mark.parametrize("packed", [False, True], ids=["bf16-k-rope", "c8-packed"])
def test_kvio_tp2_graph_dynamic_get_owner_put_and_group_failure(tmp_path, packed):
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    path, rendezvous = tmp_path / "graph-cold.kv", tmp_path / "graph-gloo"
    processes = [
        context.Process(target=_worker, args=(rank, str(rendezvous), str(path), packed, result_queue))
        for rank in range(WORLD_SIZE)
    ]
    results = []
    deadline = time.monotonic() + WORKER_TIMEOUT
    try:
        for process in processes:
            process.start()
        try:
            for _ in processes:
                results.append(result_queue.get(timeout=max(1, deadline - time.monotonic())))
        except queue.Empty:
            pytest.fail(
                f"KVIO TP2 Graph workers timed out; exits={[process.exitcode for process in processes]}, "
                f"results={results}"
            )
        for process in processes:
            process.join(timeout=30)
        assert all(process.exitcode == 0 for process in processes), results
        if not all(result["passed"] for result in results):
            pytest.fail("\n\n".join(json.dumps(result, indent=2) for result in results), pytrace=False)
        assert {result["rank"] for result in results} == {0, 1}
        assert len({(r["identity"]["st_dev"], r["identity"]["st_ino"], r["identity"]["size"]) for r in results}) == 1
        assert not path.exists()
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=10)
        path.unlink(missing_ok=True)
        rendezvous.unlink(missing_ok=True)
        result_queue.close()
