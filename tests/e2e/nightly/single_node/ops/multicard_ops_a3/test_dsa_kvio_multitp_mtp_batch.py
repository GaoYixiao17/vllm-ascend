# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Synthetic MTP3 acceptance boundaries with real multi-NPU mock transfers.

Each request has four verify rows. GET plus a device consumer runs eagerly or
in a native graph; accepted-page PUT and TP agreement stay outside capture.
This is a transport/commit oracle, not a model or natural MTP acceptance test.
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

from tests.e2e.nightly.single_node.ops.multicard_ops_a3 import test_dsa_kvio_tp2 as shared
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_backend import KVIOBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_shared_store import KVIOSharedStore

PAGE, TOPK, CONTROL, VERIFY, STRIDE = shared.PAGE, shared.TOPK, shared.CONTROL, shared.VERIFY, shared.STRIDE
NAMES = ("model.layers.0.self_attn", "model.layers.8.self_attn")
TOKENS = (0, PAGE - 1, PAGE, 2 * PAGE - 1)


def _layout(packed, batch):
    dtype, widths = (torch.int8, (656, 0)) if packed else (torch.bfloat16, (512, 64))
    return dtype, widths, len(NAMES) * 2 * batch * PAGE * sum(widths) * dtype.itemsize


class _BatchCase:
    def __init__(self, rank, world_size, store, packed, batch, graph):
        self.rank, self.world_size, self.packed, self.batch = rank, world_size, packed, batch
        self.store, self.graph_mode = store, graph
        self.device = torch.device(f"npu:{rank}")
        self.order = list(reversed(range(batch)))
        self.blocks = tuple((2 * pool, 2 * pool + 1) for pool in reversed(range(batch)))
        self.dtype, self.widths, _ = _layout(packed, batch)

        def backend(*args, **kwargs):
            return KVIOBackend(*args[:-1], batch * VERIFY, **kwargs)

        # Reuse tested registration, mapped addresses and tail initialization.
        with (
            patch.object(shared, "POOLS", batch),
            patch.object(shared, "REMOTE_PAGES", 2 * batch),
            patch.object(shared, "HOST_BLOCKS", self.blocks),
            patch.object(shared, "NAMES", NAMES),
            patch.object(shared, "KVIOBackend", side_effect=backend),
        ):
            base = shared._TPCase(rank, store, packed, world_size)
        self.manager, self.backend = base.manager, base.backend
        self.keys, self.values = base.keys, base.values
        self.common = SimpleNamespace(num_decodes=batch)
        self.sampled = torch.empty((batch, VERIFY), dtype=torch.int32, device=self.device)
        self.rows = batch * VERIFY
        self.plans, self.members, self.ready, self.observed = [], [], [], []
        self.snapshots, self.outputs = [], []
        for layer in range(len(NAMES)):
            member = torch.empty((self.rows, 1, CONTROL + 16), dtype=torch.int16, device=self.device)
            self.members.append(member)
            self.ready.append(torch.empty_like(member))
            self.snapshots.append(torch.empty_like(member))
            self.plans.append(
                SimpleNamespace(
                    topk=torch.full((self.rows, TOPK), -1, dtype=torch.int32, device=self.device),
                    control_offset=CONTROL,
                    common_inputs=SimpleNamespace(
                        stable_prefix_lens=torch.full((self.rows,), 2 * PAGE, dtype=torch.int32, device=self.device),
                        full_kv_block_table=torch.empty((self.rows, 2), dtype=torch.int32, device=self.device),
                    ),
                    block_table=torch.arange(batch * STRIDE // PAGE, dtype=torch.int32, device=self.device).view(
                        batch, -1
                    ),
                )
            )
            self.observed.append(
                [torch.empty_like(cache[:, : VERIFY * len(TOKENS)]) for cache in (self.keys[layer], self.values[layer])]
            )
            self.outputs.append(torch.empty_like(self.keys[layer][:, : VERIFY * len(TOKENS)], dtype=torch.float32))
        self.graph = torch.npu.NPUGraph() if graph else None
        self.stream = torch.npu.Stream(device=self.device)
        self.replays = 0
        self.get_calls, self.get_descriptors = 0, 0

    def cpu_write(self, phase):
        self.expected = []
        for layer, name in enumerate(NAMES):
            pair = []
            for plane, width in enumerate(self.widths):
                source = torch.stack(
                    [
                        shared._payload(self.packed, width, phase * 71 + layer * 13 + plane * 7 + page)
                        for page in range(2 * self.batch)
                    ]
                ).unsqueeze(2)
                pair.append(source)
                if self.rank == 0:
                    self.backend.remote_caches(name)[plane].copy_(source)
            self.expected.append(pair)
        dist.barrier()

    def prepare_get(self, misses, order):
        self.order, self.misses = list(order), misses
        self.expected_hot = []
        for layer, plan in enumerate(self.plans):
            member = torch.zeros((self.rows, 1, CONTROL + 16), dtype=torch.int16)
            query = torch.full((self.rows, TOPK), -1, dtype=torch.int32)
            tables = []
            for req, pool in enumerate(self.order):
                for verify in range(VERIFY):
                    row = req * VERIFY + verify
                    query[row, : len(TOKENS)] = torch.tensor(TOKENS, dtype=torch.int32)
                    codes = torch.arange(verify * len(TOKENS) + 1, (verify + 1) * len(TOKENS) + 1, dtype=torch.int16)
                    codes[:misses].neg_()
                    member[row, 0, CONTROL - TOPK : CONTROL - TOPK + len(TOKENS)] = codes
                    member[row, 0, CONTROL + 4] = pool
                    member[row, 0, CONTROL + 6] = STRIDE
                    tables.append(self.blocks[pool])
            self.members[layer].copy_(member.to(self.device))
            plan.topk.copy_(query.to(self.device))
            plan.common_inputs.full_kv_block_table.copy_(torch.tensor(tables, dtype=torch.int32, device=self.device))
            expected_pair = []
            for plane, cache in enumerate((self.keys[layer], self.values[layer])):
                expected = torch.empty((self.batch, VERIFY * len(TOKENS), 1, cache.shape[-1]), dtype=self.dtype)
                for pool in range(self.batch):
                    for verify in range(VERIFY):
                        for ordinal, token in enumerate(TOKENS):
                            slot = verify * len(TOKENS) + ordinal
                            expected[pool, slot] = self.expected[layer][plane][
                                self.blocks[pool][token // PAGE], token % PAGE
                            ]
                cache[:, : VERIFY * len(TOKENS)].copy_(expected.to(self.device))
                for verify in range(VERIFY):
                    cache[:, verify * len(TOKENS) : verify * len(TOKENS) + misses].zero_()
                expected_pair.append(expected)
            self.expected_hot.append(expected_pair)

    def run_get(self):
        for layer, name in enumerate(NAMES):
            ready = self.manager.gather_kv(
                name, self.plans[layer], self.members[layer], consumer_plan=self.ready[layer]
            )
            for observed, cache in zip(self.observed[layer], (self.keys[layer], self.values[layer])):
                observed.copy_(cache[:, : VERIFY * len(TOKENS)])
            self.outputs[layer].copy_(self.backend.guard_attention_output(self.observed[layer][0].float()))
            assert ready is self.ready[layer]
        for snapshot, ready in zip(self.snapshots, self.ready):
            snapshot.copy_(ready)

    def addresses(self):
        tensors = [*self.members, *self.ready, *self.snapshots, *self.outputs, self.backend.error_latch]
        tensors.extend(vars(self.backend.primitive.workspace).values())
        for plan in self.plans:
            tensors.extend(
                (
                    plan.topk,
                    plan.common_inputs.full_kv_block_table,
                    plan.common_inputs.stable_prefix_lens,
                    plan.block_table,
                )
            )
        return self.store.device_address, tuple(t.data_ptr() for t in tensors)

    def capture(self):
        if self.graph is None:
            return
        caller = torch.npu.current_stream()
        self.stream.wait_event(caller.record_event())
        with torch.npu.stream(self.stream):
            self.run_get()
        caller.wait_event(self.stream.record_event())
        torch.npu.synchronize(self.device)
        self.backend.check_step()
        with torch.npu.graph(self.graph, stream=self.stream):
            self.run_get()
        torch.npu.synchronize(self.device)
        self.backend.device_counters.zero_()
        self.stable = self.addresses()

    def get(self, *, poisoned=False):
        if self.graph is None:
            self.run_get()
        else:
            caller = torch.npu.current_stream()
            self.stream.wait_event(caller.record_event())
            with torch.npu.stream(self.stream):
                self.graph.replay()
            caller.wait_event(self.stream.record_event())
            self.replays += 1
        torch.npu.synchronize(self.device)
        if self.graph is not None:
            assert self.addresses() == self.stable
        if poisoned:
            for output in self.outputs:
                assert torch.isfinite(output.cpu()).all() and not output.cpu().any()
            return
        self.manager._check_kvio_tp_step("batched GET output publication")
        self.get_calls += len(NAMES)
        self.get_descriptors += len(NAMES) * self.rows * self.misses * (1 if self.packed else 2)
        assert self.backend.device_counters.cpu().tolist() == [self.get_calls, self.get_descriptors]
        for layer in range(len(NAMES)):
            expected_member = self.members[layer].cpu()
            expected_ready = expected_member.clone()
            expected_ready[:, 0, CONTROL - TOPK : CONTROL - TOPK + len(TOKENS)].abs_()
            expected_ready[:, 0, CONTROL + 7] = 0x5A52
            torch.testing.assert_close(self.snapshots[layer].cpu(), expected_ready, rtol=0, atol=0)
            torch.testing.assert_close(self.ready[layer].cpu(), expected_ready, rtol=0, atol=0)
            assert self.ready[layer].data_ptr() != self.members[layer].data_ptr()
            for observed, expected in zip(self.observed[layer], self.expected_hot[layer]):
                torch.testing.assert_close(observed.cpu().view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
            torch.testing.assert_close(self.outputs[layer].cpu(), self.expected_hot[layer][0].float(), rtol=0, atol=0)
        assert len({ready.data_ptr() for ready in self.ready}) == len(NAMES)
        dist.barrier()

    def arm_tail(self, phase):
        manager = self.manager
        order = list(reversed(range(self.batch))) if phase == 1 else list(range(self.batch))
        manager.tail_request_pools.copy_(torch.tensor(order, dtype=torch.int32, device=self.device))
        manager.tail_host_blocks.copy_(torch.tensor(self.blocks, dtype=torch.int32, device=self.device))
        confirmed = torch.arange(124, 124 + self.batch, dtype=torch.int32)
        manager.tail_confirmed.copy_(confirmed.to(self.device))
        sampled = torch.full((self.batch, VERIFY), -1, dtype=torch.int32)
        self.eligible = []
        for row, pool in enumerate(order):
            count = (row + phase - 1) % VERIFY + 1 if self.batch == 4 else (1 if row == 0 else 4)
            sampled[row, :count] = 42 + row
            if int(confirmed[pool]) + count >= PAGE:
                self.eligible.append(pool)
        assert self.eligible
        self.sampled.copy_(sampled.to(self.device))
        manager.tail_tags.fill_(-1)
        manager.tail_valid.zero_()
        manager.tail_dirty.zero_()
        for layer in range(len(NAMES)):
            for plane, cache in enumerate((self.keys[layer], self.values[layer])):
                if not cache.numel():
                    continue
                for pool in range(self.batch):
                    for parity in range(2):
                        seed = 101 + phase * 67 + layer * 17 + plane * 9 + pool * 3 + parity
                        start = STRIDE - 3 * PAGE + parity * 2 * PAGE
                        payload = shared._payload(self.packed, cache.shape[-1], seed + self.rank * 113)
                        cache[pool, start : start + PAGE, 0].copy_(payload.to(self.device))
                        manager.tail_tags[plane, layer, pool, parity] = parity
                        manager.tail_valid[plane, layer, pool, parity].fill_(1)
                        manager.tail_dirty[plane, layer, pool, parity] = 1
                        if pool in self.eligible and parity == 0:
                            self.expected[layer][plane][self.blocks[pool][0], :, 0].copy_(
                                shared._payload(self.packed, cache.shape[-1], seed)
                            )
        torch.npu.synchronize(self.device)

    def put(self, failure=None):
        manager, backend = self.manager, self.backend
        dirty = manager.tail_dirty.cpu().clone()
        before = backend.put_counters.cpu().clone()
        manager.tail_writeback_done = None
        with ExitStack() as scope:
            if failure == "owner-wait" and self.rank == 0:
                original = backend.primitive.send_wait

                def fail_wait(*args):
                    result = original(*args)
                    backend.primitive.workspace.error_code.fill_(-52)
                    return result

                scope.enter_context(patch.object(backend.primitive, "send_wait", side_effect=fail_wait))
            if failure == "peer-generation" and self.rank == self.world_size - 1:
                original = backend.validate_writeback

                def fail_generation(*args):
                    manager.tail_tags[0, 0, self.eligible[0], 0] += 2
                    return original(*args)

                scope.enter_context(patch.object(backend, "validate_writeback", side_effect=fail_generation))
            if failure:
                with pytest.raises(RuntimeError, match=f"KVIO TP{self.world_size}.*group"):
                    manager.writeback_completed_blocks(self.common, self.sampled)
            else:
                manager.writeback_completed_blocks(self.common, self.sampled)
        torch.npu.synchronize(self.device)
        if failure:
            torch.testing.assert_close(manager.tail_dirty.cpu(), dirty)
            torch.testing.assert_close(backend.put_counters.cpu(), before)
            assert manager.tail_writeback_done is None
            codes = [None] * self.world_size
            dist.all_gather_object(codes, backend.error_code())
            assert len(set(codes)) == 1 and codes[0] != 0
            with pytest.raises(RuntimeError, match=f"KVIO TP{self.world_size}.*group"):
                manager.writeback_completed_blocks(self.common, self.sampled)
            torch.testing.assert_close(manager.tail_dirty.cpu(), dirty)
            return
        expected_dirty = dirty.clone()
        expected_dirty[: 1 if self.packed else 2, :, self.eligible, 0] = 0
        torch.testing.assert_close(manager.tail_dirty.cpu(), expected_dirty)
        planes = 1 if self.packed else 2
        expected_descriptors = len(NAMES) * len(self.eligible) * planes
        assert backend.stats["put_calls"] == (1 if self.rank == 0 else 0)
        assert backend.stats["put_descriptors"] == (expected_descriptors if self.rank == 0 else 0)
        dist.barrier()
        for name, expected_pair in zip(NAMES, self.expected):
            for remote, expected in zip(backend.remote_caches(name), expected_pair):
                torch.testing.assert_close(remote.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)

    def close(self):
        torch.npu.synchronize(self.device)
        if self.graph is not None:
            self.graph.reset()
        self.manager.close_kvio_backend()


def _worker(rank, rendezvous, path, packed, result_queue, world_size, failure_rank, *, batch, graph):
    store, case = None, None
    result = {"rank": rank, "passed": False, "batch": batch, "verify_width": VERIFY, "graph": graph}
    try:
        torch.npu.set_device(rank)
        dist.init_process_group(
            "gloo",
            init_method=f"file://{rendezvous}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=shared.GROUP_TIMEOUT),
        )
        _, _, nbytes = _layout(packed, batch)
        if rank == 0:
            store = KVIOSharedStore.create(path, nbytes, device=f"npu:{rank}")
        dist.barrier()
        if rank:
            store = KVIOSharedStore.attach(path, nbytes, device=f"npu:{rank}")
        identities = [None] * world_size
        dist.all_gather_object(identities, store.audit_identity)
        assert len({(entry["st_dev"], entry["st_ino"], entry["size"]) for entry in identities}) == 1
        if rank == 0:
            Path(path).unlink()
        dist.barrier()
        case = _BatchCase(rank, world_size, store, packed, batch, graph)
        case.cpu_write(0)
        case.prepare_get(1 + rank % 3, reversed(range(batch)))
        case.capture()
        case.get()
        case.cpu_write(1)
        case.prepare_get(len(TOKENS), range(batch))
        case.get()
        case.arm_tail(1)
        case.put()
        case.prepare_get(len(TOKENS), reversed(range(batch)))
        case.get()
        case.arm_tail(2)
        case.put("owner-wait" if batch == 2 else "peer-generation")
        case.prepare_get(len(TOKENS), range(batch))
        case.get(poisoned=True)
        result.update(passed=True, identity=store.audit_identity, replays=case.replays, counters=case.backend.stats)
    except Exception:
        result["error"] = traceback.format_exc()
        print(json.dumps(result, indent=2), flush=True)
    finally:
        try:
            if case is not None:
                case.close()
            elif store is not None:
                store.close(unlink=False)
            if store is not None:
                assert store.closed
        except Exception:
            result["passed"], result["cleanup_error"] = False, traceback.format_exc()
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            result["passed"], result["distributed_cleanup_error"] = False, traceback.format_exc()
        Path(path).with_name(f"mtp-batch-rank-{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
        result_queue.put(result)


@pytest.mark.parametrize("world_size", [2, 4, 8], ids=["tp2", "tp4", "tp8"])
@pytest.mark.parametrize("batch", [2, 4], ids=["bs2", "bs4"])
@pytest.mark.parametrize("packed", [False, True], ids=["bf16", "c8"])
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "native-graph"])
def test_kvio_multitp_mtp_batch_transport_boundary(tmp_path, world_size, batch, packed, graph):
    shared._run_workers(tmp_path, packed, world_size=world_size, worker=partial(_worker, batch=batch, graph=graph))
