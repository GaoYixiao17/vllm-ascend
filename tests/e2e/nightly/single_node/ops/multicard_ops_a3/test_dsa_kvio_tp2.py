# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Two NPUs share one cold mmap and agree before publishing accepted KV.

These tests use the actual manager, device descriptor mock and Gloo CPU group.
No RDMA or MemFabric transport is exercised.
"""

import json
import multiprocessing as mp
import queue
import time
import traceback
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_backend import KVIOBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_mock_ops import GET_OPCODE, MOCK_PUT_OPCODE
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_shared_store import KVIOSharedStore
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager

WORLD_SIZE = 2
PAGE = 128
POOLS = 2
STRIDE = 7 * PAGE
VERIFY = 4
REMOTE_PAGES = 4
TOPK = 2048
CONTROL = 2080
TOKENS = (0, 37, PAGE - 1)
HOST_BLOCKS = ((3, 1), (0, 2))
SELECTED = ((0, 0), (1, 0), (1, 1))
NAMES = ("model.layers.0.self_attn", "model.layers.1.self_attn")
GROUP_TIMEOUT = 120
WORKER_TIMEOUT = 360


def _layout(packed):
    dtype, widths = (torch.int8, (656, 0)) if packed else (torch.bfloat16, (512, 64))
    nbytes = len(NAMES) * REMOTE_PAGES * PAGE * sum(widths) * dtype.itemsize
    return dtype, widths, nbytes


def _payload(packed, width, seed):
    """Deterministic finite records, with valid packed-C8 RoPE and scale bytes."""
    row = torch.arange(PAGE, dtype=torch.int32)[:, None]
    if packed:
        result = torch.empty((PAGE, width), dtype=torch.int8)
        if width:
            result[:, :512] = ((row + torch.arange(512) + seed).remainder(31) - 15).to(torch.int8)
            result[:, 512:640].view(torch.bfloat16).copy_(((row + seed).remainder(59) / 128).expand(-1, 64))
            result[:, 640:].view(torch.float32).fill_(1)
        return result
    return ((row * 3 + torch.arange(width) + seed).remainder(61) / 64).to(torch.bfloat16)


def _expected_cold(packed, phase):
    dtype, widths, _ = _layout(packed)
    result = []
    for layer in range(len(NAMES)):
        planes = []
        for plane, width in enumerate(widths):
            remote = torch.empty((REMOTE_PAGES, PAGE, 1, width), dtype=dtype)
            for page in range(REMOTE_PAGES):
                remote[page, :, 0].copy_(_payload(packed, width, 11 + phase * 43 + layer * 13 + plane * 7 + page))
            planes.append(remote)
        result.append(planes)
    return result


def _views(store, packed):
    dtype, widths, nbytes = _layout(packed)
    offset, keys, values = 0, [], []
    for _ in NAMES:
        for width, planes in zip(widths, (keys, values)):
            size = REMOTE_PAGES * PAGE * width * dtype.itemsize
            planes.append(store.tensor[offset : offset + size].view(dtype).view(REMOTE_PAGES, PAGE, 1, width))
            offset += size
    assert offset == nbytes
    return keys, values


class _TPCase:
    def __init__(self, rank, store, packed, world_size=WORLD_SIZE, failure_rank=None):
        self.rank, self.store, self.packed = rank, store, packed
        self.world_size = world_size
        self.failure_rank = world_size - 1 if failure_rank is None else failure_rank
        self.device = torch.device(f"npu:{rank}")
        self.dtype, self.widths, _ = _layout(packed)
        self.keys = [
            torch.zeros((POOLS, STRIDE, 1, self.widths[0]), dtype=self.dtype, device=self.device) for _ in NAMES
        ]
        self.values = [
            torch.zeros((POOLS, STRIDE, 1, self.widths[1]), dtype=self.dtype, device=self.device) for _ in NAMES
        ]
        host_keys, host_values = _views(store, packed)
        self.backend = KVIOBackend(
            list(NAMES), self.keys, self.values, host_keys, host_values, POOLS, shared_store=store
        )
        manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
        manager.tp_rank, manager.tp_size, manager.block_size = rank, world_size, PAGE
        manager.tp_group = SimpleNamespace(cpu_group=dist.group.WORLD)
        manager.num_layers, manager.npu_pool_capacity = len(NAMES), POOLS
        manager.offload_layer_names = list(NAMES)
        manager.layer_name_to_offload_id = {name: layer for layer, name in enumerate(NAMES)}
        manager.topk_buffers_k, manager.topk_buffers_v = self.keys, self.values
        manager.k_caches_cpu, manager.v_caches_cpu = host_keys, host_values
        manager.kvio_backend, manager.kvio_stream = self.backend, torch.npu.Stream(device=self.device)
        manager.addr_k_bases = [cache.data_ptr() for cache in self.keys]
        manager.addr_v_bases = [cache.data_ptr() for cache in self.values]
        manager.gvas_k_bases = [self.backend.remote_address(name, 0) for name in NAMES]
        manager.gvas_v_bases = [self.backend.remote_address(name, 1) for name in NAMES]
        manager._initialize_tail_pages(self.device)
        self.manager = manager
        self.common = SimpleNamespace(num_decodes=POOLS)
        self.sampled = torch.full((POOLS, VERIFY), -1, dtype=torch.int32, device=self.device)
        self.sampled[0, :2] = 42
        self.sampled[1, :3] = 43
        self.expected = _expected_cold(packed, phase=0)
        self.put_calls = 0

    def cpu_write(self, phase):
        self.expected = _expected_cold(self.packed, phase)
        if self.rank == 0:
            for name, pair in zip(NAMES, self.expected):
                for remote, source in zip(self.backend.remote_caches(name), pair):
                    remote.copy_(source)
        dist.barrier()

    def check_remote(self):
        for name, pair in zip(NAMES, self.expected):
            for remote, expected in zip(self.backend.remote_caches(name), pair):
                torch.testing.assert_close(remote.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)

    def get(self):
        """Use negative routes on every call, including already read cachelines."""
        query = torch.full((POOLS, TOPK), -1, dtype=torch.int32, device=self.device)
        query[:, : len(TOKENS)] = torch.tensor(TOKENS, dtype=torch.int32, device=self.device)
        # Ascend Arange/Neg do not accept int16; build the ABI plan on CPU.
        membership = torch.zeros((POOLS, 1, CONTROL + 16), dtype=torch.int16)
        membership[:, 0, CONTROL - TOPK : CONTROL - TOPK + len(TOKENS)] = -torch.arange(
            1, len(TOKENS) + 1, dtype=torch.int16
        )
        membership[:, 0, CONTROL + 4] = torch.arange(POOLS, dtype=torch.int16)
        membership[:, 0, CONTROL + 6] = STRIDE
        membership = membership.to(self.device)
        plan = SimpleNamespace(
            topk=query,
            control_offset=CONTROL,
            common_inputs=SimpleNamespace(
                stable_prefix_lens=torch.full((POOLS,), 2 * PAGE, dtype=torch.int32, device=self.device),
                full_kv_block_table=torch.tensor(HOST_BLOCKS, dtype=torch.int32, device=self.device),
            ),
            block_table=torch.arange(POOLS * STRIDE // PAGE, dtype=torch.int32, device=self.device).view(POOLS, -1),
        )
        for layer, name in enumerate(NAMES):
            for cache in (self.keys[layer], self.values[layer]):
                cache[:, : len(TOKENS)].zero_()
            ready = self.manager.gather_kv(name, plan, membership)
            torch.npu.synchronize(self.device)
            self.backend.check_step()
            assert ready[:, 0, CONTROL - TOPK : CONTROL - TOPK + len(TOKENS)].cpu().tolist() == [[1, 2, 3]] * POOLS
            for pool in range(POOLS):
                for cache, expected in zip((self.keys[layer], self.values[layer]), self.expected[layer]):
                    actual = cache[pool, : len(TOKENS), 0].cpu().view(torch.uint8)
                    selected = expected[HOST_BLOCKS[pool][0], list(TOKENS), 0].view(torch.uint8)
                    torch.testing.assert_close(actual, selected, rtol=0, atol=0)
        dist.barrier()

    def arm_tail(self, phase):
        manager = self.manager
        manager.tail_tags.fill_(-1)
        manager.tail_valid.zero_()
        manager.tail_dirty.zero_()
        manager.tail_request_pools.copy_(torch.arange(POOLS, dtype=torch.int32, device=self.device))
        manager.tail_host_blocks.copy_(torch.tensor(HOST_BLOCKS, dtype=torch.int32, device=self.device))
        manager.tail_confirmed.copy_(torch.tensor([PAGE - 2, 2 * PAGE - 3], dtype=torch.int32, device=self.device))
        for layer in range(len(NAMES)):
            for plane, cache in enumerate((self.keys[layer], self.values[layer])):
                if not cache.numel():
                    continue
                for pool in range(POOLS):
                    for parity in range(2):
                        # Followers deliberately hold different bytes: only owner may PUT.
                        seed = 101 + phase * 67 + layer * 17 + plane * 9 + pool * 3 + parity
                        payload = _payload(self.packed, cache.shape[-1], seed + self.rank * 113)
                        start = STRIDE - 3 * PAGE + parity * 2 * PAGE
                        cache[pool, start : start + PAGE, 0].copy_(payload.to(self.device))
                        manager.tail_tags[plane, layer, pool, parity] = parity
                        manager.tail_valid[plane, layer, pool, parity].fill_(1)
                        manager.tail_dirty[plane, layer, pool, parity] = 1
                        if (pool, parity) in SELECTED:
                            self.expected[layer][plane][HOST_BLOCKS[pool][parity], :, 0].copy_(
                                _payload(self.packed, cache.shape[-1], seed)
                            )
        torch.npu.synchronize(self.device)

    def successful_put(self):
        manager, backend = self.manager, self.backend
        before = manager.tail_dirty.cpu().clone()
        checked, finalized = [], []
        original_check, original_finalize = manager._check_kvio_tp_step, backend.finalize_writeback
        original_transfer = backend.primitive.transfer

        def check(phase, error=None):
            if phase == "PUT/Wait and generation validation":
                torch.testing.assert_close(manager.tail_dirty.cpu(), before)
            original_check(phase, error)
            checked.append(phase)

        def finalize(dirty, *, record_io):
            assert "PUT/Wait and generation validation" in checked
            torch.testing.assert_close(dirty.cpu(), before)
            finalized.append(record_io)
            original_finalize(dirty, record_io=record_io)

        def transfer(opcode=GET_OPCODE):
            if opcode == MOCK_PUT_OPCODE:
                self.put_calls += 1
            return original_transfer(opcode)

        with (
            patch.object(manager, "_check_kvio_tp_step", side_effect=check),
            patch.object(backend, "finalize_writeback", side_effect=finalize),
            patch.object(backend.primitive, "transfer", side_effect=transfer),
        ):
            manager.writeback_completed_blocks(self.common, self.sampled)
        torch.npu.synchronize(self.device)
        assert checked == ["forward", "PUT/Wait and generation validation", "dirty publication"]
        assert finalized == [self.rank == 0]
        assert manager.tail_writeback_done is not None
        expected_dirty = before.clone()
        for pool, parity in SELECTED:
            expected_dirty[:, :, pool, parity] = 0
        torch.testing.assert_close(manager.tail_dirty.cpu(), expected_dirty)
        descriptors = len(SELECTED) * len(NAMES) * (1 if self.packed else 2)
        expected_bytes = len(SELECTED) * len(NAMES) * PAGE * sum(self.widths) * self.dtype.itemsize
        stats = backend.stats
        assert stats["put_calls"] == self.put_calls == (1 if self.rank == 0 else 0)
        assert stats["put_descriptors"] == (descriptors if self.rank == 0 else 0)
        assert stats["put_bytes"] == (expected_bytes if self.rank == 0 else 0)
        dist.barrier()
        self.check_remote()

    def reject_peer_failure(self):
        """Peer validation failure rejects both ranks now and on the next step."""
        manager, backend = self.manager, self.backend
        self.arm_tail(phase=2)
        before = manager.tail_dirty.cpu().clone()
        stats_before = backend.stats
        manager.tail_writeback_done = None
        if self.rank == self.failure_rank:
            manager.tail_host_blocks[0, 0] = REMOTE_PAGES + 7
        original_transfer = backend.primitive.transfer
        submitted = []

        def transfer(opcode=GET_OPCODE):
            submitted.append(opcode)
            return original_transfer(opcode)

        with patch.object(backend.primitive, "transfer", side_effect=transfer):
            with pytest.raises(RuntimeError, match=f"KVIO TP{self.world_size}.*group"):
                manager.writeback_completed_blocks(self.common, self.sampled)
            torch.npu.synchronize(self.device)
            torch.testing.assert_close(manager.tail_dirty.cpu(), before)
            assert manager.tail_writeback_done is None
            first_code = backend.error_code()
            assert first_code != 0
            attempts = len(submitted)
            # Fix the input; the poisoned context must still block every rank.
            manager.tail_host_blocks.copy_(torch.tensor(HOST_BLOCKS, dtype=torch.int32, device=self.device))
            with pytest.raises(RuntimeError, match=f"KVIO TP{self.world_size}.*group"):
                manager.writeback_completed_blocks(self.common, self.sampled)
            assert backend.error_code() == first_code
            assert len(submitted) == attempts
            assert manager.tail_writeback_done is None
            torch.testing.assert_close(manager.tail_dirty.cpu(), before)
        statuses = [None] * self.world_size
        dist.all_gather_object(statuses, backend.error_code())
        assert len(set(statuses)) == 1
        for metric in ("put_calls", "put_descriptors", "put_bytes"):
            assert backend.stats[metric] == stats_before[metric]


def _worker(rank, rendezvous, path, packed, result_queue, world_size=WORLD_SIZE, failure_rank=None):
    store, case = None, None
    result = {"rank": rank, "passed": False}
    try:
        torch.npu.set_device(rank)
        dist.init_process_group(
            "gloo",
            init_method=f"file://{rendezvous}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=GROUP_TIMEOUT),
        )
        _, _, nbytes = _layout(packed)
        if rank == 0:
            store = KVIOSharedStore.create(path, nbytes, device=f"npu:{rank}")
        dist.barrier()
        if rank != 0:
            store = KVIOSharedStore.attach(path, nbytes, device=f"npu:{rank}")
        identities = [None] * world_size
        dist.all_gather_object(identities, store.audit_identity)
        assert len({(entry["st_dev"], entry["st_ino"], entry["size"]) for entry in identities}) == 1
        assert all(entry["payload_bytes"] == nbytes for entry in identities)
        if rank == 0:
            Path(path).unlink()
        dist.barrier()
        assert not Path(path).exists()
        case = _TPCase(rank, store, packed, world_size, failure_rank)
        assert case.backend.remote_pool.device.type == "cpu"
        assert case.backend.remote_pool.data_ptr() == store.tensor.data_ptr()
        case.cpu_write(phase=0)
        case.check_remote()
        case.get()
        case.cpu_write(phase=1)
        case.get()
        case.arm_tail(phase=1)
        case.successful_put()
        case.get()
        # Check CPU writes after both NPUs already read the owner's new bytes.
        case.cpu_write(phase=3)
        case.get()
        case.reject_peer_failure()
        result.update(passed=True, identity=store.audit_identity, put_calls=case.put_calls)
    except Exception:
        result["error"] = traceback.format_exc()
        print(f"KVIO TP{world_size} rank {rank} failed:\n{result['error']}", flush=True)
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
        report_path = Path(path).with_name(f"rank-{rank}.json")
        result["report_path"] = str(report_path)
        report_path.write_text(json.dumps(result, indent=2) + "\n")
        if not result["passed"]:
            print(json.dumps(result, indent=2), flush=True)
        result_queue.put(result)


@pytest.mark.parametrize("packed", [False, True], ids=["bf16-k-rope", "c8-packed"])
def test_kvio_tp2_shared_store_owner_put_and_peer_failure(tmp_path, packed):
    _run_workers(tmp_path, packed)


def _run_workers(tmp_path, packed, *, world_size=WORLD_SIZE, failure_rank=None, worker=_worker):
    """Use independent processes and real collectives, with bounded shutdown."""
    if world_size not in (2, 4, 8):
        raise ValueError("Device fixtures require TP2, TP4 or TP8")
    failure_rank = world_size - 1 if failure_rank is None else failure_rank
    if type(failure_rank) is not int or not 0 < failure_rank < world_size:
        raise ValueError("Failure injection must target a nonowner rank")
    context = mp.get_context("spawn")
    result_queue = context.Queue()
    path, rendezvous = tmp_path / "cold.kv", tmp_path / "gloo"
    processes = [
        context.Process(
            target=worker,
            args=(rank, str(rendezvous), str(path), packed, result_queue, world_size, failure_rank),
        )
        for rank in range(world_size)
    ]
    results = []
    deadline = time.monotonic() + max(WORKER_TIMEOUT, GROUP_TIMEOUT * world_size)
    try:
        for process in processes:
            process.start()
        try:
            for _ in processes:
                results.append(result_queue.get(timeout=max(1, deadline - time.monotonic())))
        except queue.Empty:
            pytest.fail(
                f"KVIO TP{world_size} workers timed out; "
                f"exits={[process.exitcode for process in processes]}, results={results}"
            )
        for process in processes:
            process.join(timeout=30)
        assert all(process.exitcode == 0 for process in processes), results
        if not all(result["passed"] for result in results):
            pytest.fail("\n\n".join(json.dumps(result, indent=2) for result in results), pytrace=False)
        assert {result["rank"] for result in results} == set(range(world_size))
        assert len({(r["identity"]["st_dev"], r["identity"]["st_ino"], r["identity"]["size"]) for r in results}) == 1
        assert not path.exists(), "shared segment path must not remain after detach"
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
