# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Small byte-exact KVIO Graph, snapshot and context-isolation checks.

The transport is the device-copy mock, not production UB/RDMA.
"""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import NativeUrmaStorage
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager

CONTROL = 2080
TOPK = 2048
PAGE = 128
STRIDE = 256
ROWS = 4
POOLS = 2
HOST_PAGES = 4
LAYERS = 2
REPLAYS = 128
POISON = 197


class _SmallGraphCase:
    def __init__(self, dtype):
        packed = dtype != torch.bfloat16
        widths = (656, 0) if packed else (512, 64)
        self.names = [f"model.layers.{layer}.self_attn" for layer in range(LAYERS)]
        self.keys = [torch.zeros((POOLS, STRIDE, widths[0]), dtype=dtype, device="npu") for _ in self.names]
        self.values = [torch.zeros((POOLS, STRIDE, widths[1]), dtype=dtype, device="npu") for _ in self.names]
        hosts = [[torch.zeros((HOST_PAGES, PAGE, width), dtype=dtype) for _ in self.names] for width in widths]
        self.backend = NativeUrmaStorage(self.names, self.keys, self.values, *hosts, max_rows=ROWS)
        self.manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
        self.manager.native_storage = self.backend
        self.manager.kvio_stream = torch.npu.Stream()
        self.manager.offload_layer_names = self.names
        self.manager.layer_name_to_offload_id = {name: index for index, name in enumerate(self.names)}
        self.manager.topk_buffers_k, self.manager.topk_buffers_v = self.keys, self.values
        self.manager.block_size = PAGE
        self.member = torch.zeros((ROWS, 1, CONTROL + 16), dtype=torch.int16, device="npu")
        self.member[:, :, CONTROL + 6] = STRIDE
        self.plan = SimpleNamespace(
            topk=torch.full((ROWS, TOPK), -1, dtype=torch.int32, device="npu"),
            block_table=torch.arange(POOLS * STRIDE // PAGE, dtype=torch.int32, device="npu").reshape(POOLS, -1),
            control_offset=CONTROL,
            common_inputs=SimpleNamespace(
                stable_prefix_lens=torch.full((ROWS,), HOST_PAGES * PAGE, dtype=torch.int32, device="npu"),
                full_kv_block_table=torch.empty((ROWS, HOST_PAGES), dtype=torch.int32, device="npu"),
            ),
        )
        self.ready = [torch.empty_like(self.member) for _ in self.names]
        self.observed = [
            [torch.empty_like(cache.view(torch.uint8)) for cache in pair] for pair in zip(self.keys, self.values)
        ]
        self.source = torch.empty_like(self.backend.remote_pool)
        self.base_source = torch.arange(self.source.numel(), dtype=torch.int32).remainder(256).to(torch.int16)
        self.graph = None
        self.routes = []

    def inputs(self, step, count):
        self.source_cpu = (self.base_source + (17 * step) % 256).remainder(256).to(torch.uint8)
        self.source.copy_(self.source_cpu)
        topk = torch.full((ROWS, TOPK), -1, dtype=torch.int32)
        member = torch.zeros((ROWS, 1, CONTROL + 16), dtype=torch.int16)
        member[:, :, CONTROL + 6] = STRIDE
        table = torch.empty((ROWS, HOST_PAGES), dtype=torch.int32)
        self.routes = []
        tokens = (0, 2, 127, 128, 144, 255, 383)
        for row in range(ROWS):
            pool = (row // 2 + step // 8) % POOLS
            member[row, 0, CONTROL + 4] = pool
            table[row] = torch.roll(torch.tensor([3, 1, 2, 0], dtype=torch.int32), (step + row) % HOST_PAGES)
            routes = []
            for rank in range(max(count - row, 0)):
                token = (tokens[rank] + step % 29) % (HOST_PAGES * PAGE)
                slot = row % 2 * 64 + step % 4 * 8 + rank
                topk[row, rank] = token
                member[row, 0, CONTROL - TOPK + rank] = -slot - 1
                physical = int(table[row, token // PAGE]) * PAGE + token % PAGE
                routes.append((pool * STRIDE + slot, physical))
            self.routes.extend(routes)
        self.plan.topk.copy_(topk)
        self.member.copy_(member)
        self.plan.common_inputs.full_kv_block_table.copy_(table)
        for cache in (*self.keys, *self.values):
            cache.view(torch.uint8).fill_(POISON)

    def run(self):
        self.backend.remote_pool.copy_(self.source)
        for layer, name in enumerate(self.names):
            self.manager.gather_kv(
                name, self.plan, self.member, consumer_plan=self.ready[layer],
                purpose="hidden_state" if layer == 0 else "indexshare",
            )
            for observed, cache in zip(self.observed[layer], (self.keys[layer], self.values[layer])):
                observed.copy_(cache.view(torch.uint8))

    def capture(self):
        self.inputs(0, 7)
        self.run()
        torch.npu.synchronize()
        self.backend.check_step()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph):
            self.run()
        torch.npu.synchronize()
        self.backend.device_counters.zero_()
        self.backend.prefetch_counters.zero_()

    def addresses(self):
        return tuple(t.data_ptr() for t in (
            self.backend.remote_pool, self.source, self.member, self.plan.topk, *self.ready,
            *self.keys, *self.values, *vars(self.backend.primitive.workspace).values(),
        ))

    def check_bytes(self):
        for layer, name in enumerate(self.names):
            metadata = self.backend.host_metadata(name)
            for observed, host in zip(self.observed[layer], metadata):
                if not observed.numel():
                    continue
                actual = observed.reshape(POOLS * STRIDE, -1).cpu()
                gold = torch.full_like(actual, POISON)
                width = actual.shape[-1]
                for slot, physical in self.routes:
                    begin = int(host[0]) + physical * width
                    gold[slot].copy_(self.source_cpu[begin : begin + width])
                torch.testing.assert_close(actual, gold, atol=0, rtol=0)

    def close(self):
        if self.graph is not None:
            self.graph.reset()
            self.graph = None
        self.backend.close()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int8, torch.float8_e4m3fn], ids=["bf16", "int8", "fp8"])
def test_kvio_multistream_graph_soak_preserves_bytes_and_memory(dtype):
    torch.npu.set_device(0)
    case = _SmallGraphCase(dtype)
    try:
        case.capture()
        addresses = case.addresses()
        total_descriptors = 0
        baseline = None
        for step in range(REPLAYS):
            count = (0, 1, 7, 3, 5, 2, 0, 4)[step % 8]
            case.inputs(step + 1, count)
            case.graph.replay()
            torch.npu.synchronize()
            case.backend.check_step()
            case.check_bytes()
            planes = 2 if dtype == torch.bfloat16 else 1
            total_descriptors += LAYERS * len(case.routes) * planes
            stats = case.backend.stats
            assert stats["gather_calls"] == LAYERS * (step + 1)
            assert stats["get_descriptors"] == total_descriptors
            assert case.addresses() == addresses
            if step == 15:
                baseline = torch.npu.memory_allocated()
            elif step > 15:
                assert torch.npu.memory_allocated() <= baseline + 1024**2
    finally:
        case.close()


@pytest.mark.parametrize("device_ids", [False, True], ids=["cpu-block-ids", "npu-block-ids"])
def test_fp8_partial_snapshot_preserves_every_byte_and_other_layers(device_ids):
    torch.npu.set_device(0)
    case = _SmallGraphCase(torch.float8_e4m3fn)
    try:
        case.backend.remote_pool.fill_(91)
        target = case.backend.remote_caches(case.names[0])[0]
        expected = torch.full(target.shape, 91, dtype=torch.uint8)
        for step in range(8):
            ids = torch.tensor([3, 1] if step % 2 == 0 else [0, 2], dtype=torch.int64)
            source = (
                (torch.arange(2 * PAGE * 656).reshape(2, PAGE, 656) + 37 * step)
                .remainder(256).to(torch.uint8)
            )
            case.backend.upload_snapshot(
                case.names[0], source.view(torch.float8_e4m3fn), block_ids=ids.npu() if device_ids else ids
            )
            expected.index_copy_(0, ids, source)
            torch.testing.assert_close(target.view(torch.uint8).cpu(), expected, atol=0, rtol=0)
            other = case.backend.remote_caches(case.names[1])[0].view(torch.uint8).cpu()
            assert (other == 91).all()
        before = target.view(torch.uint8).cpu()
        with pytest.raises(ValueError, match="block IDs"):
            case.backend.upload_snapshot(case.names[0], source.view(torch.float8_e4m3fn), block_ids=ids[:1])
        torch.testing.assert_close(target.view(torch.uint8).cpu(), before, atol=0, rtol=0)
    finally:
        case.close()


@pytest.mark.parametrize("failure", ["slot", "page"])
def test_poisoned_fp8_graph_does_not_poison_another_context_or_rebuild(failure):
    torch.npu.set_device(0)
    broken, healthy = _SmallGraphCase(torch.float8_e4m3fn), _SmallGraphCase(torch.float8_e4m3fn)
    rebuilt = None
    try:
        broken.capture()
        healthy.capture()
        broken.inputs(1, 1)
        if failure == "slot":
            broken.member[0, 0, CONTROL - TOPK] = -32768
        else:
            broken.plan.common_inputs.full_kv_block_table.fill_(HOST_PAGES)
        for step in range(4):
            if step:
                broken.inputs(step + 1, 1)
            broken.graph.replay()
            torch.npu.synchronize()
            with pytest.raises(RuntimeError, match="poisoned"):
                broken.backend.check_step()
            for key in broken.keys:
                assert (key.view(torch.uint8).cpu() == POISON).all()
            healthy.inputs(step + 1, 7)
            healthy.graph.replay()
            torch.npu.synchronize()
            healthy.backend.check_step()
            healthy.check_bytes()
        broken.close()
        with pytest.raises(RuntimeError, match="closed"):
            broken.backend.check_step()
        rebuilt = _SmallGraphCase(torch.float8_e4m3fn)
        rebuilt.capture()
        rebuilt.inputs(23, 5)
        rebuilt.graph.replay()
        torch.npu.synchronize()
        rebuilt.backend.check_step()
        rebuilt.check_bytes()
    finally:
        broken.close()
        healthy.close()
        if rebuilt is not None:
            rebuilt.close()
