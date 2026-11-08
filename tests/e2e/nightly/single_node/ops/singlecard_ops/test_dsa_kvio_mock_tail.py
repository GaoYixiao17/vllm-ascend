# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""KVIO mock tail integration through descriptor PUT, without RDMA/MemFabric.

Uses the same prepare/Prolog/accepted-page helpers as the existing sparse KV
tail tests, through the actual manager and its KVIO remote segment views.
"""

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_backend import KVIOBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager
from vllm_ascend.ops.triton.sparse_offload_plan import prolog_slots

PAGE_SIZE = 128
HOT_SLOTS = 16384
HOT_STRIDE = HOT_SLOTS + 3 * PAGE_SIZE
VERIFY_WIDTH = 4
REMOTE_PAGES = 4
LAYER = "model.layers.0.self_attn"
REMOTE_PAGE_TABLE = [3, 2, 1, 0]


class _TailCase:
    def __init__(self, packed):
        self.dtype = torch.int8 if packed else torch.bfloat16
        key_width, value_width = (656, 0) if packed else (512, 64)
        keys = [torch.zeros((1, HOT_STRIDE, key_width), dtype=self.dtype, device="npu")]
        values = [torch.zeros((1, HOT_STRIDE, value_width), dtype=self.dtype, device="npu")]
        host_keys = [torch.full((REMOTE_PAGES, PAGE_SIZE, key_width), -7, dtype=self.dtype, device="cpu")]
        host_values = [torch.full((REMOTE_PAGES, PAGE_SIZE, value_width), -9, dtype=self.dtype, device="cpu")]
        self.backend = KVIOBackend([LAYER], keys, values, host_keys, host_values, VERIFY_WIDTH)
        self.backend.upload_snapshot(LAYER, host_keys[0], host_values[0])
        self.manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
        self.manager.num_layers = self.manager.npu_pool_capacity = self.manager.tp_size = 1
        self.manager.tp_rank = 0
        self.manager.block_size = PAGE_SIZE
        self.manager.offload_layer_names = [LAYER]
        self.manager.layer_name_to_offload_id = {LAYER: 0}
        self.manager.topk_buffers_k, self.manager.topk_buffers_v = keys, values
        self.manager.kvio_backend = self.backend
        self.manager.kvio_stream = torch.npu.Stream()
        self.manager.addr_k_bases = [keys[0].data_ptr()]
        self.manager.addr_v_bases = [values[0].data_ptr()]
        remote_key, remote_value = self.backend.remote_caches(LAYER)
        self.manager.gvas_k_bases = [remote_key.data_ptr()]
        self.manager.gvas_v_bases = [remote_value.data_ptr()]
        self.manager._initialize_tail_pages(keys[0].device)
        self.metadata = SimpleNamespace(
            num_decodes=1,
            req_ids_tensor=torch.ones(1, dtype=torch.int64, device="npu"),
            seq_lens=torch.zeros(1, dtype=torch.int32, device="npu"),
            cum_query_lens=torch.zeros(1, dtype=torch.int32, device="npu"),
            block_table=torch.tensor([REMOTE_PAGE_TABLE], dtype=torch.int32, device="npu"),
        )
        self.expected_remote = [host_keys[0].clone(), host_values[0].clone()]
        self.accepted = []
        for source in self.expected_remote:
            # Logical page zero initially resides at physical page three.
            logical = torch.empty_like(source)
            for page, physical in enumerate(REMOTE_PAGE_TABLE):
                logical[page].copy_(source[physical])
            self.accepted.append(logical.view(-1, source.shape[-1]) if source.numel() else source)

    def produce(self, prefix, width, iteration):
        self.metadata.seq_lens.fill_(prefix + width)
        self.metadata.cum_query_lens.fill_(width)
        self.manager.prepare_npu_tail_pages(LAYER, self.metadata)
        slots = prolog_slots(
            torch.zeros(width, dtype=torch.int32, device="npu"),
            self.metadata.req_ids_tensor,
            self.metadata.cum_query_lens,
            width,
            VERIFY_WIDTH,
            HOT_SLOTS,
            HOT_STRIDE,
            1,
            positions=torch.arange(prefix, prefix + width, dtype=torch.int64, device="npu"),
            fused_layout=True,
            page_size=PAGE_SIZE,
        )
        payloads = []
        for plane, cache in enumerate((self.manager.topk_buffers_k[0], self.manager.topk_buffers_v[0])):
            if not cache.numel():
                payloads.append(None)
                continue
            payload = (
                (torch.arange(width, dtype=torch.int32, device="npu") + iteration * VERIFY_WIDTH + plane + 1)
                .remainder(97)
                .to(self.dtype)[:, None]
                .expand(width, cache.shape[-1])
                .contiguous()
            )
            torch_npu.npu_scatter_nd_update_(cache.view(-1, cache.shape[-1]), slots[:, None], payload)
            payloads.append(payload.cpu())
        return payloads

    def commit(self, count):
        sampled = torch.full((1, VERIFY_WIDTH), -1, dtype=torch.int32, device="npu")
        sampled[:, :count].fill_(42)
        self.manager.writeback_completed_blocks(SimpleNamespace(num_decodes=1), sampled)
        torch.npu.synchronize()
        assert not self.manager.tail_errors.cpu().any()

    def check_remote(self):
        for actual, expected in zip(self.backend.remote_caches(LAYER), self.expected_remote):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("packed", [False, True], ids=["bf16-k-rope", "c8-packed"])
def test_kvio_tail_cross_block_and_mtp_rejection(packed):
    case = _TailCase(packed)
    # Produce across the first boundary, reject everything, then overwrite
    # rejected rows with different payloads before accepting a full page.
    steps = [(125, 0), (125, 1), (126, 2), (128, 4)]
    steps.extend((prefix, 4) for prefix in range(132, 256, VERIFY_WIDTH))
    steps.append((256, 1))  # Reuse the clean even-parity tail for page two.
    previously_committed = 0
    for iteration, (prefix, count) in enumerate(steps):
        payloads = case.produce(prefix, VERIFY_WIDTH, iteration)
        for accepted, payload in zip(case.accepted, payloads):
            if payload is not None:
                accepted[prefix : prefix + count].copy_(payload[:count])
        case.commit(count)
        complete_pages = (prefix + count) // PAGE_SIZE
        for logical in range(previously_committed, complete_pages):
            for expected, accepted in zip(case.expected_remote, case.accepted):
                if expected.numel():
                    expected[REMOTE_PAGE_TABLE[logical]].copy_(
                        accepted[logical * PAGE_SIZE : (logical + 1) * PAGE_SIZE]
                    )
        previously_committed = complete_pages
        case.check_remote()
        if count == 0:
            assert case.backend.stats["mock_writeback_planes"] == 0
            assert case.manager.tail_dirty.cpu().any()
    plane_count = 1 if packed else 2
    assert case.backend.stats["mock_writeback_planes"] == 2 * plane_count
    bytes_per_token = sum(t.shape[-1] * t.element_size() for t in case.backend.remote_caches(LAYER))
    assert case.backend.stats["mock_writeback_bytes"] == 2 * PAGE_SIZE * bytes_per_token
    assert case.backend.stats["get_descriptors"] == 0


@pytest.mark.parametrize("packed", [False, True], ids=["bf16-k-rope", "c8-packed"])
def test_kvio_last_accepted_token_commits_without_next_prepare(packed):
    case = _TailCase(packed)
    payloads = case.produce(PAGE_SIZE - 1, 1, 0)
    case.check_remote()
    # The commit must use its private tail route after borrowed metadata has
    # been recycled, as happens at request completion with async preparation.
    case.metadata.req_ids_tensor.zero_()
    case.metadata.seq_lens.zero_()
    case.metadata.cum_query_lens.zero_()
    case.metadata.block_table.fill_(-1)
    case.commit(1)
    for expected, payload in zip(case.expected_remote, payloads):
        if payload is not None:
            expected[REMOTE_PAGE_TABLE[0], PAGE_SIZE - 1].copy_(payload[0])
    case.check_remote()
    assert not case.manager.tail_dirty.cpu().any()
    assert case.backend.stats["mock_writeback_planes"] == (1 if packed else 2)
