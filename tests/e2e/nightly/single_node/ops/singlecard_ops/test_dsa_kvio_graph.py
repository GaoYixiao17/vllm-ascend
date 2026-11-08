# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Full replay error lifetime and resident-SFA safety for device KVIO mocks."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.test_dsa_kvio_mock_tail import (
    PAGE_SIZE,
    REMOTE_PAGE_TABLE,
    VERIFY_WIDTH,
    _TailCase,
)
from vllm_ascend.attention.sfa_kv_offload import DeviceOperator
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_backend import KVIOBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager
from vllm_ascend.ops.triton.sparse_offload_plan import resident_plan_inputs

CONTROL = 2080
TOPK = 2048
STRIDE = 2048


def make_backend(packed, layers=2):
    names = [f"model.layers.{index}.self_attn" for index in range(layers)]
    dtype, k_width, v_width = (torch.int8, 656, 0) if packed else (torch.bfloat16, 512, 64)
    keys = [torch.zeros((1, STRIDE, k_width), dtype=dtype, device="npu") for _ in names]
    values = [torch.zeros((1, STRIDE, v_width), dtype=dtype, device="npu") for _ in names]
    host_keys = [torch.zeros((4, PAGE_SIZE, k_width), dtype=dtype) for _ in names]
    host_values = [torch.zeros((4, PAGE_SIZE, v_width), dtype=dtype) for _ in names]
    backend = KVIOBackend(names, keys, values, host_keys, host_values, max_rows=1)
    member = torch.zeros((1, 1, CONTROL + 16), dtype=torch.int16, device="npu")
    member[:, 0, CONTROL + 6] = STRIDE
    plan = SimpleNamespace(
        topk=torch.full((1, TOPK), -1, dtype=torch.int32, device="npu"),
        block_table=torch.arange(STRIDE // PAGE_SIZE, dtype=torch.int32, device="npu").reshape(1, -1),
        control_offset=CONTROL,
        common_inputs=SimpleNamespace(
            stable_prefix_lens=torch.tensor([256], dtype=torch.int32, device="npu"),
            full_kv_block_table=torch.tensor([[2, 0]], dtype=torch.int32, device="npu"),
        ),
    )
    return backend, names, keys, values, plan, member


def set_misses(plan, member, count):
    plan.topk.fill_(-1)
    member[:, 0, CONTROL - TOPK : CONTROL].zero_()
    if count:
        plan.topk[:, :count] = torch.arange(count, dtype=torch.int32, device="npu")
        member[:, 0, CONTROL - TOPK : CONTROL - TOPK + count] = (
            -torch.arange(1, count + 1, dtype=torch.int32, device="npu")
        ).to(torch.int16)


def stable_addresses(backend, plan):
    return (
        backend.remote_pool.data_ptr(),
        backend.consumer_plan.data_ptr(),
        backend.error_latch.data_ptr(),
        backend.device_counters.data_ptr(),
        backend.primitive._region_table.data_ptr(),
        plan.block_table.data_ptr(),
        *(tensor.data_ptr() for tensor in backend.primitive.local_regions),
        *(tensor.data_ptr() for tensor in vars(backend.primitive.workspace).values()),
    )


@pytest.mark.parametrize("packed", [False, True], ids=["bf16-k-rope", "c8-packed"])
@pytest.mark.parametrize("side_stream", [False, True], ids=["default-capture", "explicit-transfer-stream"])
def test_graph_reuses_addresses_and_counts_actual_dynamic_submissions(packed, side_stream):
    backend, names, keys, values, plan, member = make_backend(packed)
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.kvio_backend = backend
    manager.kvio_stream = torch.npu.Stream() if side_stream else None
    manager.offload_layer_names = names
    manager.layer_name_to_offload_id = {name: index for index, name in enumerate(names)}
    manager.topk_buffers_k, manager.topk_buffers_v = keys, values
    manager.block_size = PAGE_SIZE
    source_payload = torch.ones_like(backend.remote_pool)
    observed_keys = [torch.empty_like(key) for key in keys]
    observed_values = [torch.empty_like(value) for value in values]

    def run():
        # Producer writes inside capture exercise the actual fork dependency.
        backend.remote_pool.copy_(source_payload)
        for index, (name, key, value) in enumerate(zip(names, keys, values)):
            if side_stream:
                manager.gather_kv(name, plan, member)
            else:
                backend.gather(name, plan, member, key, value, PAGE_SIZE)
            # A producer-stream consumer makes a missing join observable.
            observed_keys[index].copy_(key)
            observed_values[index].copy_(value)

    set_misses(plan, member, 1)
    run()
    backend.check_step()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    addresses = stable_addresses(backend, plan)
    backend.device_counters.zero_()
    descriptors = 0
    try:
        for step, count in enumerate([0, 1, 7, 2, 0] * 2):
            set_misses(plan, member, count)
            source_payload.fill_(step + 1)
            backend.remote_pool.zero_()
            for local in backend.primitive.local_regions:
                local.zero_()
            graph.replay()
            torch.npu.synchronize()
            backend.check_step()
            planes = 1 if packed else 2
            descriptors += len(names) * count * planes
            assert backend.device_counters.cpu().tolist() == [len(names) * (step + 1), descriptors]
            assert backend.stats["get_descriptors"] == descriptors
            assert stable_addresses(backend, plan) == addresses
            for key, value in zip(observed_keys, observed_values):
                for local in (key, value):
                    if not local.numel():
                        continue
                    payload = local.view(torch.uint8).reshape(STRIDE, -1).cpu()
                    assert (payload[:count] == step + 1).all()
                    assert not payload[count:].any()
    finally:
        graph.reset()
        torch.npu.synchronize()


@pytest.mark.parametrize("packed", [False, True], ids=["bf16-k-rope", "c8-packed"])
def test_graph_first_error_survives_layers_replays_and_real_allmasked_sfa(packed):
    backend, names, keys, values, plan, member = make_backend(packed)
    follower_member = member.clone()
    query = torch.zeros((1, 16, 512), dtype=torch.bfloat16, device="npu")
    rope = torch.zeros((1, 16, 64), dtype=torch.bfloat16, device="npu")
    cumulative = torch.ones(1, dtype=torch.int32, device="npu")
    lengths = torch.full((1,), STRIDE, dtype=torch.int32, device="npu")
    impl = SimpleNamespace(scale=576**-0.5, sfa_qsfa_tile_size=128, qk_rope_head_dim=64)

    def run():
        for index, (name, key, value) in enumerate(zip(names, keys, values)):
            layer_member = member if index == 0 else follower_member
            ready = backend.gather(name, plan, layer_member, key, value, PAGE_SIZE)
        indices, table = resident_plan_inputs(plan.topk, ready, plan.block_table, CONTROL)
        output = DeviceOperator.execute_sparse_flash_attention_process(
            impl,
            query,
            rope,
            (
                keys[-1].view(-1, PAGE_SIZE, 1, keys[-1].shape[-1]),
                values[-1].view(STRIDE // PAGE_SIZE, PAGE_SIZE, 1, values[-1].shape[-1]),
            ),
            indices,
            None,
            cumulative,
            lengths,
            block_table=table,
        )
        return backend.guard_attention_output(output), indices, table

    set_misses(plan, member, 1)
    follower_member.copy_(member)
    run()
    backend.check_step()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output, indices, table = run()
    backend.device_counters.zero_()
    try:
        # A real plan failure, not an externally prefilled latch.
        member[0, 0, CONTROL - TOPK] = -32768
        for replay in range(3):
            if replay:
                set_misses(plan, member, 1)
            backend.remote_pool.fill_(17)
            for local in backend.primitive.local_regions:
                local.zero_()
            graph.replay()
            torch.npu.synchronize()  # Native all-masked SFA must not fault.
            with pytest.raises(RuntimeError):
                backend.check_step()
            assert backend.error_latch.cpu().item() != 0
            assert backend.device_counters.cpu().tolist() == [2 * (replay + 1), 0]
            assert (indices.cpu() == -1).all()
            assert not table.cpu().any()
            assert torch.isfinite(output.cpu()).all()
            assert not output.cpu().any()
            assert not keys[0].cpu().any()
            assert not keys[1].cpu().any()
    finally:
        graph.reset()
        torch.npu.synchronize()


@pytest.mark.parametrize("packed", [False, True], ids=["bf16-k-rope", "c8-packed"])
@pytest.mark.parametrize("accepted", [0, 1, 2, 3, 4])
def test_target_graph_then_tail_commit_obeys_mtp_without_another_prepare(packed, accepted):
    case = _TailCase(packed)
    prefix = PAGE_SIZE - max(accepted, 1)
    payloads = case.produce(prefix, VERIFY_WIDTH, 0)
    sampled = torch.full((1, VERIFY_WIDTH), -1, dtype=torch.int32, device="npu")
    metadata = SimpleNamespace(num_decodes=1)
    keys, values = case.manager.topk_buffers_k, case.manager.topk_buffers_v
    member = torch.zeros((1, 1, CONTROL + 16), dtype=torch.int16, device="npu")
    member[:, 0, CONTROL + 6] = keys[0].shape[1]
    plan = SimpleNamespace(
        topk=torch.full((1, TOPK), -1, dtype=torch.int32, device="npu"),
        block_table=torch.arange(keys[0].shape[1] // PAGE_SIZE, dtype=torch.int32, device="npu").reshape(1, -1),
        control_offset=CONTROL,
        common_inputs=SimpleNamespace(
            stable_prefix_lens=torch.tensor([prefix], dtype=torch.int32, device="npu"),
            full_kv_block_table=case.metadata.block_table,
        ),
    )
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        case.backend.gather(case.manager.offload_layer_names[0], plan, member, keys[0], values[0], PAGE_SIZE)
    try:
        sampled[:, :accepted].fill_(42)
        graph.replay()
        torch.npu.synchronize()
        case.backend.check_step()
        # The scheduler accepts tokens and commits outside the target graph.
        # No second prepare is allowed to rescue the final accepted boundary.
        case.manager.writeback_completed_blocks(metadata, sampled)
        torch.npu.synchronize()
        assert not case.manager.tail_errors.cpu().any()
        if accepted:
            for expected, payload in zip(case.expected_remote, payloads):
                if payload is not None:
                    expected[REMOTE_PAGE_TABLE[0], prefix:PAGE_SIZE].copy_(payload[:accepted])
        case.check_remote()
        expected_planes = (1 if packed else 2) if accepted else 0
        assert case.backend.stats["mock_writeback_planes"] == expected_planes
    finally:
        graph.reset()
        torch.npu.synchronize()
