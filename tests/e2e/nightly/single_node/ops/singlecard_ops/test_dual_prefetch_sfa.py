# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Gather and legacy fused SFA consumers with their own mapped Host pool."""

import socket
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.sfa_kv_offload import DeviceOperator
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_prefetch import DsaIndexSharePrefetch
from vllm_ascend.ops.triton.sparse_offload_plan import legacy_overlap_membership, resident_plan_inputs
from vllm_ascend.utils import enable_custom_op


@pytest.fixture(scope="module")
def indexshare_host_pool():
    if not enable_custom_op() or not hasattr(torch.ops._C_ascend, "dsa_kv_gather"):
        pytest.skip("Build independent Gather and SFA custom operators first")
    offload = pytest.importorskip("memfabric_hybrid").offload
    torch.npu.set_device(0)
    config = offload.OffloadConfig()
    config.device_id, config.rank_id, config.world_size = 0, 0, 1
    config.scene = offload.Scene.SHARED
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        config.store_url = f"tcp://127.0.0.1:{listener.getsockname()[1]}"
    config.reserve_size = config.alloc_size = 128 * 1024 * 1024
    assert offload.initialize(config) == 0
    yield offload
    torch.npu.synchronize()
    offload.uninitialize()


@pytest.mark.parametrize(
    "consumer,dtype",
    [
        ("independent", torch.int8),
        ("independent", torch.bfloat16),
        ("independent", torch.float16),
        ("legacy", torch.bfloat16),
        ("legacy", torch.float16),
    ],
)
@pytest.mark.parametrize("graph_mode", [False, True])
def test_gather_sfa_consumers(consumer, dtype, graph_mode, indexshare_host_pool):
    """Real Host misses, private ready plans, pool permutation and graph replay."""
    torch.manual_seed(20261106)
    rows, page, control, heads = 4, 128, 2080, 16
    stride = 2048
    packed = dtype == torch.int8
    width, rope_width = (656, 0) if packed else (512, 64)
    host_k = indexshare_host_pool.empty((2, page, width), dtype=dtype)
    host_v = (
        indexshare_host_pool.empty((2, page, rope_width), dtype=dtype)
        if rope_width
        else torch.empty(2, page, 0, dtype=dtype)
    )
    query = torch.randn(rows, heads, 512, dtype=torch.bfloat16 if packed else dtype, device="npu") * 0.1
    query_rope = torch.randn(rows, heads, 64, dtype=query.dtype, device="npu") * 0.1
    hot_k = torch.empty((2, stride, width), dtype=dtype, device="npu")
    hot_v = torch.empty((2, stride, rope_width), dtype=dtype, device="npu")
    topk = torch.full((rows, 2048), -1, dtype=torch.int32, device="npu")
    topk[:, :3] = torch.tensor([7, 9, 100], dtype=torch.int32, device="npu")
    member = torch.zeros((rows, 1, control + 16), dtype=torch.int16, device="npu")
    member[:, 0, control - 2048 : control - 2048 + 3] = torch.tensor([-1, -3, 5], device="npu")
    pools = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device="npu")
    member[:, 0, control] = 0x5A4D
    member[:, 0, control + 1] = 0x5A45
    member[:, 0, control + 2] = 2048
    member[:, 0, control + 3] = 32
    member[:, 0, control + 4] = pools.to(torch.int16)
    member[:, 0, control + 5] = 0x5A44
    member[:, 0, control + 6] = stride
    leader_membership = member.clone()
    pool_table = torch.zeros((rows, stride // page), dtype=torch.int32, device="npu")
    pool_table[:2] = torch.arange(2 * stride // page, dtype=torch.int32, device="npu").view(2, -1)
    host_table = pools.view(rows, 1)
    prefix = torch.full((rows,), 100, dtype=torch.int32, device="npu")
    lengths = torch.full((rows,), stride, dtype=torch.int32, device="npu")
    cumulative = torch.arange(1, rows + 1, dtype=torch.int32, device="npu")
    impl = SimpleNamespace(scale=576**-0.5, sfa_qsfa_tile_size=128, qk_rope_head_dim=64)

    plan = SimpleNamespace(
        group=("leader",),
        topk=topk,
        membership=member,
        control_offset=control,
        common_inputs=SimpleNamespace(stable_prefix_lens=prefix, full_kv_block_table=host_table),
    )
    manager = SimpleNamespace(
        lookup_backend="turbo_lookup",
        sparse_kv_offload_config=SimpleNamespace(use_gather_sfa=True),
        plan_backend=SimpleNamespace(npu_layer_groups={"leader": plan.group}),
        max_num_topk_rows=rows,
        topk_buffers_k=[hot_k],
        topk_buffers_v=[hot_v],
        block_size=page,
        _get_offload_layer_id=lambda _: 0,
        get_fused_overlap_cpu_kv_inputs=lambda _: (host_k, host_v),
    )
    prefetch = DsaIndexSharePrefetch(manager)

    def fill(seed):
        torch.manual_seed(seed)
        if packed:
            host_k[..., :512].copy_(torch.randint(-30, 30, (2, page, 512), dtype=torch.int8))
            host_k[..., 512:640].copy_((torch.randn(2, page, 64).bfloat16() * 0.1).view(torch.int8))
            host_k[..., 640:].copy_(torch.full((2, page, 4), 0.01).view(torch.int8))
        else:
            host_k.copy_(torch.randn(2, page, 512).to(dtype) * 0.1)
            host_v.copy_(torch.randn(2, page, 64).to(dtype) * 0.1)
        leader_membership.copy_(member)
        hot_k.fill_(0)
        hot_v.fill_(0)
        # Current KV is written by Prolog, never by historical Gather.
        hot_k[:, 4].copy_(host_k[:, 100].npu())
        if rope_width:
            hot_v[:, 4].copy_(host_v[:, 100].npu())

        if seed == 3:
            # Simulate a prediction hit: only the private leader plan is ready;
            # the shared owner plan must still ask each follower to load it.
            leader_membership[:, 0, control - 2048] = 1
            hot_k[:, 0].copy_(host_k[:, 7].npu())
            if rope_width:
                hot_v[:, 0].copy_(host_v[:, 7].npu())

    status = torch.zeros((rows, 1, 2064), dtype=torch.int32, device="npu")
    visible = prefix + 1
    legacy_workspace = torch.empty((rows, 1, 16400), dtype=torch.int16, device="npu")

    def run():
        if consumer == "legacy":
            private = legacy_overlap_membership(leader_membership, 2048, control, out=legacy_workspace)
            return (
                torch.ops._C_ascend.npu_fused_sparse_attention_overlap(
                    query=torch.cat((query, query_rope), dim=-1),
                    selection_k_rope=hot_v.view(-1, page, rope_width),
                    selection_kv_cache=hot_k.view(-1, page, width),
                    selection_kv_block_table=pool_table,
                    selection_kv_block_status=status,
                    selection_membership_map=private,
                    selection_topk_indices=topk.unsqueeze(1),
                    full_k_rope=host_v,
                    full_kv_cache=host_k,
                    full_kv_block_table=host_table,
                    full_kv_actual_seq=visible,
                    full_q_actual_seq=cumulative,
                    scale_value=impl.scale,
                    sparse_block_size=1,
                    selection_topk_block_size=1,
                    layout_query="TND",
                    layout_kv="PA_BSND",
                    sparse_mode=3,
                ),
                None,
                None,
            )
        ready = prefetch.gather_leader("leader", plan, leader_membership)
        indices, table = resident_plan_inputs(topk, ready, pool_table, control)
        output = DeviceOperator.execute_sparse_flash_attention_process(
            impl,
            query,
            query_rope,
            (hot_k.view(-1, page, 1, width), hot_v.view(2 * stride // page, page, 1, rope_width)),
            indices,
            None,
            cumulative,
            lengths,
            block_table=table,
        )
        return output, indices, table

    def check(result):
        output, indices, table = result
        if consumer == "independent":
            assert indices.cpu()[:, 0, :3].tolist() == [[0, 2, 4]] * rows
            assert (indices.cpu()[:, 0, 3:] == -1).all()
            torch.testing.assert_close(
                table.cpu(), pool_table.cpu().index_select(0, pools.cpu().long()), rtol=0, atol=0
            )
        torch.testing.assert_close(hot_k.cpu()[:, [0, 2, 4]], host_k[:, [7, 9, 100]], rtol=0, atol=0)
        if rope_width:
            torch.testing.assert_close(hot_v.cpu()[:, [0, 2, 4]], host_v[:, [7, 9, 100]], rtol=0, atol=0)
        selected_k = host_k[:, [7, 9, 100]].contiguous()
        if packed:
            scale = selected_k[..., 640:].contiguous().view(torch.float32)
            latent = (selected_k[..., :512].float().view(2, 3, 4, 128) * scale.unsqueeze(-1)).reshape(2, 3, 512)
            rope = selected_k[..., 512:640].contiguous().view(torch.bfloat16).float()
        else:
            latent, rope = selected_k.float(), host_v[:, [7, 9, 100]].float()
        keys = torch.cat((latent, rope), -1)[pools.cpu().long()]
        q = torch.cat((query, query_rope), -1).cpu().float()
        scores = torch.einsum("rhd,rkd->rhk", q, keys) * impl.scale
        expected = torch.einsum("rhk,rkd->rhd", scores.softmax(-1), latent[pools.cpu().long()])
        torch.testing.assert_close(output.cpu().float(), expected, rtol=0.03, atol=0.003)
        # Gather must leave the owner miss plan intact for other layers.
        assert member.cpu()[:, 0, control - 2048 : control - 2048 + 3].tolist() == [[-1, -3, 5]] * rows

    fill(1)
    check(run())
    if graph_mode:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            result = run()
        for seed in (2, 3):
            fill(seed)
            graph.replay()
            torch.npu.synchronize()
            check(result)
        graph.reset()


@pytest.mark.parametrize("dummy_pool", [-1, 0])
@pytest.mark.parametrize("graph_mode", [False, True])
def test_resident_plan_inactive_capture_rows_then_real_requests(graph_mode, dummy_pool):
    """Native empty rows may use pool zero; graph replay must activate real routes."""
    rows, topk_width, control, pages = 4, 2048, 2080, 131
    topk = torch.zeros((rows, topk_width), dtype=torch.int32, device="npu")
    membership = torch.zeros((rows, 1, control + 16), dtype=torch.int16, device="npu")
    membership[:, 0, control + 4] = dummy_pool
    membership[:, 0, control + 6] = 16768
    pool_table = torch.arange(rows * pages, dtype=torch.int32, device="npu").view(rows, pages)

    def run():
        return resident_plan_inputs(topk, membership, pool_table, control)

    indices, table = run()
    assert (indices.cpu() == -1).all()
    graph = None
    if graph_mode:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            indices, table = run()
    try:
        for active in (True, False, True):
            if active:
                topk.fill_(-1)
                topk[:, :2] = torch.tensor([7, 9], device="npu")
                membership[:, 0, control + 4] = torch.tensor([1, 0, 1, 0], device="npu")
                membership[:, 0, control + 6] = 16768
                membership[:, 0, 32:34] = torch.tensor([2, 3], device="npu")
            else:
                topk.zero_()  # Stale but legal dummy scratch, not an active request.
                membership.zero_()
                membership[:, 0, control + 4] = dummy_pool
                membership[:, 0, control + 6] = 16768
            if graph_mode:
                graph.replay()
            else:
                indices, table = run()
            torch.npu.synchronize()
            if active:
                assert indices.cpu()[:, 0, :2].tolist() == [[1, 2]] * rows
                assert (indices.cpu()[:, 0, 2:] == -1).all()
                torch.testing.assert_close(table.cpu(), pool_table.cpu()[[1, 0, 1, 0]], rtol=0, atol=0)
            else:
                assert (indices.cpu() == -1).all()
    finally:
        if graph is not None:
            graph.reset()
