# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Small A5 SFA checks with an independent CPU oracle and changing TopK."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

import vllm_ascend.ops  # noqa: F401 - initialize operators before device adaptor imports
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.utils import AscendDeviceType, enable_custom_op, get_ascend_device_type


@pytest.mark.parametrize("graph_mode", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("heads", [16, 128])
@pytest.mark.parametrize("rows", [1, 4])
def test_a5_sfa_padded_topk_matches_cpu_after_count_changes(graph_mode, heads, rows):
    if get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("A5 kernel regression")
    torch.npu.set_device(0)
    assert enable_custom_op()
    page, tokens, width, rope_width, topk = 128, 4096, 512, 64, 2048
    cpu_key = ((torch.arange(tokens * width).reshape(tokens, width) % 37) + 1).float() / 128
    cpu_rope = ((torch.arange(tokens) % 23) + 1).float()[:, None].expand(-1, rope_width) / 128
    cpu_key, cpu_rope = cpu_key.bfloat16().float(), cpu_rope.bfloat16().float()
    key = cpu_key.bfloat16().npu().reshape(-1, page, 1, width)
    rope = cpu_rope.bfloat16().npu().reshape(-1, page, 1, rope_width)
    query = torch.full((rows, heads, width), 1 / 32, dtype=torch.bfloat16, device="npu")
    query_rope = torch.full((rows, heads, rope_width), 1 / 64, dtype=torch.bfloat16, device="npu")
    indices = torch.full((rows, 1, topk), -1, dtype=torch.int32, device="npu")
    table = torch.arange(tokens // page, dtype=torch.int32, device="npu")[None]
    query_lengths = torch.tensor([rows], dtype=torch.int32, device="npu")
    key_lengths = torch.tensor([tokens], dtype=torch.int32, device="npu")
    scale = (width + rope_width) ** -0.5

    def run():
        return torch.ops._C_ascend.npu_sparse_flash_attention(
            query=query,
            key=key,
            value=key,
            sparse_indices=indices,
            scale_value=scale,
            sparse_block_size=1,
            block_table=table,
            actual_seq_lengths_query=query_lengths,
            actual_seq_lengths_kv=key_lengths,
            query_rope=query_rope,
            key_rope=rope,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=3,
            attention_mode=2,
        )[0]

    indices.copy_(torch.arange(topk, dtype=torch.int32, device="npu")[None, None].expand(rows, 1, -1))
    run()
    torch.npu.synchronize()
    graph = None
    if graph_mode:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = run()
    try:
        for count in (2048, 5, 3, 1, 129, 128, 0, 5):
            indices.fill_(-1)
            row_counts = [max(count - row, 0) for row in range(rows)]
            for row, row_count in enumerate(row_counts):
                if row_count:
                    indices[row, :, :row_count].copy_(torch.arange(row_count, dtype=torch.int32, device="npu"))
            if graph is None:
                output = run()
            else:
                graph.replay()
            observed = output.cpu().float()
            for row, row_count in enumerate(row_counts):
                if row_count:
                    logits = (
                        query.cpu().float()[row] @ cpu_key[:row_count].T
                        + query_rope.cpu().float()[row] @ cpu_rope[:row_count].T
                    ) * scale
                    reference = logits.softmax(-1) @ cpu_key[:row_count]
                    torch.testing.assert_close(
                        observed[row],
                        reference,
                        atol=0.002,
                        rtol=0.008,
                        msg=lambda message: f"row={row}, valid_topk={row_count}: {message}",
                    )
                else:
                    torch.testing.assert_close(observed[row], torch.zeros_like(observed[row]), atol=0, rtol=0)
    finally:
        if graph is not None:
            graph.reset()


@pytest.mark.parametrize("graph_mode", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize("heads", [16, 128])
@pytest.mark.parametrize("rows", [1, 4])
def test_a5_fp8_sfa_padded_topk_matches_cpu_after_count_changes(graph_mode, heads, rows):
    if get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("A5 kernel regression")
    torch.npu.set_device(0)
    assert enable_custom_op()
    page, tokens, width, rope_width, topk = 128, 4096, 512, 64, 2048
    cpu_nope = (((torch.arange(tokens * width).reshape(tokens, width) % 9) - 4).float() / 8)
    cpu_rope = torch.full((tokens, rope_width), 0.125, dtype=torch.bfloat16)
    cpu_scales = torch.full((tokens, width // page), 0.5, dtype=torch.float32)
    cache = torch.empty((tokens // page, page, 1, 656), dtype=torch.float8_e4m3fn, device="npu")
    indices = torch.full((rows, 1, topk), -1, dtype=torch.int32, device="npu")
    table = torch.arange(tokens // page, dtype=torch.int32, device="npu")[None]
    query = torch.full((rows, heads, width + rope_width), 1 / 32, dtype=torch.bfloat16, device="npu")
    lengths = torch.tensor([tokens], dtype=torch.int32, device="npu")
    query_lengths = torch.tensor([rows], dtype=torch.int32, device="npu")
    scale = (width + rope_width) ** -0.5

    def payload(seed):
        nope = (cpu_nope + seed / 8).to(torch.float8_e4m3fn)
        packed = torch.cat(
            (nope.view(torch.uint8), cpu_rope.view(torch.uint8), cpu_scales.view(torch.uint8)), dim=-1
        )
        cache.view(torch.uint8).reshape(tokens, -1).copy_(packed)
        return nope.float() * 0.5

    def run():
        return DeviceOperator.execute_sparse_flash_attention_process(
            SimpleNamespace(scale=scale, sfa_qsfa_tile_size=page, qk_rope_head_dim=rope_width),
            query[..., :width],
            query[..., width:],
            (cache,),
            indices,
            None,
            query_lengths,
            lengths,
            block_table=table,
        )

    payload(0)
    indices.copy_(torch.arange(topk, dtype=torch.int32, device="npu")[None, None])
    run()
    torch.npu.synchronize()
    graph = None
    if graph_mode:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = run()
    try:
        for seed, count in enumerate((2048, 129, 128, 5, 3, 1, 0, 5)):
            cpu_key = payload(seed)
            indices.fill_(-1)
            row_counts = [max(count - row, 0) for row in range(rows)]
            for row, row_count in enumerate(row_counts):
                if row_count:
                    indices[row, :, :row_count].copy_(torch.arange(row_count, dtype=torch.int32, device="npu"))
            if graph is None:
                output = run()
            else:
                graph.replay()
            observed = output.cpu().float()
            for row, row_count in enumerate(row_counts):
                if row_count:
                    logits = (
                        query.cpu().float()[row, :, :width] @ cpu_key[:row_count].T
                        + query.cpu().float()[row, :, width:] @ cpu_rope[:row_count].float().T
                    ) * scale
                    reference = logits.softmax(-1) @ cpu_key[:row_count]
                    torch.testing.assert_close(
                        observed[row],
                        reference,
                        atol=0.003,
                        rtol=0.008,
                        msg=lambda message: f"row={row}, valid_topk={row_count}: {message}",
                    )
                else:
                    torch.testing.assert_close(observed[row], torch.zeros_like(observed[row]), atol=0, rtol=0)
    finally:
        if graph is not None:
            graph.reset()
