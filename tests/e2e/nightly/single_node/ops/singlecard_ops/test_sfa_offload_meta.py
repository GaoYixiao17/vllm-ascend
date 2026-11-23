# SPDX-License-Identifier: Apache-2.0
"""Exercise the native Meta entry used by packed-C8 Decode graph capture."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.utils import enable_sparse_kv_offload_custom_op


@pytest.mark.parametrize("cache_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("output_tokens", [0, 4])
def test_packed_c8_meta(cache_dtype, compact, output_tokens):
    assert enable_sparse_kv_offload_custom_op(), "Build the sparse KV Torch extension first"
    control = 2080 if compact else 16384

    def tensor(*shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device="meta")

    query = tensor(1, 16, 576, dtype=torch.bfloat16)
    cache = tensor(132, 128, 656, dtype=cache_dtype)
    result = torch.ops._C_ascend.sfa_offload(
        query,
        cache,
        tensor(40, 128, 656, dtype=cache_dtype),
        tensor(1, 2048),
        tensor(1, control + 16),
        tensor(1, 132),
        tensor(1, 132),
        tensor(1, 40),
        tensor(1),
        tensor(1),
        tensor(1),
        0.125,
        resident_indices=None if compact else tensor(1, 1, 2048),
        resident_seq_lengths=tensor(1),
        membership_control_offset=control,
        output_tokens=output_tokens,
    )
    assert result.shape == (output_tokens or 1, 16, 512)
    assert result.dtype == query.dtype
    assert result.device.type == "meta"
