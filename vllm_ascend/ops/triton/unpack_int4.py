# SPDX-License-Identifier: Apache-2.0
"""Exact signed INT4 expansion on NPU for legacy W4A8 checkpoints."""
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _unpack(packed, output, count, BLOCK: tl.constexpr):
    index = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    stride = (tl.num_programs(0) * BLOCK).to(tl.int64)
    for begin in range(0, tl.cdiv(count, stride)):
        position = index + begin * stride
        value = tl.load(packed + position // 2, position < count, other=0).to(tl.uint8)
        nibble = (value.to(tl.int32) >> ((position % 2) * 4)) & 15
        signed = (nibble ^ 8) - 8
        tl.store(output + position, signed.to(tl.int8), position < count)


def unpack_signed_int4(packed):
    if packed.dtype != torch.int8 or not packed.is_contiguous():
        raise ValueError("Signed INT4 expansion requires contiguous packed int8 storage")
    output = torch.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=torch.int8, device=packed.device)
    count = output.numel()
    if count:
        _unpack[(min(triton.cdiv(count, 4096), 64),)](packed, output, count, BLOCK=4096, debug=False)
    return output
