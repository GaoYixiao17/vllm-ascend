# SPDX-License-Identifier: Apache-2.0
"""Transport-independent MTP acceptance and complete-block writeback rules."""

from vllm.triton_utils import tl, triton


@triton.jit
def accepted_prefix(confirmed, samples):
    return confirmed + tl.sum((samples >= 0).to(tl.int32), 0)


@triton.jit
def completed_block(logical, dirty, prefix, present, PAGE: tl.constexpr):
    return (
        (logical >= 0)
        & (dirty != 0)
        & ((logical + 1) * PAGE <= prefix)
        & (tl.sum((present != 0).to(tl.int32), 0) == PAGE)
    )
