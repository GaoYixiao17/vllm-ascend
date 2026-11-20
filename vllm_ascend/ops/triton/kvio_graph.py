# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Graph-safe error publication and counters for one serial KVIO context."""

import torch
from vllm.triton_utils import tl, triton

_BLOCK_WORDS = 256


# N is only a memory bound; specializing it compiles one copy for each tail size.
@triton.jit(do_not_specialize=["N"])
def _guard_attention_output(source, destination, error, N, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(source + index, index < N, other=0)
    # Select zero, never multiply by zero: failed SFA may contain NaNs/Infs.
    tl.store(destination + index, tl.where(tl.load(error) == 0, value, 0), index < N)


def guard_attention_output(output, error_latch):
    """Preserve the non-aliasing output contract with one copy/mask launch."""
    if not output.is_contiguous() or output.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return torch.where(error_latch.view(()) == 0, output, torch.zeros_like(output))
    guarded = torch.empty_like(output)
    if output.numel():
        _guard_attention_output[(triton.cdiv(output.numel(), _BLOCK_WORDS),)](
            output, guarded, error_latch, output.numel(), _BLOCK_WORDS
        )
    return guarded


@triton.jit
def _latch_submission_error(batch_error, error_latch):
    previous = tl.load(error_latch)
    current = tl.load(batch_error)
    # This kernel has one writer, on the context's serial submission stream.
    # Preserve the first error rather than selecting the smallest later code.
    error = tl.where(previous != 0, previous, current)
    tl.store(error_latch, error)
    # Every later plan clears batch_error. Restore the poisoned context's
    # status before GET so an apparently successful plan cannot resume I/O.
    tl.store(batch_error, error)


@triton.jit
def _finalize_gather(
    batch_error,
    error_latch,
    io_nums,
    counters,
    ready,
    physical_table,
    READY_WORDS: tl.constexpr,
    TABLE_WORDS: tl.constexpr,
    CONTROL: tl.constexpr,
    TOPK: tl.constexpr,
    HEADER_WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    previous = tl.load(error_latch)
    current = tl.load(batch_error)
    error = tl.where(previous != 0, previous, current)
    if tl.program_id(0) == 0:
        tl.store(error_latch, error)
        tl.store(batch_error, error)
        calls = tl.load(counters)
        descriptors = tl.load(counters + 1)
        submitted = tl.load(io_nums)
        tl.store(counters, calls + 1)
        tl.store(counters + 1, descriptors + tl.where(error == 0, submitted, 0))
    if error != 0:
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        column = index % (CONTROL + HEADER_WORDS)
        route = (column >= CONTROL - TOPK) & (column < CONTROL)
        pool = column == CONTROL + 4
        tl.store(ready + index, tl.where(pool, -1, 0), (index < READY_WORDS) & (route | pool))
        # Failure permanently poisons this context; its shared physical table
        # must not expose stale/out-of-range mappings to a downstream kernel.
        tl.store(physical_table + index, 0, index < TABLE_WORDS)


def latch_submission_error(batch_error, error_latch):
    """Merge the persistent first error into this batch before submission."""
    _latch_submission_error[(1,)](batch_error, error_latch)


def finalize_gather(batch_error, error_latch, io_nums, counters, ready, physical_table, control, topk, header_words):
    """Latch transfer errors, count successful I/O and invalidate failed routes."""
    programs = triton.cdiv(max(ready.numel(), physical_table.numel()), _BLOCK_WORDS)
    _finalize_gather[(programs,)](
        batch_error,
        error_latch,
        io_nums,
        counters,
        ready,
        physical_table,
        ready.numel(),
        physical_table.numel(),
        control,
        topk,
        header_words,
        _BLOCK_WORDS,
    )
