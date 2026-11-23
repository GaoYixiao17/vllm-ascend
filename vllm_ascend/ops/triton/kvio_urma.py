# SPDX-License-Identifier: Apache-2.0
"""Device-only ingress descriptor planning for persistent URMA PUT."""

from vllm.triton_utils import tl, triton


# N (the request's token count) and TOKENS (its block bound) change on every
# request. Specializing them - N was the constexpr that mattered, because it
# drives `for i in range(N)` - recompiles this kernel for every unseen prompt
# length, and that costs ~38 s per new length on the prefill path even though the
# chip sits idle. Keep both as runtime arguments so one kernel serves all
# lengths. drive_host_blocks does the same for its request count.
@triton.jit(do_not_specialize=["N", "TOKENS"])
def _tokens(
    slots,
    count,
    mr_ids,
    blocks,
    offsets,
    lengths,
    hash_table,
    error,
    remote_offsets,
    DIRECT: tl.constexpr,
    N,
    WIDTH: tl.constexpr,
    MR: tl.constexpr,
    REMOTE: tl.constexpr,
    TOKENS,
    CAPACITY: tl.constexpr,
    PAGED: tl.constexpr,
):
    total = tl.full((), 0, tl.int64)
    invalid = tl.full((), False, tl.int1)
    for i in range(N):
        slot = tl.load(slots + i).to(tl.int64)
        if slot >= 0:
            if slot < TOKENS:
                block = 2 * (total + 1)
                hashed = 2 * (block & (4 * CAPACITY - 2))
                tl.store(mr_ids + total, MR)
                if not DIRECT:
                    tl.store(blocks + total, block)
                tl.store(offsets + total, (slot if PAGED else i) * WIDTH)
                tl.store(lengths + total, WIDTH)
                if DIRECT:
                    tl.store(remote_offsets + total, REMOTE + slot * WIDTH)
                else:
                    tl.store(hash_table + hashed, block)
                    tl.store(hash_table + hashed + 1, REMOTE + slot * WIDTH)
                total += 1
            else:
                invalid = True
    tl.store(count, total)
    tl.store(count + 1, 0)
    tl.store(error, tl.where(invalid, -53, 0))


def plan_tokens(ws, slots, width, mr, remote, tokens, *, paged=False):
    if slots.numel() > ws.mr_ids.numel():
        raise ValueError("Native token PUT exceeds descriptor capacity")
    _tokens[(1,)](
        slots,
        ws.io_nums,
        ws.mr_ids,
        ws.block_ids if ws.remote_offsets is None else ws.mr_ids,
        ws.mr_offsets,
        ws.block_lengths,
        ws.hash_table.view(-1) if ws.remote_offsets is None else ws.mr_ids,
        ws.error_code,
        ws.remote_offsets if ws.remote_offsets is not None else ws.mr_ids,
        ws.remote_offsets is not None,
        slots.numel(),
        width,
        mr,
        remote,
        tokens,
        ws.mr_ids.numel(),
        paged,
        debug=False,
        sanitize_overflow=False,
    )
