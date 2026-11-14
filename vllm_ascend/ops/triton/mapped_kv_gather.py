# SPDX-License-Identifier: Apache-2.0
"""NPU reads from MemFabric-mapped KV. No CPU payload copy or URMA descriptors."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["HOST"])
def _copy(
    slots,
    sources,
    count,
    error,
    latch,
    destination,
    HOST: tl.int64,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0)
    n = tl.load(count)
    if (index < n) & (n <= CAPACITY) & (tl.load(error) == 0) & (tl.load(latch) == 0):
        slot = tl.load(slots + index).to(tl.int64)
        source = tl.load(sources + index).to(tl.int64)
        offset = tl.arange(0, BLOCK)
        address = HOST.to(tl.pointer_type(tl.uint8))
        payload = tl.load(address + source * WIDTH + offset, offset < WIDTH, other=0)
        tl.store(destination + slot * WIDTH + offset, payload, offset < WIDTH)


def gather(logical, host, destination, latch):
    width = destination.shape[-1] * destination.element_size()
    if destination.numel():
        _copy[(logical.slots.numel(),)](
            logical.slots,
            logical.sources,
            logical.io_nums,
            logical.error_code,
            latch,
            destination.view(torch.uint8).reshape(-1),
            host.data_ptr(),
            width,
            logical.slots.numel(),
            triton.next_power_of_2(width),
        )
