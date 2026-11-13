#pragma once
#include "wire.hpp"
namespace minimal_urma {
struct KernelParams {
    uint64_t sq_slot, cq_slot, sq_doorbell, cq_doorbell;
    Request request;
    uint32_t ci, cq_depth_shift, next_pi, max_polls;
    // Host must validate these are directly accessible device VAs for this
    // context. A physical UB address or token-qualified address is insufficient.
    uint32_t directly_mapped;
    uint32_t count, window, local_stride, remote_stride;
};
struct alignas(64) KernelResult {
    uint32_t stage; // 1 rejected, 2 published, 3 completed, 4 poll budget exhausted
    uint32_t raw_cqe[16];
    uint32_t status, substatus, completed;
    uint64_t ticks;
};
}

static_assert(sizeof(minimal_urma::KernelResult)==128,"per-AIV result must not share cache lines");
