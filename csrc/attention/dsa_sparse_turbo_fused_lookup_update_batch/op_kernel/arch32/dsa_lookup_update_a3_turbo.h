/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */
#ifndef DSA_LOOKUP_UPDATE_A3_TURBO_H
#define DSA_LOOKUP_UPDATE_A3_TURBO_H

#include "dsa_lookup_update_a3_reference.h"
#include "dsa_sparse_turbo_lookup_update_batch_sim_common.h"
#include "../dsa_sparse_turbo_fused_lookup_update_batch_common.h"

namespace DsaLookupUpdateA3 {

// A3 fused transaction with a three-state reverse table. Keep its scratch
// isolated from the legacy per-query lookup/update operator.
constexpr uint32_t kTurboWidth = DSA_SPARSE_TURBO_SIM_QUERY_WIDTH;
constexpr uint32_t kTurboSlots = DSA_SPARSE_TURBO_SIM_SLOT_COUNT;
constexpr uint32_t kTurboFree = DSA_SPARSE_TURBO_SIM_FREE_SLOT_COUNT;
constexpr int32_t kFreeListed = DSA_SPARSE_TURBO_FUSED_FREE_LISTED;
constexpr uint32_t kTurboScratchWords = kProtectedWords + kCoreCountWords +
    kDCacheLineWords + kTurboWidth + 2U * kTurboFree;
static_assert((kSyncWords + kTurboScratchWords) * sizeof(int32_t) <=
    DSA_SPARSE_TURBO_SIM_A3_WORKSPACE_BYTES, "Turbo workspace is too small");

class TurboBatch {
public:
    __aicore__ inline TurboBatch(__gm__ int32_t *scratch, GridBarrier &barrier, bool local_request = false)
        : bits_(reinterpret_cast<__gm__ uint32_t *>(scratch)),
          counts_(scratch + kProtectedWords),
          state_(counts_ + kCoreCountWords),
          candidates_(state_ + kDCacheLineWords),
          newly_allocated_(reinterpret_cast<__gm__ uint32_t *>(
              candidates_ + kTurboWidth)), barrier_(barrier),
          core_(local_request ? 0U : AscendC::GetBlockIdx()),
          cores_(local_request ? 1U : AscendC::GetBlockNum()) {}

    template <typename TilingData>
    __aicore__ inline void Run(
        __gm__ int32_t *index, __gm__ int32_t *slots,
        __gm__ int32_t *free, __gm__ int32_t *head,
        __gm__ int32_t *rows, __gm__ int32_t *starts,
        __gm__ int32_t *queries, __gm__ int32_t *positions,
        __gm__ int32_t *tail_starts,
        __gm__ int32_t *out, __gm__ int32_t *miss,
        const TilingData &t) {
        for (uint32_t req = 0; req < t.reqNum; ++req) {
            const int32_t begin = starts[req], end = starts[req + 1U];
            if (begin < 0 || end <= begin || end > static_cast<int32_t>(t.queryNum)) continue;
            const uint64_t total = static_cast<uint64_t>(end - begin) * kTurboWidth;
            const int32_t row = rows[req];
            if (row < 0 || row >= static_cast<int32_t>(t.poolCapacity)) {
                InitializeInvalid(out, miss, begin, total);
                continue;
            }
            __gm__ int32_t *request_head = head + static_cast<uint64_t>(row) * 16U;
            // All AIVs must take the same branch around the grid barriers.
            // Read the fail-closed marker once, then broadcast it through the
            // shared scratch after synchronization.
            if (core_ == 0U) {
                state_[4] = request_head[0];
                const int32_t available = request_head[3];
                if (available < 0 || available > static_cast<int32_t>(kTurboFree)) {
                    state_[4] = 1;
                    request_head[0] = 1;
                }
            }
            barrier_.Wait(cores_);
            if (state_[4] != 0) {
                InitializeInvalid(out, miss, begin, total);
                continue;
            }
            __gm__ int32_t *request_index = index + static_cast<uint64_t>(row) * t.indexCapacity;
            __gm__ int32_t *request_slots = slots + static_cast<uint64_t>(row) * kTurboSlots;
            __gm__ int32_t *request_free = free + static_cast<uint64_t>(row) * kTurboFree;
            if (core_ == 0U) {
                for (uint32_t word = 0; word < kProtectedWords; ++word) {
                    bits_[word] = 0U;
                    newly_allocated_[word] = 0U;
                }
                state_[0] = request_head[3];  // free-list entries remaining
                state_[5] = 0;
                const int32_t cursor = request_head[1];
                state_[1] = cursor >= 0 && cursor < static_cast<int32_t>(kTurboSlots) ? cursor : 0;
                request_head[0] = 1;  // fail closed if the transaction stops early
            }
            barrier_.Wait(cores_);
            for (int32_t query = begin; query < end; ++query) {
                const uint64_t base = static_cast<uint64_t>(query) * kTurboWidth;
                if (core_ == 0U) {
                    int32_t count = 0;
                    const int32_t position = positions[query];
                    const int32_t tail_start = tail_starts[req];
                    // Snapshot hits before allocating. Current-query hits
                    // remain protected if the free list needs a refill.
                    for (uint32_t item = 0; item < kTurboWidth; ++item) {
                        const uint64_t offset = base + item;
                        out[offset] = kNotFound;
                        miss[offset] = 0;
                        const int32_t token = queries[offset];
                        if (position < 0 || token < 0 || token >= static_cast<int32_t>(t.indexCapacity) ||
                            token >= tail_start) continue;
                        const int32_t slot = request_index[token];
                        if (slot >= 0 && slot < static_cast<int32_t>(kTurboSlots)) {
                            out[offset] = slot;
                            // A previous MTP row may have just allocated this
                            // slot. Mark its Gather need while the slot is hot.
                            if ((newly_allocated_[slot >> 5U] & (1U << (slot & 31U))) != 0U)
                                miss[offset] = 1;
                            Protect(slot);
                        } else {
                            candidates_[count++] = static_cast<int32_t>(item);
                        }
                    }
                    state_[2] = count;
                    // Publish an immutable branch decision. Reading the live
                    // allocation count here races with AIV0's later commit:
                    // slower AIVs could enter a different set of grid barriers.
                    state_[3] = count > state_[0];
                }
                barrier_.Wait(cores_);
                if (state_[3] != 0) {
                    // A refill can evict slots before later MTP rows are
                    // examined. Protect their existing hits on this path.
                    if (core_ == 0U) {
                        for (int32_t future = query + 1; future < end; ++future) {
                            const uint64_t future_base = static_cast<uint64_t>(future) * kTurboWidth;
                            for (uint32_t item = 0; item < kTurboWidth; ++item) {
                                const int32_t token = queries[future_base + item];
                                if (token < 0 || token >= static_cast<int32_t>(t.indexCapacity) ||
                                    token >= tail_starts[req]) continue;
                                const int32_t slot = request_index[token];
                                if (slot >= 0 && slot < static_cast<int32_t>(kTurboSlots)) Protect(slot);
                            }
                        }
                    }
                    barrier_.Wait(cores_);
                    Refill(request_index, request_slots, request_free, request_head,
                           t.indexCapacity);
                    barrier_.Wait(cores_);
                }
                if (core_ == 0U) {
                    int32_t available = state_[0];
                    const int32_t count = state_[2];
                    for (int32_t rank = 0; rank < count; ++rank) {
                        const uint64_t offset = base + candidates_[rank];
                        const int32_t token = queries[offset];
                        // A duplicate within this row uses the first slot.
                        const int32_t existing = request_index[token];
                        if (existing >= 0 && existing < static_cast<int32_t>(kTurboSlots)) {
                            out[offset] = existing;
                            if ((newly_allocated_[existing >> 5U] & (1U << (existing & 31U))) != 0U)
                                miss[offset] = 1;
                            Protect(existing);
                            continue;
                        }
                        if (available == 0) {
                            state_[5] = 1;
                            continue;
                        }
                        const int32_t slot = request_free[--available];
                        if (slot < 0 || slot >= static_cast<int32_t>(kTurboSlots) ||
                            request_slots[slot] != kFreeListed) {
                            state_[5] = 1;  // corrupt list: fail closed on replay
                            continue;
                        }
                        request_index[token] = slot;
                        request_slots[slot] = token;
                        out[offset] = slot;
                        miss[offset] = 1;
                        Protect(slot);
                        newly_allocated_[slot >> 5U] |= 1U << (slot & 31U);
                    }
                    state_[0] = available;
                    request_head[3] = available;
                }
                barrier_.Wait(cores_);
            }
            barrier_.Wait(cores_);
            // Convert internal 10K slots to the physical hot-cache layout and
            // fill tail/fallback entries in the same launch as the state update.
            if (core_ == 0U) {
                request_head[0] = state_[5];
                // A later MTP row can hit a slot allocated by an earlier row.
                // Its SFA reader must still use Host until the payload is filled.
                for (uint64_t linear = 0; linear < total; ++linear) {
                    const uint64_t offset = static_cast<uint64_t>(begin) * kTurboWidth + linear;
                    const int32_t token = queries[offset];
                    if (positions[offset / kTurboWidth] < 0 || token < 0 ||
                        token >= static_cast<int32_t>(t.indexCapacity)) continue;
                    const int32_t slot = out[offset];
                    if (slot >= 0 && slot < static_cast<int32_t>(kTurboSlots)) {
                        out[offset] = slot < 8192 ? slot : slot - 8192 + t.replaceableBase;
                    } else if (token < tail_starts[req]) {
                        out[offset] = t.fallbackSlot;
                    } else if (token <= positions[offset / kTurboWidth]) {
                        out[offset] = t.tailBase + ((token / t.blockSize) % 2) *
                            (2 * t.blockSize) + token % t.blockSize;
                    }
                }
            }
            barrier_.Wait(cores_);
        }
    }

private:
    __aicore__ inline void InitializeInvalid(
        __gm__ int32_t *out, __gm__ int32_t *miss,
        int32_t begin, uint64_t total) {
        if (core_ != 0U) return;
        for (uint64_t linear = 0; linear < total; ++linear) {
            const uint64_t offset = static_cast<uint64_t>(begin) * kTurboWidth + linear;
            out[offset] = kNotFound;
            miss[offset] = 0;
        }
    }

    __aicore__ inline void Protect(uint32_t slot) {
        bits_[slot >> 5U] |= 1U << (slot & 31U);
    }

    __aicore__ inline void Refill(
        __gm__ int32_t *index, __gm__ int32_t *slots,
        __gm__ int32_t *free, __gm__ int32_t *head,
        uint32_t capacity) {
        if (core_ != 0U) return;
        int32_t available = state_[0];
        int32_t last = kNotFound;
        // The reverse table has three states: occupied, empty, and listed.
        // Fill from genuinely empty slots before evicting an old token.
        for (uint32_t pass = 0; pass < 2U && available < static_cast<int32_t>(kTurboFree); ++pass) {
            for (uint32_t pos = 0; pos < kTurboSlots && available < static_cast<int32_t>(kTurboFree); ++pos) {
                const uint32_t slot = (static_cast<uint32_t>(state_[1]) + pos) % kTurboSlots;
                if (IsProtectedSlot(slot)) continue;
                const int32_t token = slots[slot];
                if ((pass == 0U && token != kNotFound) ||
                    (pass == 1U && token < 0)) continue;
                if (token >= 0 && token < static_cast<int32_t>(capacity) &&
                    index[token] == static_cast<int32_t>(slot)) index[token] = kNotFound;
                slots[slot] = kFreeListed;
                free[available++] = static_cast<int32_t>(slot);
                last = static_cast<int32_t>(slot);
            }
        }
        if (last >= 0) {
            state_[1] = (last + 1) % kTurboSlots;
            head[1] = state_[1];
        }
        state_[0] = available;
        head[3] = available;
    }

    __aicore__ inline bool IsProtectedSlot(uint32_t slot) const {
        return (bits_[slot >> 5U] & (1U << (slot & 31U))) != 0U;
    }

    __gm__ uint32_t *bits_;
    __gm__ int32_t *counts_, *state_, *candidates_;
    __gm__ uint32_t *newly_allocated_;
    GridBarrier &barrier_;
    uint32_t core_, cores_;
};
}  // namespace DsaLookupUpdateA3
#endif
