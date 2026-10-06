/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */
#ifndef DSA_LOOKUP_UPDATE_A3_TURBO_H
#define DSA_LOOKUP_UPDATE_A3_TURBO_H

#include "dsa_lookup_update_a3_reference.h"
#include "dsa_sparse_turbo_lookup_update_batch_sim_common.h"

namespace DsaLookupUpdateA3 {

// A3 implementation of the A5 Turbo transaction, not the legacy per-query
// RunBatch (also used by the separate fused operator). Keep its scratch and
// semantics isolated so single/fused lookup operators are not changed.
constexpr uint32_t kTurboWidth = DSA_SPARSE_TURBO_SIM_QUERY_WIDTH;
constexpr uint32_t kTurboSlots = DSA_SPARSE_TURBO_SIM_SLOT_COUNT;
constexpr uint32_t kTurboFree = DSA_SPARSE_TURBO_SIM_FREE_SLOT_COUNT;
constexpr uint32_t kTurboScratchWords = kProtectedWords + kCoreCountWords +
    kDCacheLineWords + kTurboWidth + 2U * kTurboFree;
static_assert((kSyncWords + kTurboScratchWords) * sizeof(int32_t) <=
    DSA_SPARSE_TURBO_SIM_A3_WORKSPACE_BYTES, "Turbo workspace is too small");

class TurboBatch {
public:
    __aicore__ inline TurboBatch(__gm__ int32_t *scratch, GridBarrier &barrier)
        : bits_(reinterpret_cast<__gm__ uint32_t *>(scratch)),
          counts_(scratch + kProtectedWords),
          state_(counts_ + kCoreCountWords),
          candidates_(state_ + kDCacheLineWords),
          records_(candidates_ + kTurboWidth), barrier_(barrier),
          core_(AscendC::GetBlockIdx()), cores_(AscendC::GetBlockNum()) {}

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
            // Core 0 also owns subsequent allocation and overflow writes to
            // these outputs. Keep initialization on that core so no AIV
            // retains a stale D-cache line while core 0 updates a neighbour.
            if (core_ == 0U) {
                for (uint64_t linear = 0; linear < total; ++linear) {
                    const uint64_t offset = static_cast<uint64_t>(begin) * kTurboWidth + linear;
                    out[offset] = kNotFound;
                    miss[offset] = 0;
                }
            }
            barrier_.Wait(cores_);
            const int32_t row = rows[req];
            if (row < 0 || row >= static_cast<int32_t>(t.poolCapacity)) continue;
            __gm__ int32_t *request_head = head + static_cast<uint64_t>(row) * 16U;
            // All AIVs must take the same branch around the grid barriers.
            // Read the fail-closed marker once, then broadcast it through the
            // shared scratch after synchronization.
            if (core_ == 0U) state_[4] = request_head[0];
            barrier_.Wait(cores_);
            if (state_[4] != 0) continue;
            __gm__ int32_t *request_index = index + static_cast<uint64_t>(row) * t.indexCapacity;
            __gm__ int32_t *request_slots = slots + static_cast<uint64_t>(row) * kTurboSlots;
            __gm__ int32_t *request_free = free + static_cast<uint64_t>(row) * kTurboFree;
            if (core_ == 0U) {
                for (uint32_t word = 0; word < kProtectedWords; ++word) bits_[word] = 0U;
                state_[0] = 0;  // cumulative allocation count
                const int32_t cursor = request_head[1];
                state_[1] = cursor >= 0 && cursor < static_cast<int32_t>(kTurboSlots) ? cursor : 0;
            }
            barrier_.Wait(cores_);
            for (int32_t query = begin; query < end; ++query) {
                const uint64_t base = static_cast<uint64_t>(query) * kTurboWidth;
                if (core_ == 0U) {
                    int32_t count = 0;
                    // Snapshot ALL hits/misses before allocating, as in the
                    // SIMT kernel. Current-query hits protect victims even if
                    // this query triggers a mid-request flush.
                    for (uint32_t item = 0; item < kTurboWidth; ++item) {
                        const uint64_t offset = base + item;
                        const int32_t token = queries[offset];
                        if (token < 0 || token >= static_cast<int32_t>(t.indexCapacity) ||
                            token >= tail_starts[req]) continue;
                        const int32_t slot = request_index[queries[offset]];
                        if (slot >= 0 && slot < static_cast<int32_t>(kTurboSlots)) {
                            out[offset] = slot;
                            Protect(slot);
                        } else {
                            candidates_[count++] = static_cast<int32_t>(item);
                        }
                    }
                    state_[2] = count;
                    // Publish an immutable branch decision. Reading the live
                    // allocation count here races with AIV0's later commit:
                    // slower AIVs could enter a different set of grid barriers.
                    state_[3] = state_[0] > 0 &&
                        state_[0] + count > static_cast<int32_t>(kTurboFree);
                }
                barrier_.Wait(cores_);
                if (state_[3] != 0) {
                    Maintain(request_index, request_slots, request_free, request_head,
                             queries, out, miss, t.indexCapacity);
                    if (core_ == 0U) state_[0] = 0;
                    barrier_.Wait(cores_);
                }
                if (core_ == 0U) {
                    const int32_t alloc_base = state_[0], count = state_[2];
                    for (int32_t rank = 0; rank < count; ++rank) {
                        const uint64_t offset = base + candidates_[rank];
                        const int32_t token = queries[offset];
                        const int32_t slot = request_free[alloc_base + rank];
                        // Free-list validity is the same precondition as A5.
                        request_index[token] = slot;
                        request_slots[slot] = token;
                        out[offset] = slot;
                        miss[offset] = 1;
                        Protect(slot);
                        records_[2U * (alloc_base + rank)] = static_cast<int32_t>(offset);
                        records_[2U * (alloc_base + rank) + 1U] = slot;
                    }
                    state_[0] = alloc_base + count;
                    request_head[0] = state_[0];
                }
                barrier_.Wait(cores_);
            }
            Maintain(request_index, request_slots, request_free, request_head,
                     queries, out, miss, t.indexCapacity);
            // Convert internal 10K slots to the physical hot-cache layout and
            // fill tail/fallback entries in the same launch as the state update.
            if (core_ == 0U) {
                for (uint64_t linear = 0; linear < total; ++linear) {
                    const uint64_t offset = static_cast<uint64_t>(begin) * kTurboWidth + linear;
                    const int32_t token = queries[offset];
                    if (token < 0 || token >= static_cast<int32_t>(t.indexCapacity)) continue;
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
    __aicore__ inline void Protect(uint32_t slot) {
        bits_[slot >> 5U] |= 1U << (slot & 31U);
    }

    __aicore__ inline void Maintain(
        __gm__ int32_t *index, __gm__ int32_t *slots,
        __gm__ int32_t *free, __gm__ int32_t *head,
        __gm__ int32_t *queries, __gm__ int32_t *out,
        __gm__ int32_t *miss, uint32_t capacity) {
        const int32_t allocated = state_[0];
        if (allocated == 0) return;
        // Keep the request-wide bitmap, including rolled-back allocations,
        // exactly as Turbo does. Reconstructing it from outputs is different.
        auto local_bits = barrier_.ProtectedBits();
        for (uint32_t word = 0; word < kProtectedWords; ++word) {
            local_bits.SetValue(word, bits_[word]);
        }
        const uint32_t cursor = static_cast<uint32_t>(state_[1]);
        const uint32_t chunk = (kTurboSlots + cores_ - 1U) / cores_;
        int32_t count = 0;
        for (uint32_t pos = core_ * chunk; pos < (core_ + 1U) * chunk && pos < kTurboSlots; ++pos) {
            const uint32_t slot = (cursor + pos) % kTurboSlots;
            if (!IsProtected(local_bits, slot) && slots[slot] != kNotFound) ++count;
        }
        counts_[core_ * kDCacheLineWords] = count;
        barrier_.Wait(cores_);
        if (core_ == 0U) {
            int32_t victims = 0;
            for (uint32_t core = 0; core < cores_; ++core) victims += counts_[core * kDCacheLineWords];
            const int32_t effective = allocated < victims ? allocated : victims;
            int32_t rank = 0, last = kNotFound;
            for (uint32_t pos = 0; pos < kTurboSlots && rank < effective; ++pos) {
                const uint32_t slot = (cursor + pos) % kTurboSlots;
                if (IsProtected(local_bits, slot) || slots[slot] == kNotFound) continue;
                const int32_t token = slots[slot];
                slots[slot] = kNotFound;
                if (token >= 0 && token < static_cast<int32_t>(capacity) && index[token] == static_cast<int32_t>(slot)) {
                    index[token] = kNotFound;
                }
                free[effective - 1 - rank++] = static_cast<int32_t>(slot);
                last = static_cast<int32_t>(slot);
            }
            for (int32_t record = effective; record < allocated; ++record) {
                const int32_t offset = records_[2U * record], slot = records_[2U * record + 1U];
                const int32_t token = queries[offset];
                if (index[token] == slot) index[token] = kNotFound;
                slots[slot] = kNotFound;
                out[offset] = kTurboSlots;
                miss[offset] = 0;
            }
            if (effective > 0) {
                head[1] = (last + 1) % kTurboSlots;
                state_[1] = head[1];
            }
            head[0] = 0;
        }
        barrier_.Wait(cores_);
    }

    __gm__ uint32_t *bits_;
    __gm__ int32_t *counts_, *state_, *candidates_, *records_;
    GridBarrier &barrier_;
    uint32_t core_, cores_;
};
}  // namespace DsaLookupUpdateA3
#endif
