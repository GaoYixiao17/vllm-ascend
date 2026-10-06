/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#ifndef DSA_LOOKUP_UPDATE_A3_REFERENCE_H
#define DSA_LOOKUP_UPDATE_A3_REFERENCE_H

#include <cstdint>

// A3 uses the complete AIV grid cooperatively. Requests are still committed in
// input order, preserving repeated-state-row transaction ordering. Only the
// order-sensitive free-list allocation and final cursor commit run on core0;
// lookup, protected-set construction and victim maintenance are parallel.
namespace DsaLookupUpdateA3 {

constexpr int32_t kNotFound = -1;
constexpr uint32_t kMaxAivCount = 64U;
constexpr uint32_t kProtectedWords = 320U;
constexpr uint32_t kDCacheLineWords = 32U;
constexpr uint32_t kStateWords = 4U;
constexpr uint32_t kCoreCountWords = kMaxAivCount * kDCacheLineWords;
constexpr uint32_t kScratchWords =
    kProtectedWords + kCoreCountWords + kDCacheLineWords;
constexpr uint32_t kScratchBytes = 12U * 1024U;
constexpr uint32_t kSyncWords = 2048U;
constexpr uint32_t kSyncBytes = kSyncWords * sizeof(int32_t);
static_assert(kScratchWords * sizeof(int32_t) <= kScratchBytes,
              "A3 lookup/update scratch exceeds workspace contract");

constexpr uint32_t kAllocatedState = 0U;
constexpr uint32_t kEffectiveState = 1U;
constexpr uint32_t kLastVictimState = 2U;

class GridBarrier {
public:
    __aicore__ inline void Init(__gm__ int32_t *workspace,
                               AscendC::TPipe *pipe) {
        cache_anchor_ = workspace;
        gm_.SetGlobalBuffer(workspace, kSyncWords);
        pipe->InitBuffer(ub_, kSyncBytes);
        local_ = ub_.Get<int32_t>();
        pipe->InitBuffer(protected_ub_, kProtectedWords * sizeof(uint32_t));
        protected_local_ = protected_ub_.Get<uint32_t>();
        AscendC::Duplicate<int32_t>(local_, 0, kSyncWords);
        AscendC::DataCopy(gm_, local_, kSyncWords);
    }

    __aicore__ inline void Wait(uint32_t core_count) {
        dcci(reinterpret_cast<__gm__ uint64_t *>(cache_anchor_),
             cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
        if (core_count == 1U) return;
        AscendC::SyncAll(gm_, local_, static_cast<int32_t>(core_count));
        dcci(reinterpret_cast<__gm__ uint64_t *>(cache_anchor_),
             cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
    }

    __aicore__ inline AscendC::LocalTensor<uint32_t> ProtectedBits() {
        return protected_local_;
    }

private:
    AscendC::GlobalTensor<int32_t> gm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> protected_ub_;
    AscendC::LocalTensor<int32_t> local_;
    AscendC::LocalTensor<uint32_t> protected_local_;
    __gm__ int32_t *cache_anchor_;
};

__aicore__ inline bool IsActive(
    __gm__ int32_t *query_index, __gm__ int32_t *lookup_mask,
    uint64_t offset, uint32_t index_capacity) {
    const int32_t token = query_index[offset];
    return lookup_mask[offset] != 0 && token >= 0 &&
        token < static_cast<int32_t>(index_capacity);
}

__aicore__ inline void InitializeRange(
    __gm__ int32_t *query_index, __gm__ int32_t *lookup_mask,
    __gm__ int32_t *slot_out, __gm__ int32_t *miss_out,
    uint32_t begin, uint32_t end, uint32_t width,
    uint32_t index_capacity, int32_t active_default,
    uint32_t core_id, uint32_t core_count) {
    const uint64_t total = static_cast<uint64_t>(end - begin) * width;
    const uint64_t base = static_cast<uint64_t>(begin) * width;
    const uint64_t unaligned_chunk = (total + core_count - 1U) / core_count;
    const uint64_t chunk = (unaligned_chunk + kDCacheLineWords - 1U) &
        ~(kDCacheLineWords - 1U);
    const uint64_t local_begin = static_cast<uint64_t>(core_id) * chunk;
    uint64_t local_end = local_begin + chunk;
    if (local_end > total) local_end = total;
    for (uint64_t linear = local_begin; linear < local_end; ++linear) {
        const uint64_t offset = base + linear;
        slot_out[offset] = IsActive(query_index, lookup_mask, offset,
                                    index_capacity)
            ? active_default : kNotFound;
        miss_out[offset] = 0;
    }
}

__aicore__ inline void BuildLocalProtectedBitmap(
    AscendC::LocalTensor<uint32_t> protected_bits,
    __gm__ int32_t *slot_out, uint32_t begin, uint32_t end,
    uint32_t width, uint32_t slot_count) {
    AscendC::Duplicate<uint32_t>(protected_bits, 0U, kProtectedWords);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t query = begin; query < end; ++query) {
        const uint64_t base = static_cast<uint64_t>(query) * width;
        for (uint32_t item = 0; item < width; ++item) {
            const int32_t slot = slot_out[base + item];
            if (slot >= 0 && slot < static_cast<int32_t>(slot_count)) {
                const uint32_t word = static_cast<uint32_t>(slot) >> 5U;
                const uint32_t bit = 1U << (static_cast<uint32_t>(slot) & 31U);
                protected_bits.SetValue(
                    word, protected_bits.GetValue(word) | bit);
            }
        }
    }
}

__aicore__ inline bool IsProtected(
    AscendC::LocalTensor<uint32_t> protected_bits, uint32_t slot) {
    return (protected_bits.GetValue(slot >> 5U) &
            (1U << (slot & 31U))) != 0U;
}

__aicore__ inline void ProcessQueryParallel(
    __gm__ int32_t *request_index, __gm__ int32_t *slot_to_index,
    __gm__ int32_t *free_slots, __gm__ int32_t *free_head,
    __gm__ int32_t *query_index, __gm__ int32_t *lookup_mask,
    __gm__ int32_t *slot_out, __gm__ int32_t *miss_out,
    __gm__ int32_t *scratch, GridBarrier &barrier, uint32_t protect_begin,
    uint32_t protect_end, uint32_t query, uint32_t width,
    uint32_t index_capacity, uint32_t slot_count,
    uint32_t free_slot_count, int32_t fallback_slot,
    uint32_t core_id, uint32_t core_count) {
    AscendC::LocalTensor<uint32_t> protected_bits = barrier.ProtectedBits();
    __gm__ int32_t *core_counts = scratch + kProtectedWords;
    __gm__ int32_t *state = core_counts + kCoreCountWords;
    const uint64_t base = static_cast<uint64_t>(query) * width;

    int32_t candidate_count = 0;
    if (core_id == 0U) {
        // Mapping reads and all transaction mutations remain on one AIV. This
        // avoids cross-AIV D-cache aliasing for a state row while the expensive
        // protected-word and victim scans below remain parallel read phases.
        for (uint32_t item = 0; item < width; ++item) {
            const uint64_t offset = base + item;
            const int32_t token = query_index[offset];
            if (lookup_mask[offset] == 0 || token < 0 ||
                token >= static_cast<int32_t>(index_capacity)) {
                slot_out[offset] = kNotFound;
                miss_out[offset] = 0;
                continue;
            }
            const int32_t resident = request_index[token];
            if (resident >= 0 && resident < static_cast<int32_t>(slot_count)) {
                slot_out[offset] = resident;
            } else {
                slot_out[offset] = fallback_slot;
                ++candidate_count;
            }
            miss_out[offset] = 0;
        }
    }
    core_counts[core_id * kDCacheLineWords] = candidate_count;
    barrier.Wait(core_count);

    // Free-list order and duplicate-token behavior are externally visible.
    if (core_id == 0U) {
        uint32_t candidates = 0U;
        for (uint32_t core = 0; core < core_count; ++core) {
            candidates += static_cast<uint32_t>(
                core_counts[core * kDCacheLineWords]);
        }
        const uint32_t allocated = candidates < free_slot_count
            ? candidates : free_slot_count;
        state[kAllocatedState] = static_cast<int32_t>(allocated);
        // Publish a fail-closed in-progress marker before the first mapping
        // mutation. A later invocation will refuse to consume a partial row.
        if (allocated > 0U) free_head[0] = static_cast<int32_t>(allocated);
        uint32_t rank = 0U;
        for (uint32_t item = 0; item < width; ++item) {
            const uint64_t offset = base + item;
            const int32_t token = query_index[offset];
            if (lookup_mask[offset] == 0 || token < 0 ||
                token >= static_cast<int32_t>(index_capacity) ||
                request_index[token] >= 0) {
                continue;
            }
            if (rank < allocated) {
                const int32_t slot = free_slots[rank];
                if (slot >= 0 && slot < static_cast<int32_t>(slot_count)) {
                    request_index[token] = slot;
                    slot_to_index[slot] = token;
                    slot_out[offset] = slot;
                    miss_out[offset] = 1;
                }
            }
            ++rank;
        }
    }
    barrier.Wait(core_count);

    if (state[kAllocatedState] == 0) {
        if (core_id == 0U) free_head[0] = 0;
        barrier.Wait(core_count);
        return;
    }

    // Every AIV builds the same compact bitmap in its private UB. This avoids
    // cross-AIV cache visibility for the protection set while replacing the
    // old O(slot_count * query_width) victim predicate with one linear pass.
    BuildLocalProtectedBitmap(protected_bits, slot_out, protect_begin,
                              protect_end, width, slot_count);

    int32_t cursor_value = free_head[1];
    if (cursor_value < 0 || cursor_value >= static_cast<int32_t>(slot_count)) {
        cursor_value = 0;
    }
    const uint32_t cursor = static_cast<uint32_t>(cursor_value);
    const uint32_t chunk = (slot_count + core_count - 1U) / core_count;
    const uint32_t scan_begin = core_id * chunk;
    uint32_t scan_end = scan_begin + chunk;
    if (scan_end > slot_count) scan_end = slot_count;
    int32_t victim_count = 0;
    for (uint32_t position = scan_begin; position < scan_end; ++position) {
        uint32_t slot = cursor + position;
        if (slot >= slot_count) slot -= slot_count;
        if (!IsProtected(protected_bits, slot) && slot_to_index[slot] != kNotFound) {
            ++victim_count;
        }
    }
    core_counts[core_id * kDCacheLineWords] = victim_count;
    barrier.Wait(core_count);

    if (core_id == 0U) {
        int32_t prefix = 0;
        for (uint32_t core = 0; core < core_count; ++core) {
            const uint32_t count_offset = core * kDCacheLineWords;
            const int32_t count = core_counts[count_offset];
            core_counts[count_offset] = prefix;
            prefix += count;
        }
        uint32_t effective = static_cast<uint32_t>(state[kAllocatedState]);
        if (effective > static_cast<uint32_t>(prefix)) {
            effective = static_cast<uint32_t>(prefix);
        }
        state[kEffectiveState] = static_cast<int32_t>(effective);
        state[kLastVictimState] = kNotFound;
        uint32_t rank = 0U;
        for (uint32_t item = 0; item < width; ++item) {
            const uint64_t offset = base + item;
            if (miss_out[offset] != 1) continue;
            const int32_t token = query_index[offset];
            if (rank >= effective) {
                const int32_t slot = slot_out[offset];
                if (request_index[token] == slot) request_index[token] = kNotFound;
                if (slot >= 0 && slot < static_cast<int32_t>(slot_count)) {
                    slot_to_index[slot] = kNotFound;
                }
                slot_out[offset] = fallback_slot;
                miss_out[offset] = 0;
            }
            ++rank;
        }
    }
    barrier.Wait(core_count);

    if (core_id == 0U) {
        const int32_t effective = state[kEffectiveState];
        int32_t victim_rank = 0;
        for (uint32_t position = 0;
             position < slot_count && victim_rank < effective; ++position) {
            uint32_t slot = cursor + position;
            if (slot >= slot_count) slot -= slot_count;
            if (IsProtected(protected_bits, slot)) continue;
            const int32_t old_token = slot_to_index[slot];
            if (old_token == kNotFound) continue;
            slot_to_index[slot] = kNotFound;
            if (old_token >= 0 &&
                old_token < static_cast<int32_t>(index_capacity) &&
                request_index[old_token] == static_cast<int32_t>(slot)) {
                request_index[old_token] = kNotFound;
            }
            free_slots[static_cast<uint32_t>(
                effective - 1 - victim_rank)] = static_cast<int32_t>(slot);
            state[kLastVictimState] = static_cast<int32_t>(slot);
            ++victim_rank;
        }
        if (effective > 0) {
            const int32_t last = state[kLastVictimState];
            free_head[1] = last + 1 >= static_cast<int32_t>(slot_count)
                ? 0 : last + 1;
        }
        free_head[0] = 0;
    }
    barrier.Wait(core_count);
}

__aicore__ inline void RunSingle(
    __gm__ int32_t *index, __gm__ int32_t *slot_to_index,
    __gm__ int32_t *free_slots, __gm__ int32_t *free_head,
    __gm__ int32_t *req_pool_entries, __gm__ int32_t *query_index,
    __gm__ int32_t *lookup_mask, __gm__ int32_t *slot_out,
    __gm__ int32_t *miss_out, __gm__ int32_t *scratch,
    GridBarrier &barrier,
    uint32_t req_num, uint32_t pool_capacity, uint32_t index_capacity,
    uint32_t slot_count, uint32_t free_slot_count, uint32_t width,
    uint32_t head_stride) {
    const uint32_t core_id = AscendC::GetBlockIdx();
    const uint32_t core_count = AscendC::GetBlockNum();
    for (uint32_t req = 0; req < req_num; ++req) {
        InitializeRange(query_index, lookup_mask, slot_out, miss_out, req,
                        req + 1U, width, index_capacity, kNotFound,
                        core_id, core_count);
        barrier.Wait(core_count);
        const int32_t row = req_pool_entries[req];
        if (row < 0 || row >= static_cast<int32_t>(pool_capacity)) continue;
        __gm__ int32_t *head = free_head + static_cast<uint64_t>(row) * head_stride;
        if (head[0] != 0) continue;
        ProcessQueryParallel(
            index + static_cast<uint64_t>(row) * index_capacity,
            slot_to_index + static_cast<uint64_t>(row) * slot_count,
            free_slots + static_cast<uint64_t>(row) * free_slot_count,
            head, query_index, lookup_mask, slot_out, miss_out, scratch, barrier,
            req, req + 1U, req, width, index_capacity, slot_count,
            free_slot_count, kNotFound, core_id, core_count);
    }
}

__aicore__ inline void RunBatch(
    __gm__ int32_t *index, __gm__ int32_t *slot_to_index,
    __gm__ int32_t *free_slots, __gm__ int32_t *free_head,
    __gm__ int32_t *req_pool_entries, __gm__ int32_t *query_start_loc,
    __gm__ int32_t *query_index, __gm__ int32_t *lookup_mask,
    __gm__ int32_t *slot_out, __gm__ int32_t *miss_out,
    __gm__ int32_t *scratch, GridBarrier &barrier, uint32_t req_num,
    uint32_t pool_capacity,
    uint32_t query_num, uint32_t index_capacity, uint32_t slot_count,
    uint32_t free_slot_count, uint32_t width, uint32_t head_stride,
    int32_t fallback_slot) {
    const uint32_t core_id = AscendC::GetBlockIdx();
    const uint32_t core_count = AscendC::GetBlockNum();
    for (uint32_t req = 0; req < req_num; ++req) {
        const int32_t begin_value = query_start_loc[req];
        const int32_t end_value = query_start_loc[req + 1U];
        if (begin_value < 0 || end_value <= begin_value ||
            end_value > static_cast<int32_t>(query_num)) continue;
        const uint32_t begin = static_cast<uint32_t>(begin_value);
        const uint32_t end = static_cast<uint32_t>(end_value);
        InitializeRange(query_index, lookup_mask, slot_out, miss_out, begin,
                        end, width, index_capacity, fallback_slot,
                        core_id, core_count);
        barrier.Wait(core_count);
        const int32_t row = req_pool_entries[req];
        if (row < 0 || row >= static_cast<int32_t>(pool_capacity)) continue;
        __gm__ int32_t *head = free_head + static_cast<uint64_t>(row) * head_stride;
        if (head[0] != 0) continue;
        __gm__ int32_t *request_index = index + static_cast<uint64_t>(row) * index_capacity;
        __gm__ int32_t *request_slots = slot_to_index + static_cast<uint64_t>(row) * slot_count;
        __gm__ int32_t *request_free = free_slots + static_cast<uint64_t>(row) * free_slot_count;
        for (uint32_t query = begin; query < end; ++query) {
            ProcessQueryParallel(request_index, request_slots, request_free,
                                 head, query_index, lookup_mask, slot_out,
                                 miss_out, scratch, barrier, begin, end, query, width,
                                 index_capacity, slot_count, free_slot_count,
                                 fallback_slot, core_id, core_count);
        }
    }
}

}  // namespace DsaLookupUpdateA3

#endif  // DSA_LOOKUP_UPDATE_A3_REFERENCE_H
