/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#ifndef DSA_SPARSE_LOOKUP_UPDATE_TURBO_FUSED_SIMT_H
#define DSA_SPARSE_LOOKUP_UPDATE_TURBO_FUSED_SIMT_H

#include "../dsa_sparse_turbo_fused_lookup_update_batch_common.h"

#include "simt_api/common_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"

namespace DsaSparseTurboFusedLookupUpdateBatch {

constexpr uint32_t kPoolEntryScalar = 0U;
constexpr uint32_t kFreeHeadScalar = 1U;
constexpr uint32_t kCursorScalar = 2U;
constexpr uint32_t kLastVictimScalar = 3U;
constexpr uint32_t kQueryBeginScalar = 5U;
constexpr uint32_t kQueryEndScalar = 6U;
constexpr uint32_t kAvailableScalar = 7U;
constexpr uint32_t kVerifyStartScalar = 8U;
constexpr uint32_t kTailStartScalar = 9U;
constexpr uint32_t kErrorScalar = 10U;
constexpr uint32_t kRefillEmptyScalar = 11U;
constexpr uint32_t kRefillVictimScalar = 12U;
constexpr int32_t kFreeListed = DSA_SPARSE_TURBO_FUSED_FREE_LISTED;

__simt_callee__ inline uint32_t CursorSlot(uint32_t cursor, uint32_t position)
{
    uint32_t slot = cursor + position;
    if (slot >= DSA_SPARSE_TURBO_FUSED_SLOT_COUNT)
        slot -= DSA_SPARSE_TURBO_FUSED_SLOT_COUNT;
    return slot;
}

// Framework-equivalent invalid index sentinel (INVALID_INDEX = -1 in
// vllm_ascend/dsa_offload/lookup.py).
constexpr int32_t kInvalidIndex = -1;

// Framework-equivalent logical slot mapping
// (HotCacheLayout.lookup_offsets): resident slots keep their id, replaceable
// slots are offset by the replaceable base.
__simt_callee__ inline int32_t LookupOffset(
    int32_t slot,
    int32_t replaceable_base)
{
    return slot < static_cast<int32_t>(
                      DSA_SPARSE_TURBO_FUSED_RESIDENT_SLOT_COUNT)
        ? slot
        : slot - static_cast<int32_t>(
                      DSA_SPARSE_TURBO_FUSED_RESIDENT_SLOT_COUNT) +
              replaceable_base;
}

__simt_callee__ inline int32_t InternalSlotFromMapped(
    int32_t mapped,
    int32_t replaceable_base)
{
    if (mapped >= 0 &&
        mapped < static_cast<int32_t>(
                     DSA_SPARSE_TURBO_FUSED_RESIDENT_SLOT_COUNT)) {
        return mapped;
    }
    if (mapped >= replaceable_base &&
        mapped < replaceable_base + static_cast<int32_t>(
                     DSA_SPARSE_TURBO_FUSED_FREE_SLOT_COUNT)) {
        return mapped - replaceable_base + static_cast<int32_t>(
                                            DSA_SPARSE_TURBO_FUSED_RESIDENT_SLOT_COUNT);
    }
    return DSA_SPARSE_TURBO_FUSED_NOT_FOUND;
}

__simt_callee__ inline void ProtectSlot(
    __ubuf__ uint32_t* protected_bits,
    uint32_t slot)
{
    const uint32_t word = slot >> 5U;
    const uint32_t bit = 1U << (slot & 31U);
    asc_atomic_or(protected_bits + word, bit);
}

__simt_callee__ inline bool IsProtectedSlot(
    __ubuf__ const uint32_t* protected_bits,
    uint32_t slot)
{
    const uint32_t word = slot >> 5U;
    const uint32_t bit = 1U << (slot & 31U);
    return (protected_bits[word] & bit) != 0U;
}

__simt_callee__ inline int32_t BlockExclusiveScan(
    int32_t value,
    __ubuf__ int32_t* warp_totals)
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane =
        tid & (DSA_SPARSE_TURBO_FUSED_WARP_SIZE - 1U);
    const uint32_t warp = tid / DSA_SPARSE_TURBO_FUSED_WARP_SIZE;

    int32_t inclusive = value;
    for (uint32_t delta = 1U;
         delta < DSA_SPARSE_TURBO_FUSED_WARP_SIZE;
         delta <<= 1U) {
        const int32_t upstream = asc_shfl_up(inclusive, delta);
        if (lane >= delta) {
            inclusive += upstream;
        }
    }
    if (lane == DSA_SPARSE_TURBO_FUSED_WARP_SIZE - 1U) {
        warp_totals[warp] = inclusive;
    }
    asc_syncthreads();

    if (warp == 0U) {
        int32_t warp_inclusive =
            lane < DSA_SPARSE_TURBO_FUSED_WARP_COUNT
                ? warp_totals[lane]
                : 0;
        for (uint32_t delta = 1U;
             delta < DSA_SPARSE_TURBO_FUSED_WARP_SIZE;
             delta <<= 1U) {
            const int32_t upstream =
                asc_shfl_up(warp_inclusive, delta);
            if (lane >= delta) {
                warp_inclusive += upstream;
            }
        }
        if (lane < DSA_SPARSE_TURBO_FUSED_WARP_COUNT) {
            warp_totals[lane] = warp_inclusive;
        }
    }
    asc_syncthreads();

    const int32_t warp_prefix =
        warp == 0U ? 0 : warp_totals[warp - 1U];
    return warp_prefix + inclusive - value;
}

// Both halves share one block here; pack their counts into one scan.
__simt_callee__ inline void EmitPlanStats(
    __gm__ int16_t* membership, uint32_t flags, uint32_t query, __ubuf__ int32_t* totals)
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    constexpr uint32_t width = DSA_SPARSE_TURBO_FUSED_QUERY_WIDTH;
    constexpr uint32_t threads = DSA_SPARSE_TURBO_FUSED_SIMT_THREADS;
    constexpr uint32_t lanes = width / threads;
    constexpr uint32_t COUNT_BITS = 12U;
    constexpr uint32_t COUNT_MASK = (1U << COUNT_BITS) - 1U;
    const uint64_t base = static_cast<uint64_t>(query) * 16400U;
    int32_t counts = 0, unsafe = 0;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        const uint32_t shift = lane < lanes / 2U ? 0U : COUNT_BITS;
        counts += ((flags >> lane) & 1U) << shift;
        unsafe += ((flags >> (lane + 16U)) & 1U) << shift;
    }
    uint32_t prefix = BlockExclusiveScan(counts, totals);
    const uint32_t total = totals[DSA_SPARSE_TURBO_FUSED_WARP_COUNT - 1U];
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        if (((flags >> lane) & 1U) != 0U) {
            const uint32_t rank = tid + lane * threads;
            const uint32_t half = rank / (width / 2U);
            const uint32_t shift = half * COUNT_BITS;
            const uint32_t position = (prefix >> shift) & COUNT_MASK;
            membership[base + DSA_PLAN_MISS_RANKS + half * (width / 2U) + position] =
                static_cast<int16_t>(rank % (width / 2U));
            prefix += 1U << shift;
        }
    }
    asc_syncthreads();
    BlockExclusiveScan(unsafe, totals);
    if (tid == 0U) {
        const uint32_t invalid = totals[DSA_SPARSE_TURBO_FUSED_WARP_COUNT - 1U];
        membership[base + 16392U] = static_cast<int16_t>((invalid & COUNT_MASK) + (invalid >> COUNT_BITS));
        for (uint32_t half = 0; half < 2U; ++half) {
            const uint64_t descriptor = base + DSA_PLAN_MISS_DESCRIPTOR + half * 16U;
            membership[descriptor] = static_cast<int16_t>((total >> (half * COUNT_BITS)) & COUNT_MASK);
            membership[descriptor + 1U] = ((invalid >> (half * COUNT_BITS)) & COUNT_MASK) == 0 ? DSA_PLAN_MISS_READY : 0;
            membership[descriptor + 2U] = DSA_PLAN_COMPACT_READY;
        }
    }
    asc_syncthreads();
}

// Refill only when a query's misses exceed the current free-list count.
// Parallel ranks preserve A3's cursor order: empty slots first, then victims.
__simt_callee__ inline void RefillRequest(
    __gm__ int32_t* request_index,
    __gm__ int32_t* request_slot_to_index,
    __gm__ int32_t* request_free_slots,
    __gm__ int32_t* request_free_head,
    __ubuf__ uint32_t* protected_bits,
    __ubuf__ int32_t* warp_totals,
    __ubuf__ int32_t* scalars,
    uint32_t index_capacity)
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    constexpr uint32_t slot_chunk =
        DSA_SPARSE_TURBO_FUSED_SLOT_COUNT / DSA_SPARSE_TURBO_FUSED_SIMT_THREADS;
    const uint32_t cursor = static_cast<uint32_t>(scalars[kCursorScalar]);
    const int32_t available = scalars[kAvailableScalar];
    int32_t empty_count = 0;
    for (uint32_t pos = tid * slot_chunk; pos < (tid + 1U) * slot_chunk; ++pos) {
        const uint32_t slot = CursorSlot(cursor, pos);
        if (!IsProtectedSlot(protected_bits, slot) &&
            request_slot_to_index[slot] == DSA_SPARSE_TURBO_FUSED_NOT_FOUND) ++empty_count;
    }
    const int32_t empty_prefix = BlockExclusiveScan(empty_count, warp_totals);
    if (tid == 0U) {
        const int32_t total = warp_totals[DSA_SPARSE_TURBO_FUSED_WARP_COUNT - 1U];
        const int32_t needed = static_cast<int32_t>(DSA_SPARSE_TURBO_FUSED_FREE_SLOT_COUNT) - available;
        scalars[kRefillEmptyScalar] = total < needed ? total : needed;
        scalars[kLastVictimScalar] = DSA_SPARSE_TURBO_FUSED_NOT_FOUND;
    }
    asc_syncthreads();
    const int32_t take_empty = scalars[kRefillEmptyScalar];
    int32_t rank = empty_prefix;
    if (rank < take_empty) {
        for (uint32_t pos = tid * slot_chunk; pos < (tid + 1U) * slot_chunk; ++pos) {
            const uint32_t slot = CursorSlot(cursor, pos);
            if (IsProtectedSlot(protected_bits, slot) ||
                request_slot_to_index[slot] != DSA_SPARSE_TURBO_FUSED_NOT_FOUND) continue;
            if (rank < take_empty) {
                request_slot_to_index[slot] = kFreeListed;
                request_free_slots[available + rank] = static_cast<int32_t>(slot);
                if (rank == take_empty - 1) scalars[kLastVictimScalar] = static_cast<int32_t>(slot);
            }
            ++rank;
        }
    }
    asc_threadfence_block();
    asc_syncthreads();

    if (available + take_empty < static_cast<int32_t>(DSA_SPARSE_TURBO_FUSED_FREE_SLOT_COUNT)) {
        int32_t victim_count = 0;
        for (uint32_t pos = tid * slot_chunk; pos < (tid + 1U) * slot_chunk; ++pos) {
            const uint32_t slot = CursorSlot(cursor, pos);
            if (!IsProtectedSlot(protected_bits, slot) && request_slot_to_index[slot] >= 0)
                ++victim_count;
        }
        const int32_t victim_prefix = BlockExclusiveScan(victim_count, warp_totals);
        if (tid == 0U) {
            const int32_t total = warp_totals[DSA_SPARSE_TURBO_FUSED_WARP_COUNT - 1U];
            const int32_t needed =
                static_cast<int32_t>(DSA_SPARSE_TURBO_FUSED_FREE_SLOT_COUNT) - available - take_empty;
            scalars[kRefillVictimScalar] = total < needed ? total : needed;
        }
        asc_syncthreads();
        const int32_t take_victim = scalars[kRefillVictimScalar];
        rank = victim_prefix;
        if (rank < take_victim) {
            for (uint32_t pos = tid * slot_chunk; pos < (tid + 1U) * slot_chunk; ++pos) {
                const uint32_t slot = CursorSlot(cursor, pos);
                if (IsProtectedSlot(protected_bits, slot)) continue;
                const int32_t token = request_slot_to_index[slot];
                if (token < 0) continue;
                if (rank < take_victim) {
                    if (token < static_cast<int32_t>(index_capacity) &&
                        request_index[token] == static_cast<int32_t>(slot))
                        request_index[token] = DSA_SPARSE_TURBO_FUSED_NOT_FOUND;
                    request_slot_to_index[slot] = kFreeListed;
                    request_free_slots[available + take_empty + rank] = static_cast<int32_t>(slot);
                    if (rank == take_victim - 1) scalars[kLastVictimScalar] = static_cast<int32_t>(slot);
                }
                ++rank;
            }
        }
    } else if (tid == 0U) {
        scalars[kRefillVictimScalar] = 0;
    }
    asc_threadfence_block();
    asc_syncthreads();
    if (tid == 0U) {
        const int32_t count = available + scalars[kRefillEmptyScalar] + scalars[kRefillVictimScalar];
        scalars[kAvailableScalar] = count;
        request_free_head[3] = count;
        const int32_t last = scalars[kLastVictimScalar];
        if (last >= 0) {
            scalars[kCursorScalar] = (last + 1) % DSA_SPARSE_TURBO_FUSED_SLOT_COUNT;
            request_free_head[1] = scalars[kCursorScalar];
        }
    }
    asc_syncthreads();
}

// Fused classification + lookup + miss allocation for one query row.
//
// Compared with the turbo baseline (which consumed a framework-generated
// lookup_mask), this kernel classifies every Top-K token in-kernel using the
// request-level verify_start/tail_start (loaded once per request) and the
// query's current position:
//
//   token < 0 || token >= index_capacity      -> mapped = -1,        miss = 0
//   token < tail_start                        -> history (lookup path)
//   tail_start <= token <= current_position  -> even/odd tail block
//   token > current_position                  -> mapped = -1,        miss = 0
//
// The final mapped_indices/miss_mask pair describes the full transaction:
// history hit -> lookup_offsets(slot); history miss allocated ->
// lookup_offsets(slot) with miss_mask=1. A later row hitting a slot filled
// earlier in this transaction also gets miss_mask=1 until cache fill completes.
__simt_callee__ inline void ProcessQuery(
    __gm__ int32_t* request_index,
    __gm__ int32_t* request_slot_to_index,
    __gm__ int32_t* request_free_slots,
    __gm__ int32_t* request_free_head,
    __gm__ int32_t* query_index,
    __gm__ int32_t* query_positions,
    __gm__ int32_t* mapped_indices,
    __gm__ int32_t* miss_mask,
    __ubuf__ uint32_t* protected_bits,
    __ubuf__ int32_t* warp_totals,
    __ubuf__ int32_t* scalars,
    uint32_t query_id,
    uint32_t query_end,
    uint32_t index_capacity,
    int32_t is_mtp,
    int32_t replaceable_base,
    int32_t tail_base,
    int32_t fallback_slot,
    int32_t block_size)
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t thread_count = static_cast<uint32_t>(blockDim.x);
    constexpr uint32_t query_chunk =
        DSA_SPARSE_TURBO_FUSED_QUERY_WIDTH /
        DSA_SPARSE_TURBO_FUSED_SIMT_THREADS;
    const uint64_t query_base =
        static_cast<uint64_t>(query_id) *
        DSA_SPARSE_TURBO_FUSED_QUERY_WIDTH;
    const uint32_t query_begin = tid * query_chunk;

    const int32_t tail_start = scalars[kTailStartScalar];
    const int32_t current_position = query_positions[query_id];

    int32_t query_values[query_chunk];
    int32_t query_is_history[query_chunk];
    int32_t local_mapped[query_chunk];
    int32_t local_miss_candidates[query_chunk];
    int32_t local_misses[query_chunk];
#pragma unroll
    for (uint32_t local_entry = 0U;
         local_entry < query_chunk;
         ++local_entry) {
        const uint64_t offset =
            query_base + query_begin + local_entry;
        const int32_t token = query_index[offset];
        query_values[local_entry] = token;
        local_miss_candidates[local_entry] = 0;
        local_misses[local_entry] = 0;
        if (current_position < 0 || token < 0 ||
            token >= static_cast<int32_t>(index_capacity)) {
            query_is_history[local_entry] = 0;
            local_mapped[local_entry] = kInvalidIndex;
        } else if (token < tail_start) {
            query_is_history[local_entry] = 1;
            local_mapped[local_entry] = kInvalidIndex;
        } else if (token <= current_position) {
            query_is_history[local_entry] = 0;
            local_mapped[local_entry] =
                tail_base + ((token / block_size) % 2) * (2 * block_size)
                + token % block_size;
        } else {
            query_is_history[local_entry] = 0;
            local_mapped[local_entry] = kInvalidIndex;
        }
    }

#pragma unroll
    for (uint32_t local_entry = 0U;
         local_entry < query_chunk;
         ++local_entry) {
        if (query_is_history[local_entry] == 0) {
            continue;
        }
        const int32_t token = query_values[local_entry];
        const int32_t observed =
            request_index[static_cast<uint32_t>(token)];
        if (observed >= 0 &&
            observed < static_cast<int32_t>(
                           DSA_SPARSE_TURBO_FUSED_SLOT_COUNT)) {
            local_mapped[local_entry] = LookupOffset(
                observed, replaceable_base);
            ProtectSlot(protected_bits,
                        static_cast<uint32_t>(observed));
        } else {
            local_miss_candidates[local_entry] = 1;
        }
    }

    // Reserve each missing token with its first query position. Negative
    // reservations cannot be mistaken for a resident slot. This makes a
    // repeated token consume one free slot, as in the A3 implementation.
#pragma unroll
    for (uint32_t local_entry = 0U;
         local_entry < query_chunk;
         ++local_entry) {
        if (local_miss_candidates[local_entry] == 0) continue;
        const uint32_t position = query_begin + local_entry;
        const int32_t reservation = -static_cast<int32_t>(
            DSA_SPARSE_TURBO_FUSED_QUERY_WIDTH + 1U - position);
        asc_atomic_min(request_index + static_cast<uint32_t>(query_values[local_entry]),
                       reservation);
    }
    asc_threadfence_block();
    asc_syncthreads();

    int32_t local_miss_count = 0;
#pragma unroll
    for (uint32_t local_entry = 0U;
         local_entry < query_chunk;
         ++local_entry) {
        if (local_miss_candidates[local_entry] == 0) continue;
        const uint32_t position = query_begin + local_entry;
        const int32_t reservation = -static_cast<int32_t>(
            DSA_SPARSE_TURBO_FUSED_QUERY_WIDTH + 1U - position);
        const int32_t token = query_values[local_entry];
        local_miss_candidates[local_entry] =
            request_index[static_cast<uint32_t>(token)] == reservation ? 1 : 2;
        local_miss_count += local_miss_candidates[local_entry] == 1;
    }
    const int32_t miss_prefix =
        BlockExclusiveScan(local_miss_count, warp_totals);
    const int32_t total_misses =
        warp_totals[DSA_SPARSE_TURBO_FUSED_WARP_COUNT - 1U];

    if (total_misses > scalars[kAvailableScalar]) {
        // Refill is the only point where an unvisited MTP row could lose an
        // existing hit. Protect those hits before choosing victims. The
        // common request that fits the 2K list pays no extra index scan.
        const uint64_t future_begin =
            (static_cast<uint64_t>(query_id) + 1U) *
            DSA_SPARSE_TURBO_FUSED_QUERY_WIDTH;
        const uint64_t future_end =
            static_cast<uint64_t>(query_end) *
            DSA_SPARSE_TURBO_FUSED_QUERY_WIDTH;
        for (uint64_t offset = future_begin + tid;
             offset < future_end; offset += thread_count) {
            const int32_t token = query_index[offset];
            if (token < 0 || token >= static_cast<int32_t>(index_capacity) ||
                token >= tail_start) continue;
            const int32_t slot = request_index[static_cast<uint32_t>(token)];
            if (slot >= 0 && slot < static_cast<int32_t>(
                DSA_SPARSE_TURBO_FUSED_SLOT_COUNT)) {
                ProtectSlot(protected_bits, static_cast<uint32_t>(slot));
            }
        }
        asc_syncthreads();
        RefillRequest(
            request_index,
            request_slot_to_index,
            request_free_slots,
            request_free_head,
            protected_bits,
            warp_totals,
            scalars,
            index_capacity);
        asc_syncthreads();
    }
    const int32_t available = scalars[kAvailableScalar];
    if (tid == 0U && total_misses > available) {
        scalars[kErrorScalar] = 1;
    }
    asc_syncthreads();
    int32_t budget = total_misses;
    if (budget > available) budget = available;

    int32_t local_rank = 0;
#pragma unroll
    for (uint32_t local_entry = 0U;
         local_entry < query_chunk;
         ++local_entry) {
        if (local_miss_candidates[local_entry] != 1) {
            continue;
        }
        const int32_t miss_rank = miss_prefix + local_rank;
        ++local_rank;
        if (miss_rank >= budget) {
            continue;
        }
        const int32_t token = query_values[local_entry];
        const int32_t slot =
            request_free_slots[static_cast<uint32_t>(available - 1 - miss_rank)];
        if (slot < 0 ||
            slot >= static_cast<int32_t>(
                        DSA_SPARSE_TURBO_FUSED_SLOT_COUNT) ||
            request_slot_to_index[static_cast<uint32_t>(slot)] != kFreeListed) {
            asc_atomic_or(scalars + kErrorScalar, 1);
            request_index[static_cast<uint32_t>(token)] = kInvalidIndex;
            continue;
        }
        request_slot_to_index[
            static_cast<uint32_t>(slot)] = token;
        request_index[
            static_cast<uint32_t>(token)] = slot;
        local_mapped[local_entry] =
            LookupOffset(slot, replaceable_base);
        local_misses[local_entry] = 1;
        ProtectSlot(protected_bits,
                    static_cast<uint32_t>(slot));
    }
    asc_threadfence_block();
    asc_syncthreads();
    // All writers have committed before duplicate positions read their
    // winner's slot. Unallocated reservations are restored to -1.
#pragma unroll
    for (uint32_t local_entry = 0U;
         local_entry < query_chunk;
         ++local_entry) {
        if (local_miss_candidates[local_entry] == 0) continue;
        const int32_t token = query_values[local_entry];
        const int32_t slot = request_index[static_cast<uint32_t>(token)];
        if (slot >= 0 && slot < static_cast<int32_t>(
            DSA_SPARSE_TURBO_FUSED_SLOT_COUNT)) {
            local_mapped[local_entry] = LookupOffset(slot, replaceable_base);
            ProtectSlot(protected_bits, static_cast<uint32_t>(slot));
        } else if (local_miss_candidates[local_entry] == 1) {
            request_index[static_cast<uint32_t>(token)] = kInvalidIndex;
        }
    }
    asc_threadfence_block();
    asc_syncthreads();
    if (tid == 0U) {
        scalars[kAvailableScalar] = available - budget;
        request_free_head[3] = available - budget;
    }
    asc_syncthreads();

#pragma unroll
    for (uint32_t local_entry = 0U;
         local_entry < query_chunk;
         ++local_entry) {
        const uint64_t offset =
            query_base + query_begin + local_entry;
        // The fallback remains an ABI sentinel for a corrupt or unsupported
        // state. Valid Q<=4 requests have enough physical slots.
        if (query_is_history[local_entry] != 0 &&
            local_miss_candidates[local_entry] != 0 &&
            local_mapped[local_entry] == kInvalidIndex) {
            mapped_indices[offset] = fallback_slot;
            miss_mask[offset] = 0;
        } else {
            mapped_indices[offset] = local_mapped[local_entry];
            miss_mask[offset] = local_misses[local_entry];
        }
    }
}

// Initialize the fused outputs for an invalid request (pool entry out of
// range, bad query range, or a non-zero free_head fail-closed marker), so the
// caller's output tensors are always fully written.
__simt_callee__ inline void InitializeInvalidQueryRange(
    __gm__ int32_t* mapped_indices,
    __gm__ int32_t* miss_mask,
    uint32_t query_begin,
    uint32_t query_end)
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    constexpr uint32_t query_chunk =
        DSA_SPARSE_TURBO_FUSED_QUERY_WIDTH /
        DSA_SPARSE_TURBO_FUSED_SIMT_THREADS;
    const uint32_t entry_begin = tid * query_chunk;
    for (uint32_t query_id = query_begin;
         query_id < query_end;
         ++query_id) {
        const uint64_t query_base =
            static_cast<uint64_t>(query_id) *
            DSA_SPARSE_TURBO_FUSED_QUERY_WIDTH;
#pragma unroll
        for (uint32_t local_entry = 0U;
             local_entry < query_chunk;
             ++local_entry) {
            const uint64_t offset =
                query_base + entry_begin + local_entry;
            mapped_indices[offset] = kInvalidIndex;
            miss_mask[offset] = 0;
        }
    }
}

__simt_callee__ inline void ProcessRequest(
    __gm__ int32_t* index,
    __gm__ int32_t* slot_to_index,
    __gm__ int32_t* free_slots,
    __gm__ int32_t* free_head,
    __gm__ int32_t* request_rows,
    __gm__ int32_t* query_start_loc,
    __gm__ int32_t* query_index,
    __gm__ int32_t* query_positions,
    __gm__ int32_t* verify_starts,
    __gm__ int32_t* tail_starts,
    __gm__ int32_t* mapped_indices,
    __gm__ int32_t* miss_mask,
    __ubuf__ uint32_t* shared_scratch,
    uint32_t req_id,
    uint32_t pool_capacity,
    uint32_t query_num,
    bool reuse_scratch,
    uint32_t index_capacity,
    int32_t is_mtp,
    int32_t replaceable_base,
    int32_t tail_base,
    int32_t fallback_slot,
    int32_t block_size)
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t thread_count = static_cast<uint32_t>(blockDim.x);
    __ubuf__ uint32_t* protected_bits = shared_scratch;
    __ubuf__ int32_t* warp_totals =
        reinterpret_cast<__ubuf__ int32_t*>(
            protected_bits + DSA_SPARSE_TURBO_FUSED_PROTECTED_WORDS);
    __ubuf__ int32_t* scalars =
        warp_totals + DSA_SPARSE_TURBO_FUSED_WARP_COUNT;

    for (uint32_t word = tid;
         word < DSA_SPARSE_TURBO_FUSED_PROTECTED_WORDS;
         word += thread_count) {
        protected_bits[word] = 0U;
    }
    if (tid == 0U) {
        const int32_t pool_entry = request_rows[req_id];
        const int32_t query_begin = query_start_loc[req_id];
        const int32_t query_end = query_start_loc[req_id + 1U];
        scalars[kPoolEntryScalar] = pool_entry;
        scalars[kFreeHeadScalar] = 0;
        scalars[kCursorScalar] = 0;
        scalars[kLastVictimScalar] = DSA_SPARSE_TURBO_FUSED_NOT_FOUND;
        scalars[kQueryBeginScalar] = query_begin;
        scalars[kQueryEndScalar] = query_end;
        scalars[kAvailableScalar] = 0;
        scalars[kErrorScalar] = 0;
        scalars[kVerifyStartScalar] = 0;
        scalars[kTailStartScalar] = 0;
        if (pool_entry >= 0 &&
            pool_entry < static_cast<int32_t>(pool_capacity)) {
            __gm__ int32_t* request_free_head =
                free_head + static_cast<uint64_t>(pool_entry) *
                                DSA_SPARSE_TURBO_FUSED_FREE_HEAD_STRIDE;
            scalars[kFreeHeadScalar] = request_free_head[0];
            int32_t cursor = request_free_head[1];
            if (cursor < 0 ||
                cursor >= static_cast<int32_t>(
                              DSA_SPARSE_TURBO_FUSED_SLOT_COUNT)) {
                cursor = 0;
            }
            scalars[kCursorScalar] = cursor;
            // Both compact anchors are prepared once per Decode step by the
            // framework and shared by the exact and prefetch lookup paths.
            scalars[kVerifyStartScalar] = verify_starts[req_id];
            scalars[kTailStartScalar] = tail_starts[req_id];
        }
    }
    asc_syncthreads();

    const int32_t pool_entry_value = scalars[kPoolEntryScalar];
    const int32_t query_begin_value = scalars[kQueryBeginScalar];
    const int32_t query_end_value = scalars[kQueryEndScalar];
    const bool query_range_valid =
        query_begin_value >= 0 &&
        query_end_value > query_begin_value &&
        query_end_value <= static_cast<int32_t>(query_num);
    if (pool_entry_value < 0 ||
        pool_entry_value >= static_cast<int32_t>(pool_capacity) ||
        !query_range_valid ||
        scalars[kFreeHeadScalar] != 0) {
        // Fail-closed path: outputs are still fully initialized so callers
        // never observe garbage.
        if (query_range_valid) {
            InitializeInvalidQueryRange(
                mapped_indices,
                miss_mask,
                static_cast<uint32_t>(query_begin_value),
                static_cast<uint32_t>(query_end_value));
        }
        return;
    }

    const uint32_t pool_entry =
        static_cast<uint32_t>(pool_entry_value);
    __gm__ int32_t* request_index =
        index + static_cast<uint64_t>(pool_entry) *
                    index_capacity;
    __gm__ int32_t* request_slot_to_index =
        slot_to_index + static_cast<uint64_t>(pool_entry) *
                            DSA_SPARSE_TURBO_FUSED_SLOT_COUNT;
    __gm__ int32_t* request_free_slots =
        free_slots + static_cast<uint64_t>(pool_entry) *
                         DSA_SPARSE_TURBO_FUSED_FREE_SLOT_COUNT;
    __gm__ int32_t* request_free_head =
        free_head + static_cast<uint64_t>(pool_entry) *
                        DSA_SPARSE_TURBO_FUSED_FREE_HEAD_STRIDE;
    if (tid == 0U) {
        const int32_t available = request_free_head[3];
        scalars[kAvailableScalar] = available;
        request_free_head[0] = 1;
        if (available < 0 || available > static_cast<int32_t>(
            DSA_SPARSE_TURBO_FUSED_FREE_SLOT_COUNT)) {
            scalars[kErrorScalar] = 1;
        }
    }
    asc_syncthreads();
    if (scalars[kErrorScalar] != 0) {
        InitializeInvalidQueryRange(
            mapped_indices, miss_mask,
            static_cast<uint32_t>(query_begin_value),
            static_cast<uint32_t>(query_end_value));
        return;
    }

    for (uint32_t query_id =
             static_cast<uint32_t>(query_begin_value);
         query_id < static_cast<uint32_t>(query_end_value);
         ++query_id) {
        ProcessQuery(
            request_index,
            request_slot_to_index,
            request_free_slots,
            request_free_head,
            query_index,
            query_positions,
            mapped_indices,
            miss_mask,
            protected_bits,
            warp_totals,
            scalars,
            query_id,
            static_cast<uint32_t>(query_end_value),
            index_capacity,
            is_mtp,
            replaceable_base,
            tail_base,
            fallback_slot,
            block_size);
        asc_syncthreads();
    }

    // Query rows of one request run inside the same SFA launch. A later row
    // can hit a slot allocated by an earlier row, but its attention core
    // cannot wait for the earlier core's cache write. Promote every use of a
    // newly allocated slot to a Host read for this transaction. The slot is
    // still filled and becomes a regular hit in the next invocation.
    for (uint32_t word = tid;
         word < DSA_SPARSE_TURBO_FUSED_PROTECTED_WORDS;
         word += thread_count) {
        protected_bits[word] = 0U;
    }
    asc_syncthreads();
    const uint32_t request_entries =
        static_cast<uint32_t>(query_end_value - query_begin_value) *
        DSA_SPARSE_TURBO_FUSED_QUERY_WIDTH;
    const uint64_t request_offset =
        static_cast<uint64_t>(query_begin_value) *
        DSA_SPARSE_TURBO_FUSED_QUERY_WIDTH;
    for (uint32_t entry = tid; entry < request_entries;
         entry += thread_count) {
        const uint64_t offset = request_offset + entry;
        if (miss_mask[offset] == 0) {
            continue;
        }
        const int32_t slot = InternalSlotFromMapped(
            mapped_indices[offset], replaceable_base);
        if (slot >= 0) {
            ProtectSlot(protected_bits, static_cast<uint32_t>(slot));
        }
    }
    asc_syncthreads();
    for (uint32_t entry = tid; entry < request_entries;
         entry += thread_count) {
        const uint64_t offset = request_offset + entry;
        const int32_t slot = InternalSlotFromMapped(
            mapped_indices[offset], replaceable_base);
        if (slot >= 0 &&
            IsProtectedSlot(protected_bits, static_cast<uint32_t>(slot))) {
            miss_mask[offset] = 1;
        }
    }
    asc_syncthreads();
    if (tid == 0U) request_free_head[0] = scalars[kErrorScalar];
    asc_syncthreads();
    if (reuse_scratch) {
        asc_syncthreads();
    }
}

__simt_vf__ __launch_bounds__(DSA_SPARSE_TURBO_FUSED_SIMT_THREADS) inline void
DsaSparseTurboFusedLookupUpdateBatchSimt(
    __gm__ int32_t* index,
    __gm__ int32_t* slot_to_index,
    __gm__ int32_t* free_slots,
    __gm__ int32_t* free_head,
    __gm__ int32_t* request_rows,
    __gm__ int32_t* query_start_loc,
    __gm__ int32_t* query_index,
    __gm__ int32_t* query_positions,
    __gm__ int32_t* verify_starts,
    __gm__ int32_t* tail_starts,
    __gm__ int32_t* mapped_indices,
    __gm__ int32_t* miss_mask,
    __ubuf__ uint32_t* shared_scratch,
    uint32_t core_idx,
    uint32_t core_count,
    uint32_t req_num,
    uint32_t pool_capacity,
    uint32_t query_num,
    uint32_t index_capacity,
    int32_t is_mtp,
    int32_t replaceable_base,
    int32_t tail_base,
    int32_t fallback_slot,
    int32_t block_size,
    uint32_t prepare_plan,
    uint32_t metadata_flags,
    uint32_t host_pages,
    uint32_t write_host,
    __gm__ int32_t* plan_scratch,
    __gm__ int16_t* membership,
    __gm__ int32_t* attention_topk,
    __gm__ int32_t* query_table,
    __gm__ int32_t* query_info,
    __gm__ int32_t* query_host_table,
    __gm__ int32_t* query_count)
{
    // asc_vf_call creates a SIMT block inside each AI Vector core. SIMT's
    // blockIdx/gridDim are local to that core, not the AI Core launch grid.
    const uint32_t request_stride = core_count;
    const uint32_t worker = static_cast<uint32_t>(threadIdx.x);
    const uint32_t workers = static_cast<uint32_t>(blockDim.x);
    const DsaSparseTurboFusedLookupUpdateBatchTilingData plan_tiling{
        req_num, pool_capacity, query_num, index_capacity, is_mtp,
        replaceable_base, tail_base, fallback_slot, block_size,
        prepare_plan, metadata_flags, host_pages, write_host};
    const int32_t active_value = prepare_plan != 0U ?
        DsaPlanInteger(query_start_loc, req_num - 1U, metadata_flags & 2U) : 0;
    const uint32_t active_queries = active_value >= 0 && active_value <= static_cast<int32_t>(query_num) ?
        static_cast<uint32_t>(active_value) : 0U;
    if (prepare_plan != 0U && core_idx == 0U && worker == 0U) query_count[0] = active_queries;
    for (uint32_t req_id = core_idx;
         req_id < req_num;
         req_id += request_stride) {
        auto* metadata = prepare_plan != 0U ? plan_scratch + req_id * 160U : nullptr;
        bool cold = false;
        if (prepare_plan != 0U) {
            DsaPreparePlanRequest(request_rows, query_start_loc, query_positions, verify_starts,
                                  metadata, query_info, req_id, worker, workers, plan_tiling);
            asc_threadfence_block();
            asc_syncthreads();
            const int32_t pool = metadata[0];
            cold = pool >= 0 && pool < static_cast<int32_t>(pool_capacity) && free_head[pool * 16 + 2] == 0;
        }
        ProcessRequest(
            index,
            slot_to_index,
            free_slots,
            free_head,
            prepare_plan != 0U ? metadata : request_rows,
            prepare_plan != 0U ? metadata + 32 : query_start_loc,
            query_index,
            prepare_plan != 0U ? query_info : query_positions,
            prepare_plan != 0U ? metadata + 64 : verify_starts,
            prepare_plan != 0U ? metadata + 96 : tail_starts,
            mapped_indices,
            miss_mask,
            shared_scratch,
            prepare_plan != 0U ? 0U : req_id,
            pool_capacity,
            query_num,
            req_id + request_stride < req_num,
            index_capacity,
            is_mtp,
            replaceable_base,
            tail_base,
            fallback_slot,
            block_size);
        if (prepare_plan != 0U) {
            const int32_t begin = metadata[32], end = metadata[33];
            if (begin >= 0 && end >= begin && end <= static_cast<int32_t>(query_num)) {
                for (int32_t query = begin; query < end; ++query) {
                    const uint32_t flags = DsaEmitPlanQuery(query_index, mapped_indices, miss_mask, free_head, tail_starts,
                                     membership, attention_topk, query_table, query_info, query_host_table,
                                     query, active_queries, cold, worker, workers, plan_tiling);
                    asc_threadfence_block();
                    asc_syncthreads();
                    auto* warp_totals = reinterpret_cast<__ubuf__ int32_t*>(
                        shared_scratch + DSA_SPARSE_TURBO_FUSED_PROTECTED_WORDS);
                    EmitPlanStats(membership, flags, query, warp_totals);
                }
                const int32_t pool = metadata[0];
                if (worker == 0U && pool >= 0 && pool < static_cast<int32_t>(pool_capacity) &&
                    free_head[pool * 16] == 0) free_head[pool * 16 + 2] = 1;
            }
            asc_threadfence_block();
            asc_syncthreads();
        }
    }
    if (prepare_plan != 0U) {
        for (uint32_t query = active_queries + core_idx; query < query_num; query += core_count) {
            DsaEmitPlanQuery(query_index, mapped_indices, miss_mask, free_head, tail_starts,
                             membership, attention_topk, query_table, query_info, query_host_table,
                             query, active_queries, false, worker, workers, plan_tiling);
            asc_syncthreads();
            if (worker == 0U) {
                const uint64_t descriptor = static_cast<uint64_t>(query) * 16400U + DSA_PLAN_MISS_DESCRIPTOR;
                for (uint32_t half = 0; half < 2U; ++half) {
                    membership[descriptor + half * 16U] = 0;
                    membership[descriptor + half * 16U + 1U] = DSA_PLAN_MISS_READY;
                    membership[descriptor + half * 16U + 2U] = DSA_PLAN_COMPACT_READY;
                }
            }
            asc_syncthreads();
        }
    }
}

}  // namespace DsaSparseTurboFusedLookupUpdateBatch

#endif  // DSA_SPARSE_LOOKUP_UPDATE_TURBO_FUSED_SIMT_H
