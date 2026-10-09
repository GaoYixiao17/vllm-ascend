/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */
#ifndef DSA_LOOKUP_SIMT_H
#define DSA_LOOKUP_SIMT_H

#include "simt_api/common_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"

namespace AscendC::DsaLookupSimt {

constexpr uint32_t THREADS = 256;
constexpr uint32_t WARP_SIZE = 32;
constexpr uint32_t WARPS = THREADS / WARP_SIZE;
constexpr uint32_t QUERY_HALF = 1024;
constexpr uint32_t QUERY_WIDTH = 2048;
constexpr uint32_t LANES = QUERY_HALF / THREADS;
constexpr uint32_t TOTALS_OFFSET = 256;
constexpr uint32_t SCRATCH_WORDS = TOTALS_OFFSET + WARPS + 256;
constexpr uint32_t FREE_PER_ROW = 2048;
constexpr uint32_t FREE_PER_HALF = 1024;
constexpr uint32_t HEAD_SEGMENT = 16;
constexpr uint32_t PLAN_STORAGE = 16400;
constexpr uint32_t PLAN_BEGIN = 14336;
constexpr uint32_t PLAN_CONTROL = 16384;
constexpr uint32_t PLAN_MISS_DESCRIPTOR = 14304;
constexpr int16_t PLAN_MISS_READY = 0x5A4E;
constexpr int16_t PLAN_SHARED_PREFETCH_READY = 0x5A51;
constexpr uint32_t PLAN_STATUS = 2064;
constexpr int32_t INVALID = -1;
constexpr int32_t DENSE_ROW_MODE = 1;
constexpr int32_t SPARSE_ROW_MODE = 2;
constexpr int16_t CURRENT_KV_DESCRIPTOR_MARKER = 0x5A57;
constexpr int16_t ROW_PRIVATE_PLAN = 0x5A52;

__simt_callee__ inline int32_t ExclusiveScan(int32_t value, __ubuf__ int32_t* totals) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & (WARP_SIZE - 1);
    const uint32_t warp = tid / WARP_SIZE;
    int32_t inclusive = value;
    for (uint32_t delta = 1; delta < WARP_SIZE; delta <<= 1) {
        const int32_t preceding = asc_shfl_up(inclusive, delta);
        if (lane >= delta) { inclusive += preceding; }
    }
    if (lane == WARP_SIZE - 1) { totals[warp] = inclusive; }
    asc_syncthreads();
    if (warp == 0) {
        int32_t sum = lane < WARPS ? totals[lane] : 0;
        for (uint32_t delta = 1; delta < WARP_SIZE; delta <<= 1) {
            const int32_t preceding = asc_shfl_up(sum, delta);
            if (lane >= delta) { sum += preceding; }
        }
        if (lane < WARPS) { totals[lane] = sum; }
    }
    asc_syncthreads();
    return (warp == 0 ? 0 : totals[warp - 1]) + inclusive - value;
}

__simt_callee__ inline void InitializePlan(
    __gm__ int16_t* membership, __gm__ int32_t* indices,
    __gm__ int32_t* table, __gm__ int32_t* lengths, __gm__ int32_t* status,
    uint32_t token, int32_t pool, uint32_t half, uint32_t cache_stride,
    int32_t position, uint32_t current_slot, bool write_host,
    bool initialize_body, bool compact)
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t plan_storage = compact ? 2096U : PLAN_STORAGE;
    const uint32_t plan_begin = compact ? 32U : PLAN_BEGIN;
    const uint32_t plan_control = compact ? 2080U : PLAN_CONTROL;
    const uint32_t plan_descriptor = compact ? 0U : PLAN_MISS_DESCRIPTOR;
    const uint64_t membership_base = static_cast<uint64_t>(token) * plan_storage;
    const uint64_t row_base = static_cast<uint64_t>(token) * QUERY_WIDTH + half * QUERY_HALF;
    // The two half blocks own disjoint body ranges. Half zero owns control,
    // prefix, status, table and length.
    // Active sparse and dense rows overwrite the complete body below. Only
    // padding and invalid-pool rows need an explicit empty body.
    if (initialize_body) {
        for (uint32_t i = tid; i < QUERY_HALF; i += THREADS) {
            membership[membership_base + plan_begin + half * QUERY_HALF + i] = 0;
            if (!compact) { indices[row_base + i] = INVALID; }
        }
    }
    if (tid == 0) {
        membership[membership_base + plan_descriptor + half * 16] = 0;
        membership[membership_base + plan_descriptor + half * 16 + 1] = PLAN_MISS_READY;
        membership[membership_base + plan_descriptor + half * 16 + 2] = 0;
        membership[membership_base + plan_descriptor + half * 16 + 3] = 0;
        membership[membership_base + plan_descriptor + half * 16 + 4] = 0;
    }
    if (half != 0) {
        return;
    }
    // The reserved prefix and compact-list payloads are consumed only up to
    // their descriptor counts. Resetting the descriptors above is sufficient;
    // clearing the unused payload would add about 24 KiB of stores per token.
    const int32_t physical_pool = pool >= 0 ? pool : 0;
    if (!compact) {
        for (uint32_t i = tid; i < PLAN_STATUS; i += THREADS) {
            status[static_cast<uint64_t>(token) * PLAN_STATUS + i] = 0;
        }
        const uint32_t pages = cache_stride / 128;
        for (uint32_t i = tid; i < pages; i += THREADS) {
            table[static_cast<uint64_t>(token) * pages + i] =
                physical_pool * static_cast<int32_t>(pages) + static_cast<int32_t>(i);
        }
    }
    if (tid == 0) {
        __gm__ int16_t* control = membership + membership_base + plan_control;
        control[0] = 0x5A4D;
        control[1] = 0x5A45;
        control[2] = QUERY_WIDTH;
        control[3] = plan_begin;
        control[4] = physical_pool;
        control[5] = 0x5A44;
        control[6] = static_cast<int16_t>(cache_stride);
        for (uint32_t i = 7; i < 16; ++i) { control[i] = 0; }
        control[7] = ROW_PRIVATE_PLAN;
        control[11] = static_cast<int16_t>(static_cast<uint32_t>(position) & 0xffffU);
        control[12] = static_cast<int16_t>(static_cast<uint32_t>(position) >> 16U);
        control[13] = static_cast<int16_t>(write_host && position >= 0);
        control[14] = static_cast<int16_t>(current_slot);
        control[15] = CURRENT_KV_DESCRIPTOR_MARKER;
        if (!compact) { lengths[token] = static_cast<int32_t>(cache_stride); }
    }
}

// One block owns a flattened query half. The forward index is read-only:
// repeated misses allocate different slots from disjoint free-list segments.
__simt_callee__ inline void ProcessSegment(
    __gm__ int32_t* index, __gm__ int32_t* reverse,
    __gm__ int32_t* free_slots, __gm__ int32_t* free_head,
    __gm__ int32_t* pool_indices, __gm__ int32_t* topk,
    __gm__ int32_t* modes, __gm__ int32_t* tail_starts,
    __gm__ int32_t* resident_tail_starts, __gm__ int32_t* plan_rows,
    __gm__ int32_t* resident_slots, __gm__ int32_t* miss_mask,
    __gm__ int32_t* attention_slots, __gm__ int16_t* membership,
    __gm__ int32_t* plan_indices, __gm__ int32_t* plan_table,
    __gm__ int32_t* plan_lengths, __gm__ int32_t* plan_status,
    __ubuf__ int32_t* scratch, uint32_t row, uint32_t half,
    uint32_t pool_capacity, uint32_t index_width,
    uint32_t rows_per_request, uint32_t slot_count,
    uint32_t free_slot_count, uint32_t head_stride,
    uint32_t plan_tokens, uint32_t cache_stride, uint32_t prepare_mode,
    uint32_t write_host)
{
    const bool compact = (prepare_mode & 4U) != 0U;
    const uint32_t plan_storage = compact ? 2096U : PLAN_STORAGE;
    const uint32_t plan_begin = compact ? 32U : PLAN_BEGIN;
    const uint32_t plan_descriptor = compact ? 0U : PLAN_MISS_DESCRIPTOR;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t row_in_request = row % rows_per_request;
    const uint32_t lane_begin = half * QUERY_HALF + tid * LANES;
    const uint64_t row_base = static_cast<uint64_t>(row) * QUERY_WIDTH;
    const int32_t pool = pool_indices[row];
    const int32_t mode = modes[row];
    const bool sparse = mode == SPARSE_ROW_MODE && pool >= 0 &&
                        static_cast<uint32_t>(pool) < pool_capacity;
    const int32_t plan_token = plan_tokens == 0U ? INVALID : plan_rows[row];
    const bool has_plan = plan_token >= 0 && static_cast<uint32_t>(plan_token) < plan_tokens;
    if (has_plan) {
        InitializePlan(membership, plan_indices, plan_table, plan_lengths, plan_status,
            static_cast<uint32_t>(plan_token), pool, half, cache_stride,
            tail_starts[row] + static_cast<int32_t>(row_in_request),
            slot_count + row_in_request, write_host != 0U && sparse,
            !sparse && mode != DENSE_ROW_MODE, compact);
    }
    if (!sparse) {
        for (uint32_t j = 0; j < LANES; ++j) {
            const uint64_t off = row_base + lane_begin + j;
            const int32_t token = topk[off];
            const int32_t slot = mode == DENSE_ROW_MODE ? token : INVALID;
            resident_slots[off] = 0;
            if (!compact) { miss_mask[off] = 0; attention_slots[off] = slot; }
            if (has_plan && mode == DENSE_ROW_MODE) {
                membership[static_cast<uint64_t>(plan_token) * plan_storage + plan_begin + lane_begin + j] =
                    static_cast<int16_t>(token == INVALID ? 0 : slot + 1);
                if (!compact) { plan_indices[static_cast<uint64_t>(plan_token) * QUERY_WIDTH + lane_begin + j] = slot; }
            }
        }
        return;
    }
    const int32_t tail = tail_starts[row];
    const int32_t tail_offset = resident_tail_starts[row] - tail;
    const uint64_t index_base = static_cast<uint64_t>(pool) * index_width;
    const uint64_t reverse_base = static_cast<uint64_t>(pool) * slot_count;
    const uint64_t free_base = static_cast<uint64_t>(pool) * free_slot_count +
        row_in_request * FREE_PER_ROW + half * FREE_PER_HALF;
    const uint64_t head_offset = static_cast<uint64_t>(pool) * head_stride +
        (row_in_request * 2U + half) * HEAD_SEGMENT;
    int32_t query[LANES], observed[LANES], eligible[LANES];
    int32_t count = 0;
    for (uint32_t j = 0; j < LANES; ++j) {
        const int32_t token = topk[row_base + lane_begin + j];
        query[j] = token;
        const bool history = token >= 0 && static_cast<uint32_t>(token) < index_width && token < tail;
        observed[j] = history ? index[index_base + static_cast<uint32_t>(token)] : INVALID;
        eligible[j] = history && observed[j] == INVALID ? 1 : 0;
        count += eligible[j];
    }
    __ubuf__ int32_t* totals = scratch + TOTALS_OFFSET;
    const int32_t prefix = ExclusiveScan(count, totals);
    const int32_t total = totals[WARPS - 1U];
    const int32_t head = free_head[head_offset];
    const int32_t available = head >= 0 && head < static_cast<int32_t>(FREE_PER_HALF)
        ? static_cast<int32_t>(FREE_PER_HALF) - head : 0;
    const int32_t budget = total < available ? total : available;
    int32_t ordinal = prefix;
    for (uint32_t j = 0; j < LANES; ++j) {
        int32_t miss = 0;
        if (eligible[j] != 0) {
            if (ordinal < budget) {
                const int32_t slot = free_slots[free_base + static_cast<uint32_t>(head + ordinal)];
                reverse[reverse_base + static_cast<uint32_t>(slot)] = query[j];
                observed[j] = slot;
                miss = 1;
            }
            ++ordinal;
        }
        const int32_t slot = query[j] < tail ? observed[j] : query[j] + tail_offset;
        const uint64_t off = row_base + lane_begin + j;
        resident_slots[off] = observed[j];
        if (!compact) { miss_mask[off] = miss; attention_slots[off] = slot; }
        if (has_plan) {
            int32_t encoded = slot + 1;
            if (miss != 0) encoded = -encoded;
            if (query[j] == INVALID) encoded = 0;
            membership[static_cast<uint64_t>(plan_token) * plan_storage + plan_begin + lane_begin + j] =
                static_cast<int16_t>(encoded);
            if (!compact) {
                plan_indices[static_cast<uint64_t>(plan_token) * QUERY_WIDTH + lane_begin + j] =
                    query[j] == INVALID ? INVALID : slot;
            }
        }
    }
    if (tid == 0) {
        free_head[head_offset] = head + budget;
        if (has_plan) {
            const uint64_t descriptor = static_cast<uint64_t>(plan_token) * plan_storage +
                plan_descriptor + half * 16U;
            const bool safe = prepare_mode != 0U && head >= 0 &&
                head + budget < static_cast<int32_t>(FREE_PER_HALF);
            membership[descriptor] = static_cast<int16_t>(budget);
            membership[descriptor + 1U] = safe ? PLAN_MISS_READY : 0;
            membership[descriptor + 2U] = 0;
            membership[descriptor + 3U] = 0;
            membership[descriptor + 4U] = PLAN_SHARED_PREFETCH_READY;
        }
    }
}

__simt_vf__ __launch_bounds__(THREADS) inline void Run(
    __gm__ int32_t* index, __gm__ int32_t* reverse,
    __gm__ int32_t* free_slots, __gm__ int32_t* free_head,
    __gm__ int32_t* pool_indices, __gm__ int32_t* topk,
    __gm__ int32_t* modes, __gm__ int32_t* tail_starts,
    __gm__ int32_t* resident_tail_starts, __gm__ int32_t* plan_rows,
    __gm__ int32_t* resident_slots, __gm__ int32_t* miss_mask,
    __gm__ int32_t* attention_slots, __gm__ int16_t* membership,
    __gm__ int32_t* plan_indices, __gm__ int32_t* plan_table,
    __gm__ int32_t* plan_lengths, __gm__ int32_t* plan_status,
    __ubuf__ int32_t* scratch, uint32_t num_rows,
    uint32_t pool_capacity, uint32_t index_width,
    uint32_t rows_per_request, uint32_t slot_count,
    uint32_t free_slot_count, uint32_t head_stride,
    uint32_t plan_tokens, uint32_t cache_stride, uint32_t prepare_mode,
    uint32_t write_host, uint32_t core_index, uint32_t core_count)
{
    for (uint32_t job = core_index; job < num_rows * 2U; job += core_count) {
        ProcessSegment(index, reverse, free_slots, free_head, pool_indices, topk,
            modes, tail_starts, resident_tail_starts, plan_rows, resident_slots,
            miss_mask, attention_slots, membership, plan_indices, plan_table,
            plan_lengths, plan_status, scratch, job / 2U, job % 2U,
            pool_capacity, index_width, rows_per_request, slot_count,
            free_slot_count, head_stride, plan_tokens, cache_stride,
            prepare_mode, write_host);
    }
}

}  // namespace AscendC::DsaLookupSimt
#endif
