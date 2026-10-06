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
constexpr uint32_t SCRATCH_WORDS = 256 + WARPS;
constexpr uint32_t QUERY_HALF = 1024;
constexpr uint32_t QUERY_WIDTH = 2048;
constexpr uint32_t LANES = QUERY_HALF / THREADS;
constexpr uint32_t INDEX_WIDTH = 131072;
constexpr uint32_t FREE_PER_ROW = 2048;
constexpr uint32_t FREE_PER_HALF = 1024;
constexpr uint32_t HEAD_SEGMENT = 16;
constexpr uint32_t PLAN_STORAGE = 16400;
constexpr uint32_t PLAN_BEGIN = 14336;
constexpr uint32_t PLAN_CONTROL = 16384;
constexpr uint32_t PLAN_MISS_DESCRIPTOR = 14304;
constexpr int16_t PLAN_MISS_READY = 0x5A4E;
constexpr uint32_t PLAN_MISS_RANKS = 8192;
constexpr int16_t PLAN_COMPACT_READY = 0x5A50;
constexpr uint32_t PLAN_STATUS = 2064;
constexpr int32_t INVALID = -1;
constexpr int16_t CURRENT_KV_DESCRIPTOR_MARKER = 0x5A57;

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
    int32_t position, uint32_t current_slot, bool write_host)
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint64_t membership_base = static_cast<uint64_t>(token) * PLAN_STORAGE;
    const uint64_t row_base = static_cast<uint64_t>(token) * QUERY_WIDTH + half * QUERY_HALF;
    // The two half blocks own disjoint body ranges. Half zero owns control,
    // prefix, status, table and length.
    for (uint32_t i = tid; i < QUERY_HALF; i += THREADS) {
        membership[membership_base + PLAN_BEGIN + half * QUERY_HALF + i] = 0;
        indices[row_base + i] = INVALID;
    }
    if (tid == 0) {
        membership[membership_base + PLAN_MISS_DESCRIPTOR + half * 16] = 0;
        membership[membership_base + PLAN_MISS_DESCRIPTOR + half * 16 + 1] = PLAN_MISS_READY;
        membership[membership_base + PLAN_MISS_DESCRIPTOR + half * 16 + 2] = PLAN_COMPACT_READY;
    }
    if (half != 0) {
        asc_syncthreads();
        return;
    }
    for (uint32_t i = tid; i < PLAN_MISS_DESCRIPTOR; i += THREADS) {
        // The other half publishes its own compact list independently.
        if (i >= PLAN_MISS_RANKS && i < PLAN_MISS_RANKS + QUERY_WIDTH) { continue; }
        membership[membership_base + i] = 0;
    }
    for (uint32_t i = tid; i < PLAN_STATUS; i += THREADS) {
        status[static_cast<uint64_t>(token) * PLAN_STATUS + i] = 0;
    }
    const uint32_t pages = cache_stride / 128;
    const int32_t physical_pool = pool >= 0 ? pool : 0;
    for (uint32_t i = tid; i < pages; i += THREADS) {
        table[static_cast<uint64_t>(token) * pages + i] =
            physical_pool * static_cast<int32_t>(pages) + static_cast<int32_t>(i);
    }
    if (tid == 0) {
        __gm__ int16_t* control = membership + membership_base + PLAN_CONTROL;
        control[0] = 0x5A4D;
        control[1] = 0x5A45;
        control[2] = QUERY_WIDTH;
        control[3] = PLAN_BEGIN;
        control[4] = physical_pool;
        control[5] = 0x5A44;
        control[6] = static_cast<int16_t>(cache_stride);
        for (uint32_t i = 7; i < 16; ++i) { control[i] = 0; }
        control[11] = static_cast<int16_t>(static_cast<uint32_t>(position) & 0xffffU);
        control[12] = static_cast<int16_t>(static_cast<uint32_t>(position) >> 16U);
        control[13] = static_cast<int16_t>(write_host && position >= 0);
        control[14] = static_cast<int16_t>(current_slot);
        control[15] = CURRENT_KV_DESCRIPTOR_MARKER;
        lengths[token] = static_cast<int32_t>(cache_stride);
    }
    asc_syncthreads();
}

__simt_callee__ inline void ProcessRow(
    __gm__ int32_t* index, __gm__ int32_t* reverse,
    __gm__ int32_t* free_slots, __gm__ int32_t* free_head,
    __gm__ int32_t* pool_indices, __gm__ int32_t* topk,
    __gm__ int32_t* modes, __gm__ int32_t* tail_starts,
    __gm__ int32_t* resident_tail_starts, __gm__ int32_t* plan_rows,
    __gm__ int32_t* resident_slots, __gm__ int32_t* miss_mask,
    __gm__ int32_t* attention_slots, __gm__ int16_t* membership,
    __gm__ int32_t* plan_indices, __gm__ int32_t* plan_table,
    __gm__ int32_t* plan_lengths, __gm__ int32_t* plan_status,
    __ubuf__ int32_t* totals,
    uint32_t row, uint32_t half, uint32_t pool_capacity,
    uint32_t rows_per_request, uint32_t slot_count,
    uint32_t free_slot_count, uint32_t head_stride,
    uint32_t plan_tokens, uint32_t cache_stride, uint32_t write_host)
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane_begin = half * QUERY_HALF + tid * LANES;
    const uint64_t row_base = static_cast<uint64_t>(row) * QUERY_WIDTH;
    const int32_t mode = modes[row];
    const int32_t pool = pool_indices[row];
    const int32_t plan_token = plan_tokens == 0 ? INVALID : plan_rows[row];
    const bool has_plan = plan_token >= 0 && static_cast<uint32_t>(plan_token) < plan_tokens;
    if (has_plan) {
        InitializePlan(membership, plan_indices, plan_table, plan_lengths,
                       plan_status, static_cast<uint32_t>(plan_token), pool,
                       half, cache_stride, tail_starts[row] + row % rows_per_request,
                       slot_count + row % rows_per_request,
                       write_host != 0U && mode == 2 && pool >= 0 && static_cast<uint32_t>(pool) < pool_capacity);
    }

    const bool sparse = mode == 2 && pool >= 0 &&
                        static_cast<uint32_t>(pool) < pool_capacity;
    int32_t query[LANES];
    int32_t observed[LANES];
    int32_t eligible[LANES];
    const int32_t sequence_tail = sparse ? tail_starts[row] : 0;
    const int32_t tail_offset = sparse ? resident_tail_starts[row] - sequence_tail : 0;
    const uint64_t index_base = static_cast<uint64_t>(pool >= 0 ? pool : 0) * INDEX_WIDTH;
    for (uint32_t j = 0; j < LANES; ++j) {
        const uint64_t offset = row_base + lane_begin + j;
        const int32_t token = topk[offset];
        query[j] = token;
        const bool history = sparse && token < sequence_tail;
        observed[j] = history && token >= 0 && static_cast<uint32_t>(token) < INDEX_WIDTH
                          ? index[index_base + static_cast<uint32_t>(token)] : INVALID;
        eligible[j] = history && token >= 0 && static_cast<uint32_t>(token) < INDEX_WIDTH &&
                              observed[j] == INVALID ? 1 : 0;
    }

    int32_t count = 0;
    for (uint32_t j = 0; j < LANES; ++j) { count += eligible[j]; }
    const int32_t prefix = ExclusiveScan(count, totals);
    const int32_t total = totals[WARPS - 1];
    const uint32_t row_in_request = row % rows_per_request;
    const uint64_t free_base = static_cast<uint64_t>(pool >= 0 ? pool : 0) * free_slot_count +
                               row_in_request * FREE_PER_ROW + half * FREE_PER_HALF;
    const uint64_t head_offset = static_cast<uint64_t>(pool >= 0 ? pool : 0) * head_stride +
                                 (row_in_request * 2 + half) * HEAD_SEGMENT;
    const int32_t head = sparse ? free_head[head_offset] : 0;
    const int32_t available = sparse && head >= 0 && head < static_cast<int32_t>(FREE_PER_HALF)
        ? static_cast<int32_t>(FREE_PER_HALF) - head : 0;
    const int32_t budget = total < available ? total : available;
    int32_t allocated[LANES];
    int32_t rank = prefix;
    for (uint32_t j = 0; j < LANES; ++j) {
        allocated[j] = 0;
        if (eligible[j]) {
            if (rank < budget) {
                const int32_t slot = free_slots[free_base + head + rank];
                reverse[static_cast<uint64_t>(pool) * slot_count +
                        static_cast<uint32_t>(slot)] = query[j];
                observed[j] = slot;
                allocated[j] = 1;
                if (has_plan) {
                    membership[static_cast<uint64_t>(plan_token) * PLAN_STORAGE + PLAN_MISS_RANKS +
                        half * QUERY_HALF + rank] = static_cast<int16_t>(tid * LANES + j);
                }
            }
            ++rank;
        }
    }

    for (uint32_t j = 0; j < LANES; ++j) {
        const uint32_t lane = lane_begin + j;
        const uint64_t offset = row_base + lane;
        const int32_t token = query[j];
        int32_t resident = 0, miss = 0, attention = INVALID;
        if (sparse) {
            resident = observed[j];
            miss = allocated[j];
            attention = token < sequence_tail ? resident : token + tail_offset;
        } else if (mode == 1) {
            attention = token;
        }
        resident_slots[offset] = resident;
        miss_mask[offset] = miss;
        attention_slots[offset] = attention;
        if (has_plan && (sparse || mode == 1)) {
            const uint64_t plan_offset = static_cast<uint64_t>(plan_token) * QUERY_WIDTH + lane;
            const int32_t encoded = token == INVALID ? 0 :
                                    (miss ? -(attention + 1) : attention + 1);
            membership[static_cast<uint64_t>(plan_token) * PLAN_STORAGE + PLAN_BEGIN + lane] =
                static_cast<int16_t>(encoded);
            plan_indices[plan_offset] = token == INVALID ? INVALID : attention;
        }
    }
    if (has_plan && tid == 0) {
        const uint64_t descriptor = static_cast<uint64_t>(plan_token) * PLAN_STORAGE + PLAN_MISS_DESCRIPTOR + half * 16;
        membership[descriptor] = sparse ? static_cast<int16_t>(budget) : 0;
        membership[descriptor + 1] = !sparse || budget == total ? PLAN_MISS_READY : 0;
    }
    if (sparse && budget > 0 && tid == 0) { free_head[head_offset] = head + budget; }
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
    __ubuf__ int32_t* scratch,
    uint32_t num_rows, uint32_t pool_capacity, uint32_t rows_per_request,
    uint32_t slot_count, uint32_t free_slot_count, uint32_t head_stride,
    uint32_t plan_tokens, uint32_t cache_stride, uint32_t write_host,
    uint32_t core_index, uint32_t core_count)
{
    const uint32_t half = core_index % 2;
    __ubuf__ int32_t* totals = scratch + 256;
    for (uint32_t row = core_index / 2; row < num_rows; row += core_count / 2) {
        ProcessRow(index, reverse, free_slots, free_head, pool_indices, topk,
                   modes, tail_starts, resident_tail_starts, plan_rows,
                   resident_slots, miss_mask, attention_slots, membership,
                   plan_indices, plan_table, plan_lengths, plan_status, totals,
                   row, half, pool_capacity, rows_per_request, slot_count,
                   free_slot_count, head_stride, plan_tokens, cache_stride, write_host);
        asc_syncthreads();
    }
}

}  // namespace AscendC::DsaLookupSimt
#endif
