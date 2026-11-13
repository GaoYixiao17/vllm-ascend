/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */
#ifndef DSA_LOOKUP_SIMT_H
#define DSA_LOOKUP_SIMT_H

#include "simt_api/common_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"

namespace AscendC::DsaLookupSimt {

constexpr uint32_t THREADS = 256;
constexpr uint32_t WARP_SIZE = 32;
constexpr uint32_t WARPS = THREADS / WARP_SIZE;
constexpr uint32_t QUERY_HALF = 1024;
constexpr uint32_t QUERY_WIDTH = 2048;
// 2 路（一个 block 吃满整条 half）与 4 路（两个 block 均分 half）的每线程 lane 数。
// **必须是编译期常量**：运行期长度的每线程数组会被赶进 UB 局部内存，
// 与 AIV 壳的 scratch 互踩（见 turbo_flatten_mtp_dsa_lookup_simt.h 同款注释）。
constexpr uint32_t LANES_2WAY = QUERY_HALF / THREADS;                       // 4
constexpr uint32_t LANES_4WAY = QUERY_HALF / THREADS / 2U;                  // 2
constexpr uint32_t TOTALS_OFFSET = 256;
constexpr uint32_t RECONCILE_SCRATCH_OFFSET = TOTALS_OFFSET + WARPS + 256;
constexpr uint32_t SCRATCH_WORDS = RECONCILE_SCRATCH_OFFSET + 4U * QUERY_HALF;
constexpr uint32_t FREE_PER_ROW = 2048;
constexpr uint32_t FREE_PER_HALF = 1024;
constexpr uint32_t HEAD_SEGMENT = 16;
// 4 路下每个 (row,half) 的 1024 条 free 由两个 block 分吃：sub0 用 [0,512)、
// sub1 用 [512,1024)。段头（16 int32 = 64B）也按 sub 分成两个 32B 子段，
// 各写自己的 4 字节游标（偏移 +0 / +8），CLOCK 游标（+6/+7）落在 sub0 的 32B 内，
// maintain 只在本核内读写，不需要 RMW。布局由 maintain 的 split 填段保证
// （RebuildFreeListHalf：低组槽号 < 8 对齐边界 B < 高组槽号）。
constexpr uint32_t FREE_HEAD_SUB_STRIDE = 8U;
constexpr uint32_t PREDICTION_START_OFFSET = 1U;
constexpr uint32_t RECONCILE_REQUIRED_OFFSET = 2U;
constexpr uint32_t PLAN_STORAGE = 16400;
constexpr uint32_t PLAN_BEGIN = 14336;
constexpr uint32_t PLAN_CONTROL = 16384;
constexpr uint32_t PLAN_MISS_DESCRIPTOR = 14304;
constexpr int16_t PLAN_MISS_READY = 0x5A4E;
constexpr int16_t PLAN_SHARED_PREFETCH_READY = 0x5A51;
constexpr uint32_t PLAN_STATUS = 2064;
constexpr int32_t INVALID = -1;
constexpr uint32_t LOOKUP_PHASE_SHIFT = 3U;
constexpr uint32_t LOOKUP_PHASE_MASK = 3U;
constexpr uint32_t LOOKUP_PHASE_NORMAL = 0U;
constexpr uint32_t LOOKUP_PHASE_PREDICT = 1U;
constexpr uint32_t LOOKUP_PHASE_RECONCILE = 2U;
constexpr uint32_t PENDING_TAG = 1U << 31U;
constexpr uint32_t REFERENCE_BIT = 1U << 30U;
constexpr uint32_t TOKEN_ID_MASK = REFERENCE_BIT - 1U;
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

// RESET_DESCRIPTOR=false 只用于 4 路 NORMAL：同一个 (row,half) 的两个 sub 是两个
// block，谁先谁后没有保证。descriptor 的 16B 复位若留在每个 block 的入口，就会出
// 「sub0 复位 → sub0 原子加 → sub1 复位（清零）」的竞态，故 4 路的复位统一挪到
// Prepare 阶段（末尾已有 grid SyncAll），这里只跳过复位，body/control/status/table
// 的初始化保留（两个 sub 写相同值，幂等）。
template <bool RESET_DESCRIPTOR = true>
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
    if (RESET_DESCRIPTOR && tid == 0) {
        membership[membership_base + plan_descriptor + half * 16] = 0;
        membership[membership_base + plan_descriptor + half * 16 + 1] = PLAN_MISS_READY;
        membership[membership_base + plan_descriptor + half * 16 + 2] = 0;
        membership[membership_base + plan_descriptor + half * 16 + 3] = 0;
        membership[membership_base + plan_descriptor + half * 16 + 4] = 0;
        // 2 路没有 Prepare 预载，descriptor 的 [5..15] 此前从未写过，会给
        // membership（at::empty）留下未初始化内容 —— 图模式 replay 下实测是脏值，
        // eager 只是碰巧为零。整块 16 字都要复位，产物才与 4 路/2 路可比特。
        for (uint32_t w = 5U; w < 16U; ++w) {
            membership[membership_base + plan_descriptor + half * 16 + w] = 0;
        }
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

// One block owns a flattened query half (2-way, LANES=4) or a half-sub
// (4-way, LANES=2). The forward index is read-only: repeated misses allocate
// different slots from disjoint free-list segments.
template <uint32_t LANES>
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
    __ubuf__ int32_t* scratch, uint32_t row, uint32_t half, uint32_t sub,
    uint32_t pool_capacity, uint32_t index_width,
    uint32_t rows_per_request, uint32_t slot_count,
    uint32_t free_slot_count, uint32_t head_stride,
    uint32_t plan_tokens, uint32_t cache_stride, uint32_t prepare_mode,
    uint32_t write_host, const __ubuf__ int32_t* prediction_observed = nullptr,
    __gm__ int16_t* leader_membership = nullptr)
{
    constexpr uint32_t QUERY_SUB = LANES * THREADS;                    // 1024 / 512
    constexpr uint32_t SUB_COUNT = QUERY_HALF / QUERY_SUB;             // 1 / 2
    constexpr uint32_t FREE_SLOT_SUB = FREE_PER_HALF / SUB_COUNT;      // 1024 / 512
    const bool compact = (prepare_mode & 4U) != 0U;
    const uint32_t lookup_phase = (prepare_mode >> LOOKUP_PHASE_SHIFT) & LOOKUP_PHASE_MASK;
    const uint32_t plan_storage = compact ? 2096U : PLAN_STORAGE;
    const uint32_t plan_begin = compact ? 32U : PLAN_BEGIN;
    const uint32_t plan_descriptor = compact ? 0U : PLAN_MISS_DESCRIPTOR;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t row_in_request = row % rows_per_request;
    const uint32_t lane_begin = half * QUERY_HALF + sub * QUERY_SUB + tid * LANES;
    const uint64_t row_base = static_cast<uint64_t>(row) * QUERY_WIDTH;
    const int32_t pool = pool_indices[row];
    const int32_t mode = modes[row];
    const bool sparse = mode == SPARSE_ROW_MODE && pool >= 0 &&
                        static_cast<uint32_t>(pool) < pool_capacity;
    const int32_t plan_token = plan_tokens == 0U ? INVALID : plan_rows[row];
    const bool has_plan = plan_token >= 0 && static_cast<uint32_t>(plan_token) < plan_tokens;
    const uint32_t tail_extra = cache_stride > slot_count ? cache_stride - slot_count : 0U;
    const uint32_t page_candidate = tail_extra / 3U;
    const uint32_t page_size = prepare_mode != 0U && tail_extra == 3U * page_candidate &&
        page_candidate >= rows_per_request && (page_candidate & (page_candidate - 1U)) == 0U ? page_candidate : 0U;
    const int32_t current_position = tail_starts[row] + static_cast<int32_t>(row_in_request);
    const uint32_t current_slot = page_size != 0U && current_position >= 0 ? slot_count +
        ((current_position / page_size) % 2U) * 2U * page_size + current_position % page_size :
        slot_count + row_in_request;
    if (has_plan) {
        InitializePlan<SUB_COUNT == 1U>(membership, plan_indices, plan_table, plan_lengths, plan_status,
            static_cast<uint32_t>(plan_token), pool, half, cache_stride,
            tail_starts[row] + static_cast<int32_t>(row_in_request),
            current_slot, write_host != 0U && sparse,
            !sparse && mode != DENSE_ROW_MODE, compact);
        if (leader_membership != nullptr) {
            InitializePlan<true>(leader_membership, plan_indices, plan_table, plan_lengths, plan_status,
                static_cast<uint32_t>(plan_token), pool, half, cache_stride,
                tail_starts[row] + static_cast<int32_t>(row_in_request),
                current_slot, write_host != 0U && sparse,
                !sparse && mode != DENSE_ROW_MODE, compact);
        }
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
                if (leader_membership != nullptr) {
                    leader_membership[static_cast<uint64_t>(plan_token) * plan_storage + plan_begin + lane_begin + j] =
                        static_cast<int16_t>(token == INVALID ? 0 : slot + 1);
                }
                if (!compact) { plan_indices[static_cast<uint64_t>(plan_token) * QUERY_WIDTH + lane_begin + j] = slot; }
            }
        }
        return;
    }
    const uint32_t extra = cache_stride > slot_count ? cache_stride - slot_count : 0U;
    const uint32_t candidate_page = extra / 3U;
    const uint32_t tail_page = prepare_mode != 0U && extra == 3U * candidate_page && candidate_page >= rows_per_request &&
        (candidate_page & (candidate_page - 1U)) == 0U ? candidate_page : 0U;
    const int32_t tail = tail_page != 0U ? resident_tail_starts[row] : tail_starts[row];
    const int32_t tail_offset = resident_tail_starts[row] - tail;
    const uint64_t index_base = static_cast<uint64_t>(pool) * index_width;
    const uint64_t reverse_base = static_cast<uint64_t>(pool) * slot_count;
    const uint64_t free_base = static_cast<uint64_t>(pool) * free_slot_count +
        row_in_request * FREE_PER_ROW + half * FREE_PER_HALF + sub * FREE_SLOT_SUB;
    const uint64_t head_offset = static_cast<uint64_t>(pool) * head_stride +
        (row_in_request * 2U + half) * HEAD_SEGMENT + sub * FREE_HEAD_SUB_STRIDE;
    int32_t query[LANES], observed[LANES], eligible[LANES];
    bool leader_ready[LANES];
    int32_t predicted_count = 0;
    int32_t count = 0;
    for (uint32_t j = 0; j < LANES; ++j) {
        const int32_t token = topk[row_base + lane_begin + j];
        query[j] = token;
        const bool history = token >= 0 && static_cast<uint32_t>(token) < index_width && token < tail;
        observed[j] = prediction_observed != nullptr
            ? prediction_observed[sub * QUERY_SUB + tid * LANES + j]
            : (history ? index[index_base + static_cast<uint32_t>(token)] : INVALID);
        const uint32_t observed_state = static_cast<uint32_t>(observed[j]);
        if (lookup_phase != LOOKUP_PHASE_NORMAL &&
            (observed_state & (PENDING_TAG | REFERENCE_BIT)) == PENDING_TAG) {
            const uint32_t pending_slot = observed_state & ~PENDING_TAG;
            const uint32_t reverse_state = static_cast<uint32_t>(
                reverse[reverse_base + pending_slot]);
            observed[j] = lookup_phase == LOOKUP_PHASE_RECONCILE &&
                (reverse_state & (PENDING_TAG | REFERENCE_BIT)) != REFERENCE_BIT
                    ? INVALID : static_cast<int32_t>(pending_slot);
        }
        leader_ready[j] = leader_membership != nullptr && has_plan && history && observed[j] >= 0 &&
            leader_membership[static_cast<uint64_t>(plan_token) * plan_storage + plan_begin + lane_begin + j] == observed[j] + 2;
        predicted_count += leader_ready[j] ? 1 : 0;
        eligible[j] = history && observed[j] == INVALID ? 1 : 0;
        count += eligible[j];
    }
    __ubuf__ int32_t* totals = scratch + TOTALS_OFFSET;
    const int32_t prefix = ExclusiveScan(count, totals);
    const int32_t total = totals[WARPS - 1U];
    const int32_t head = free_head[head_offset];
    const int32_t available = head >= 0 && head < static_cast<int32_t>(FREE_SLOT_SUB)
        ? static_cast<int32_t>(FREE_SLOT_SUB) - head : 0;
    const int32_t budget = total < available ? total : available;
    int32_t ordinal = prefix;
    for (uint32_t j = 0; j < LANES; ++j) {
        int32_t miss = 0;
        if (eligible[j] != 0) {
            if (ordinal < budget) {
                const int32_t slot = free_slots[free_base + static_cast<uint32_t>(head + ordinal)];
                reverse[reverse_base + static_cast<uint32_t>(slot)] =
                    lookup_phase == LOOKUP_PHASE_PREDICT
                        ? static_cast<int32_t>(PENDING_TAG | static_cast<uint32_t>(query[j]))
                        : query[j];
                if (lookup_phase == LOOKUP_PHASE_PREDICT) {
                    asc_atomic_min(
                        index + index_base + static_cast<uint32_t>(query[j]),
                        static_cast<int32_t>(PENDING_TAG | static_cast<uint32_t>(slot)));
                }
                if ((prepare_mode & 64U) != 0U && has_plan) {
                    // Reuse Lookup's existing prefix scan and canonical
                    // allocation decision. Each half/sub owns a disjoint span.
                    plan_indices[static_cast<uint64_t>(plan_token) * QUERY_WIDTH +
                        half * QUERY_HALF + sub * QUERY_SUB + ordinal] = lane_begin + j;
                }
                observed[j] = slot;
                miss = 1;
            }
            ++ordinal;
        }
        const int32_t slot = query[j] < tail ? observed[j] :
            (tail_page != 0U ? slot_count + ((query[j] / tail_page) % 2U) * 2U * tail_page + query[j] % tail_page :
             query[j] + tail_offset);
        const uint64_t off = row_base + lane_begin + j;
        resident_slots[off] = observed[j];
        if (!compact) { miss_mask[off] = miss; attention_slots[off] = slot; }
        if (has_plan) {
            int32_t encoded = slot + 1;
            if (miss != 0) encoded = -encoded;
            if (query[j] == INVALID) encoded = 0;
            if (leader_membership != nullptr) {
                leader_membership[static_cast<uint64_t>(plan_token) * plan_storage + plan_begin + lane_begin + j] =
                    static_cast<int16_t>(encoded);
                if (leader_ready[j]) { encoded = -encoded; }
            }
            membership[static_cast<uint64_t>(plan_token) * plan_storage + plan_begin + lane_begin + j] =
                static_cast<int16_t>(encoded);
            if (!compact) {
                plan_indices[static_cast<uint64_t>(plan_token) * QUERY_WIDTH + lane_begin + j] =
                    query[j] == INVALID ? INVALID : slot;
            }
        }
    }
    int32_t predicted_total = 0;
    if (leader_membership != nullptr) {
        ExclusiveScan(predicted_count, totals);
        predicted_total = totals[WARPS - 1U];
    }
    if (tid == 0) {
        if (lookup_phase == LOOKUP_PHASE_PREDICT && budget != 0 &&
            free_head[head_offset + PREDICTION_START_OFFSET] == 0) {
            free_head[head_offset + PREDICTION_START_OFFSET] = -head - 1;
        }
        free_head[head_offset] = head + budget;
        if (has_plan) {
            const uint64_t descriptor = static_cast<uint64_t>(plan_token) * plan_storage +
                plan_descriptor + half * 16U;
            if ((prepare_mode & 64U) != 0U) {
                // Independent aligned words avoid halfword RMW races between subs.
                auto* count_out = reinterpret_cast<__gm__ int32_t*>(
                    membership + descriptor + 8U + sub * 2U);
                count_out[0] = budget;
                if (sub == 0U) {
                    reinterpret_cast<__gm__ int32_t*>(membership + descriptor + 14U)[0] = QUERY_SUB;
                }
            }
            const bool safe = prepare_mode != 0U && head >= 0 &&
                head <= static_cast<int32_t>(FREE_SLOT_SUB) && budget == total;
            if (leader_membership != nullptr) {
                leader_membership[descriptor] = static_cast<int16_t>(budget);
                leader_membership[descriptor + 1U] = safe ? PLAN_MISS_READY : 0;
                leader_membership[descriptor + 2U] = 0;
                leader_membership[descriptor + 3U] = 0;
                leader_membership[descriptor + 4U] = PLAN_SHARED_PREFETCH_READY;
            }
            if constexpr (SUB_COUNT == 1U) {
                membership[descriptor] = static_cast<int16_t>(budget + predicted_total);
                membership[descriptor + 1U] = safe ? PLAN_MISS_READY : 0;
                membership[descriptor + 2U] = 0;
                membership[descriptor + 3U] = 0;
                membership[descriptor + 4U] = PLAN_SHARED_PREFETCH_READY;
            } else {
                // 4 路：descriptor 的前 4 字节当成一个 int32（低 16 = 计数、
                // 高 16 = 状态）。复位已由 Prepare 完成（它末尾有 grid SyncAll，
                // 且此时全部 block 常驻）。
                //
                // 计数与状态必须放进**同一次**原子加：若计数走原子加、状态走普通
                // 写，后者的字节可能正好落在前者 RMW 的读-写窗口里被丢弃（两个 sub
                // 是并发 block），不安全 sub 的清零就白写了，C8 的 allHits 会误判。
                //   计数：+budget（<=512，两 sub 相加 <=1024，不进位到高 16 位）
                //   状态：安全加 0；不安全加 -READY，把高 16 位 READY 变成 0
                //         （两 sub 都不安全时再减一次变负，仍 != READY）。
                // 低 16 位与高 16 位各自独立，结果与先后顺序无关，READY 只降不升。
                int32_t delta = budget;
                if (!safe) {
                    delta -= static_cast<int32_t>(
                        static_cast<uint32_t>(PLAN_MISS_READY) << 16);
                }
                if (delta != 0) {
                    asc_atomic_add(reinterpret_cast<__gm__ int32_t*>(
                        membership + descriptor), delta);
                }
                membership[descriptor + 2U] = 0;
                membership[descriptor + 3U] = 0;
                membership[descriptor + 4U] = PLAN_SHARED_PREFETCH_READY;
            }
        }
    }
}

__simt_callee__ inline bool IsPendingIndex(int32_t value) {
    return (static_cast<uint32_t>(value) & (PENDING_TAG | REFERENCE_BIT)) == PENDING_TAG;
}

__simt_callee__ inline bool IsPendingReverse(int32_t value) {
    return (static_cast<uint32_t>(value) & (PENDING_TAG | REFERENCE_BIT)) == PENDING_TAG;
}

__simt_callee__ inline uint32_t DecodePendingIndex(int32_t value) {
    return static_cast<uint32_t>(value) & ~PENDING_TAG;
}

__simt_callee__ inline int32_t ReverseToken(int32_t value) {
    return static_cast<int32_t>(static_cast<uint32_t>(value) & TOKEN_ID_MASK);
}

// A request owner references exact pending hits, then promotes or releases
// only prediction allocations. UB scratch keeps compaction from overwriting
// unread free-list entries. Ordinary flattened Lookup does not use this scratch.
__simt_callee__ inline void ReconcileRequest(
    __gm__ int32_t* index, __gm__ int32_t* reverse,
    __gm__ int32_t* free_slots, __gm__ int32_t* free_head,
    __gm__ int32_t* pool_indices, __gm__ int32_t* topk,
    __gm__ int32_t* modes, __gm__ int32_t* tail_starts,
    uint32_t first_row, uint32_t row_count, uint32_t pool_capacity,
    uint32_t index_width, uint32_t rows_per_request, uint32_t slot_count,
    uint32_t free_slot_count, uint32_t head_stride,
    __ubuf__ int32_t* available_slots, __ubuf__ int32_t* totals,
    __gm__ int32_t* plan_rows,
    __gm__ int16_t* leader_membership)
{
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    bool active[4] = {false};
    uint32_t required[4][2] = {{0U}};
    uint32_t available[2] = {0U, 0U};
    uint32_t total_required[2] = {0U, 0U};
    int32_t pool = INVALID;
    for (uint32_t q = 0U; q < row_count; ++q) {
        const uint32_t row = first_row + q;
        const int32_t row_pool = pool_indices[row];
        if (modes[row] != SPARSE_ROW_MODE || row_pool < 0 ||
            static_cast<uint32_t>(row_pool) >= pool_capacity) { continue; }
        if (pool == INVALID) { pool = row_pool; }
        if (pool != row_pool) { continue; }
        active[q] = true;
    }
    if (pool == INVALID) { return; }

    bool pending = false;
    for (uint32_t segment = 0U; segment < rows_per_request * 2U; ++segment) {
        pending |= free_head[static_cast<uint64_t>(pool) * head_stride +
            segment * HEAD_SEGMENT + PREDICTION_START_OFFSET] < 0;
    }
    if (!pending) { return; }

    const uint64_t index_base = static_cast<uint64_t>(pool) * index_width;
    const uint64_t reverse_base = static_cast<uint64_t>(pool) * slot_count;
    const uint32_t physical_half = slot_count / 2U;
    for (uint32_t q = 0U; q < row_count; ++q) {
        if (!active[q]) { continue; }
        const uint32_t row = first_row + q;
        const int32_t tail = tail_starts[row];
        const uint64_t query_base = static_cast<uint64_t>(row) * QUERY_WIDTH;
        uint32_t local_required[2] = {0U, 0U};
        // Probe disjoint ranks in parallel. Duplicate canonical tokens mark
        // the same referenced value; atomic publication preserves that state.
        for (uint32_t i = tid; i < QUERY_WIDTH; i += THREADS) {
            const int32_t token = topk[query_base + i];
            if (token < 0 || token >= tail ||
                static_cast<uint32_t>(token) >= index_width) { continue; }
            int32_t mapped = index[index_base + static_cast<uint32_t>(token)];
            if (IsPendingIndex(mapped)) {
                const uint32_t slot = DecodePendingIndex(mapped);
                const int32_t plan_token = plan_rows[row];
                if (slot < slot_count && plan_token >= 0) {
                    leader_membership[static_cast<uint64_t>(plan_token) * 2096U + 32U + i] =
                        static_cast<int16_t>(slot + 2U);
                }
                if (slot < slot_count &&
                    slot / physical_half == i / QUERY_HALF) {
                    asc_atomic_exch(reverse + reverse_base + slot,
                        static_cast<int32_t>(REFERENCE_BIT | static_cast<uint32_t>(token)));
                    mapped = static_cast<int32_t>(slot);
                } else {
                    mapped = INVALID;
                }
            }
            if (mapped == INVALID) { ++local_required[i / QUERY_HALF]; }
        }
        for (uint32_t half = 0U; half < 2U; ++half) {
            ExclusiveScan(static_cast<int32_t>(local_required[half]), totals);
            required[q][half] = static_cast<uint32_t>(totals[WARPS - 1U]);
            asc_syncthreads();
        }
    }
    asc_threadfence();
    asc_syncthreads();
    // Only capacity redistribution needs a request owner. Every probe and
    // reference publication above is complete before reclamation starts.
    if (tid != 0U) { return; }

    bool fits = true;
    for (uint32_t q = 0U; q < row_count; ++q) {
        if (!active[q]) { continue; }
        for (uint32_t half = 0U; half < 2U; ++half) {
            const uint64_t head_offset = static_cast<uint64_t>(pool) * head_stride +
                (((first_row + q) % rows_per_request) * 2U + half) * HEAD_SEGMENT;
            const int32_t head = free_head[head_offset];
            free_head[head_offset + RECONCILE_REQUIRED_OFFSET] = static_cast<int32_t>(required[q][half]);
            fits &= head >= 0 && head <= static_cast<int32_t>(FREE_PER_HALF) &&
                required[q][half] <= FREE_PER_HALF - static_cast<uint32_t>(head);
        }
    }
    if (fits) { return; }

    for (uint32_t half = 0U; half < 2U; ++half) {
        for (uint32_t q = 0U; q < row_count; ++q) {
            const uint32_t row_in_request = (first_row + q) % rows_per_request;
            const uint64_t segment = static_cast<uint64_t>(pool) * free_slot_count +
                row_in_request * FREE_PER_ROW + half * FREE_PER_HALF;
            const uint64_t head_offset = static_cast<uint64_t>(pool) * head_stride +
                (row_in_request * 2U + half) * HEAD_SEGMENT;
            const int32_t head = free_head[head_offset];
            if (head < 0 || head > static_cast<int32_t>(FREE_PER_HALF)) { continue; }
            const int32_t encoded_start = free_head[head_offset + PREDICTION_START_OFFSET];
            const uint32_t start = encoded_start < 0
                ? static_cast<uint32_t>(-encoded_start - 1) : static_cast<uint32_t>(head);
            for (uint32_t i = start; i < static_cast<uint32_t>(head); ++i) {
                const int32_t slot = free_slots[segment + i];
                if (slot < 0 || static_cast<uint32_t>(slot) >= slot_count) { continue; }
                const int32_t state = reverse[reverse_base + static_cast<uint32_t>(slot)];
                if (state == INVALID) {
                    // Preparation can invalidate a pending tail reservation.
                    available_slots[available[half]++] = slot;
                    continue;
                }
                const int32_t token = ReverseToken(state);
                if ((static_cast<uint32_t>(state) & (PENDING_TAG | REFERENCE_BIT)) == REFERENCE_BIT) {
                    const int32_t current = index[index_base + static_cast<uint32_t>(token)];
                    if (IsPendingIndex(current) && DecodePendingIndex(current) == static_cast<uint32_t>(slot)) {
                        index[index_base + static_cast<uint32_t>(token)] = slot;
                    }
                    continue;
                }
                if (!IsPendingReverse(state)) { continue; }
                const int32_t current = index[index_base + static_cast<uint32_t>(token)];
                if (IsPendingIndex(current) && DecodePendingIndex(current) == static_cast<uint32_t>(slot)) {
                    index[index_base + static_cast<uint32_t>(token)] = INVALID;
                }
                reverse[reverse_base + static_cast<uint32_t>(slot)] = INVALID;
                available_slots[available[half]++] = slot;
            }
            for (uint32_t i = static_cast<uint32_t>(head); i < FREE_PER_HALF; ++i) {
                available_slots[available[half]++] = free_slots[segment + i];
            }
            free_head[head_offset + PREDICTION_START_OFFSET] = 0;
            free_head[head_offset + RECONCILE_REQUIRED_OFFSET] = 0;
            free_head[head_offset] = static_cast<int32_t>(FREE_PER_HALF);
            if (active[q]) { total_required[half] += required[q][half]; }
        }
        uint32_t extra = available[half] > total_required[half]
            ? available[half] - total_required[half] : 0U;
        uint32_t cursor = 0U;
        for (uint32_t q = 0U; q < row_count; ++q) {
            if (!active[q]) { continue; }
            const uint32_t room = FREE_PER_HALF - required[q][half];
            const uint32_t row_extra = extra < room ? extra : room;
            const uint32_t capacity = required[q][half] + row_extra;
            extra -= row_extra;
            const uint32_t head = FREE_PER_HALF - capacity;
            const uint32_t row_in_request = (first_row + q) % rows_per_request;
            const uint64_t segment = static_cast<uint64_t>(pool) * free_slot_count +
                row_in_request * FREE_PER_ROW + half * FREE_PER_HALF;
            for (uint32_t i = 0U; i < capacity; ++i) {
                free_slots[segment + head + i] = available_slots[cursor++];
            }
            free_head[static_cast<uint64_t>(pool) * head_stride +
                (row_in_request * 2U + half) * HEAD_SEGMENT] = static_cast<int32_t>(head);
        }
    }
}

__simt_vf__ __launch_bounds__(THREADS) inline void Reconcile(
    __gm__ int32_t* index, __gm__ int32_t* reverse,
    __gm__ int32_t* free_slots, __gm__ int32_t* free_head,
    __gm__ int32_t* pool_indices, __gm__ int32_t* topk,
    __gm__ int32_t* modes, __gm__ int32_t* tail_starts,
    uint32_t num_rows, uint32_t pool_capacity, uint32_t index_width,
    uint32_t rows_per_request, uint32_t slot_count,
    uint32_t free_slot_count, uint32_t head_stride,
    __ubuf__ int32_t* scratch, __gm__ int32_t* plan_rows,
    __gm__ int16_t* leader_membership, uint32_t core_index, uint32_t core_count)
{
    const uint32_t groups = num_rows / rows_per_request;
    for (uint32_t group = core_index; group < groups; group += core_count) {
        ReconcileRequest(index, reverse, free_slots, free_head, pool_indices,
            topk, modes, tail_starts, group * rows_per_request,
            rows_per_request, pool_capacity, index_width, rows_per_request,
            slot_count, free_slot_count, head_stride,
            scratch + RECONCILE_SCRATCH_OFFSET, scratch + TOTALS_OFFSET,
            plan_rows, leader_membership);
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
    uint32_t write_host, __gm__ int16_t* leader_membership,
    uint32_t sub_count, uint32_t core_index, uint32_t core_count)
{
    if (((prepare_mode >> LOOKUP_PHASE_SHIFT) & LOOKUP_PHASE_MASK) ==
        LOOKUP_PHASE_PREDICT) {
        // 4 路只在 NORMAL 下启用（host tiling 保证），PREDICT 恒 2 路：
        // 预测要逐 request 快照（本函数下面的分支），且快照数量按整 half 计。
        // Match A3's request-local snapshot: every row probes a half before
        // any row publishes that half's pending entries. Half one then sees
        // half zero's canonical reservations. A flattened job loop can split
        // Q3 requests across iterations and otherwise observe its own writes.
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        __ubuf__ int32_t* observed = scratch + RECONCILE_SCRATCH_OFFSET;
        for (uint32_t group = core_index; group < num_rows / rows_per_request;
             group += core_count) {
            for (uint32_t half = 0U; half < 2U; ++half) {
                for (uint32_t q = 0U; q < rows_per_request; ++q) {
                    const uint32_t row = group * rows_per_request + q;
                    const int32_t pool = pool_indices[row];
                    const bool active = modes[row] == SPARSE_ROW_MODE &&
                        pool >= 0 && static_cast<uint32_t>(pool) < pool_capacity;
                    const uint64_t base = static_cast<uint64_t>(row) * QUERY_WIDTH +
                        half * QUERY_HALF;
                    for (uint32_t i = tid; i < QUERY_HALF; i += THREADS) {
                        const int32_t token = topk[base + i];
                        const bool history = active && token >= 0 &&
                            token < tail_starts[row] &&
                            static_cast<uint32_t>(token) < index_width;
                        observed[q * QUERY_HALF + i] = history
                            ? index[static_cast<uint64_t>(pool) * index_width +
                                    static_cast<uint32_t>(token)] : INVALID;
                    }
                }
                asc_syncthreads();
                for (uint32_t q = 0U; q < rows_per_request; ++q) {
                    ProcessSegment<LANES_2WAY>(index, reverse, free_slots, free_head,
                        pool_indices, topk, modes, tail_starts,
                        resident_tail_starts, plan_rows, resident_slots,
                        miss_mask, attention_slots, membership, plan_indices,
                        plan_table, plan_lengths, plan_status, scratch,
                        group * rows_per_request + q, half, 0U, pool_capacity,
                        index_width, rows_per_request, slot_count,
                        free_slot_count, head_stride, plan_tokens, cache_stride,
                        prepare_mode, write_host, observed + q * QUERY_HALF);
                    asc_threadfence_block();
                    asc_syncthreads();
                }
            }
        }
        return;
    }
    // NORMAL：2 路时一个 block 吃一条 half；4 路时 (row,half) 的两个 sub 各一个
    // block，free 段与段头子段互不相交（见 FREE_HEAD_SUB_STRIDE 的注释）。
    const uint32_t core_split = sub_count * 2U;
    for (uint32_t job = core_index; job < num_rows * core_split; job += core_count) {
        const uint32_t row = job / core_split;
        const uint32_t half = (job % core_split) / sub_count;
        const uint32_t sub = job % sub_count;
        // LANES 必须是编译期参数（每线程数组进寄存器），运行期的 sub_count
        // 在这里选一个编译期实例。sub_count 对整个 launch 一致。
        if (sub_count == 1U) {
            ProcessSegment<LANES_2WAY>(index, reverse, free_slots, free_head, pool_indices, topk,
                modes, tail_starts, resident_tail_starts, plan_rows, resident_slots,
                miss_mask, attention_slots, membership, plan_indices, plan_table,
                plan_lengths, plan_status, scratch, row, half, 0U,
                pool_capacity, index_width, rows_per_request, slot_count,
                free_slot_count, head_stride, plan_tokens, cache_stride,
                prepare_mode, write_host, nullptr, leader_membership);
        } else {
            ProcessSegment<LANES_4WAY>(index, reverse, free_slots, free_head, pool_indices, topk,
                modes, tail_starts, resident_tail_starts, plan_rows, resident_slots,
                miss_mask, attention_slots, membership, plan_indices, plan_table,
                plan_lengths, plan_status, scratch, row, half, sub,
                pool_capacity, index_width, rows_per_request, slot_count,
                free_slot_count, head_stride, plan_tokens, cache_stride,
                prepare_mode, write_host, nullptr, leader_membership);
        }
    }
}

}  // namespace AscendC::DsaLookupSimt
#endif
