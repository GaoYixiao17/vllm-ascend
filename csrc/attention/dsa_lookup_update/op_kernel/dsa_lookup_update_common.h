/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#ifndef DSA_LOOKUP_UPDATE_COMMON_H
#define DSA_LOOKUP_UPDATE_COMMON_H

#include <cstdint>

constexpr uint32_t DSA_LOOKUP_UPDATE_SIMT_THREADS = 256U;
constexpr uint32_t DSA_LOOKUP_UPDATE_SLOT_COUNT = 10U * 1024U;
constexpr uint32_t DSA_LOOKUP_UPDATE_FREE_SLOT_COUNT = 2U * 1024U;
constexpr uint32_t DSA_LOOKUP_UPDATE_RESIDENT_SLOT_COUNT =
    DSA_LOOKUP_UPDATE_SLOT_COUNT - DSA_LOOKUP_UPDATE_FREE_SLOT_COUNT;
constexpr uint32_t DSA_LOOKUP_UPDATE_QUERY_WIDTH = 2U * 1024U;
constexpr uint32_t DSA_LOOKUP_UPDATE_FREE_HEAD_STRIDE = 16U;
constexpr uint32_t DSA_LOOKUP_UPDATE_WARP_SIZE = 32U;
constexpr uint32_t DSA_LOOKUP_UPDATE_WARP_COUNT =
    DSA_LOOKUP_UPDATE_SIMT_THREADS / DSA_LOOKUP_UPDATE_WARP_SIZE;
constexpr uint32_t DSA_LOOKUP_UPDATE_PROTECTED_WORDS =
    DSA_LOOKUP_UPDATE_SLOT_COUNT / 32U;
// Request scalars, including the persistent free count and refill totals.
constexpr uint32_t DSA_LOOKUP_UPDATE_SHARED_SCALARS = 13U;
constexpr uint32_t DSA_LOOKUP_UPDATE_UB_SCRATCH_WORDS =
    DSA_LOOKUP_UPDATE_PROTECTED_WORDS +
    DSA_LOOKUP_UPDATE_WARP_COUNT +
    DSA_LOOKUP_UPDATE_SHARED_SCALARS;
constexpr int32_t DSA_LOOKUP_UPDATE_NOT_FOUND = -1;
constexpr int32_t DSA_LOOKUP_UPDATE_FREE_LISTED = -2;
constexpr int32_t DSA_LOOKUP_UPDATE_FALLBACK_SLOT =
    static_cast<int32_t>(DSA_LOOKUP_UPDATE_SLOT_COUNT);

static_assert(
    DSA_LOOKUP_UPDATE_QUERY_WIDTH % DSA_LOOKUP_UPDATE_SIMT_THREADS == 0U,
    "query work must divide evenly across SIMT threads");
static_assert(
    DSA_LOOKUP_UPDATE_SLOT_COUNT % DSA_LOOKUP_UPDATE_SIMT_THREADS == 0U,
    "slot scan must divide evenly across SIMT threads");
static_assert(
    DSA_LOOKUP_UPDATE_SIMT_THREADS % DSA_LOOKUP_UPDATE_WARP_SIZE == 0U,
    "SIMT thread count must contain complete warps");

constexpr uint32_t DSA_PLAN_MISS_DESCRIPTOR = 14304U;
constexpr int16_t DSA_PLAN_MISS_READY = 0x5A4E;
constexpr uint32_t DSA_PLAN_MISS_RANKS = 8192U;
constexpr int16_t DSA_PLAN_COMPACT_READY = 0x5A50;

constexpr int16_t CURRENT_KV_DESCRIPTOR_MARKER = 0x5A57;

struct DsaLookupUpdateTilingData {
    uint32_t reqNum;
    uint32_t poolCapacity;
    uint32_t queryNum;
    // Runtime index width: the KV token space (index table stride), passed by
    // tiling instead of a compile-time 128K constant so the op supports KV
    // sequence lengths beyond 128K (e.g. 1024K) without kernel recompiles.
    uint32_t indexCapacity;
    // Hot Cache layout constants, derived in host tiling from the block_size
    // attr and the built-in RESIDENT/REPLACEABLE slot counts (identical to the
    // framework's HotCacheLayout).  See design_and_test.md §2.1.
    int32_t isMtp;
    int32_t replaceableBase;
    int32_t tailBase;
    int32_t fallbackSlot;
    int32_t blockSize;
    uint32_t preparePlan;
    uint32_t metadataFlags;
    uint32_t hostPages;
    uint32_t writeHost;
};

#if defined(__CCE_AICORE__)
#if (__CCE_AICORE__ == 310)
#define DSA_PLAN_INLINE __simt_callee__ inline
#else
#define DSA_PLAN_INLINE __aicore__ inline
#endif

DSA_PLAN_INLINE int32_t DsaPlanInteger(__gm__ int32_t* data, uint32_t offset, bool wide)
{
    return wide ? static_cast<int32_t>(reinterpret_cast<__gm__ int64_t*>(data)[offset]) : data[offset];
}

DSA_PLAN_INLINE void DsaPreparePlanRequest(
    __gm__ int32_t* request_ids, __gm__ int32_t* cumulative,
    __gm__ int32_t* lengths, __gm__ int32_t* mapping,
    __gm__ int32_t* scratch, __gm__ int32_t* query_info,
    uint32_t request, uint32_t worker, uint32_t workers,
    const DsaLookupUpdateTilingData& tiling)
{
    const int32_t begin = request == 0U ? 0 : DsaPlanInteger(cumulative, request - 1U, tiling.metadataFlags & 2U);
    const int32_t end = DsaPlanInteger(cumulative, request, tiling.metadataFlags & 2U);
    const int32_t length = DsaPlanInteger(lengths, request, tiling.metadataFlags & 4U);
    const int32_t request_id = DsaPlanInteger(request_ids, request, tiling.metadataFlags & 1U);
    int32_t pool = request_id - 1;
    for (uint32_t other = 0; other < tiling.reqNum; ++other) {
        if (other != request && DsaPlanInteger(request_ids, other, tiling.metadataFlags & 1U) - 1 == pool) {
            pool = -1;
            break;
        }
    }
    // Validate device metadata before deriving row addresses or mutating a pool.
    // The persistent 10K layout supports at most four verification queries.
    constexpr int32_t MAX_QUERY_ROWS = 4;
    if (begin < 0 || end < begin || end > static_cast<int32_t>(tiling.queryNum) ||
        end - begin > MAX_QUERY_ROWS ||
        (request_id > 0 && (length < end - begin || length > static_cast<int32_t>(tiling.indexCapacity)))) {
#if (__CCE_AICORE__ == 310)
        // Match the CANN 9.1 SIMT trap; builtin trap lowers to unsupported abort.
        *((volatile uint8_t __gm__*)-1) = 0;
#else
        AscendC::Trap();
#endif
        return;
    }
    const int32_t prefix = length - (end - begin);
    const int32_t page = tiling.blockSize;
    // Keep the preceding page local until its confirmed block writeback has
    // completed. At a query boundary the two pages cover the whole query span.
    const int32_t lastPage = length > 0 ? (length - 1) / page : 0;
    const int32_t tail = (lastPage > 0 ? lastPage - 1 : 0) * page;
    const int32_t stride = tiling.tailBase + 3 * page;
    if (worker == 0U) {
        scratch[0] = pool;
        scratch[32] = begin;
        scratch[33] = end;
        scratch[64] = prefix;
        scratch[96] = tail;
    }
    if (begin < 0 || end < begin || end > static_cast<int32_t>(tiling.queryNum)) return;
    for (int32_t query = begin + static_cast<int32_t>(worker); query < end; query += workers) {
        const int32_t source = DsaPlanInteger(mapping, query, tiling.metadataFlags & 8U);
        // ID zero is the framework's empty-request sentinel, including Graph
        // warmup. It must emit an empty plan without mutating a real pool.
        const bool active = request_id != 0 && source == static_cast<int32_t>(request);
        const int32_t position = active ? prefix + query - begin : -1;
        const int32_t valid_pool = active ? pool : -1;
        const bool valid_slot = active && pool >= 0 && pool < static_cast<int32_t>(tiling.poolCapacity) && position >= 0;
        query_info[query] = position;
        query_info[tiling.queryNum + query] = valid_pool;
        query_info[2U * tiling.queryNum + query] = valid_slot ?
            pool * stride + tiling.tailBase + ((position / page) % 2) * 2 * page + position % page :
            tiling.tailBase + page;
        query_info[3U * tiling.queryNum + query] = prefix > 0 ? prefix : 0;
        query_info[4U * tiling.queryNum + query] = active ? position + 1 : 0;
        query_info[5U * tiling.queryNum + query] = active ? pool + 1 : 0;
        query_info[6U * tiling.queryNum + query] = query + 1;
        query_info[7U * tiling.queryNum + query] = active ? source : -1;
    }
}

DSA_PLAN_INLINE void DsaEmitPlanTables(
    __gm__ int32_t* host_table, __gm__ int32_t* query_table, __gm__ int32_t* query_info,
    __gm__ int32_t* query_host_table, uint32_t query, uint32_t active_queries,
    uint32_t worker, uint32_t workers, const DsaLookupUpdateTilingData& tiling)
{
    const uint32_t pages = (tiling.tailBase + 3 * tiling.blockSize) / tiling.blockSize;
    const int32_t pool = query >= active_queries ? -1 : query_info[tiling.queryNum + query];
    const int32_t safe_pool = pool >= 0 && pool < static_cast<int32_t>(tiling.poolCapacity) ? pool : 0;
    for (uint32_t page = worker; page < pages; page += workers)
        query_table[static_cast<uint64_t>(query) * pages + page] = safe_pool * pages + page;
    const int32_t source = query >= active_queries ? -1 : query_info[7U * tiling.queryNum + query];
    for (uint32_t page = worker; page < tiling.hostPages; page += workers)
        query_host_table[static_cast<uint64_t>(query) * tiling.hostPages + page] =
            source >= 0 && source < static_cast<int32_t>(tiling.reqNum) ?
            host_table[static_cast<uint64_t>(source) * tiling.hostPages + page] : 0;
}

DSA_PLAN_INLINE uint32_t DsaEmitPlanQuery(
    __gm__ int32_t* queries, __gm__ int32_t* mapped, __gm__ int32_t* misses,
    __gm__ int32_t* heads, __gm__ int32_t* host_table,
    __gm__ int16_t* membership, __gm__ int32_t* attention_topk,
    __gm__ int32_t* query_table, __gm__ int32_t* query_info,
    __gm__ int32_t* query_host_table,
    uint32_t query, uint32_t active_queries, bool cold,
    uint32_t worker, uint32_t workers,
    const DsaLookupUpdateTilingData& tiling, bool emit_tables = true)
{
    constexpr uint32_t width = DSA_LOOKUP_UPDATE_QUERY_WIDTH;
    constexpr uint32_t storage = 16400U;
    constexpr uint32_t control = 16384U;
    const int32_t stride = tiling.tailBase + 3 * tiling.blockSize;
    const uint32_t pages = stride / tiling.blockSize;
    const bool padding = query >= active_queries || query_info[7U * tiling.queryNum + query] < 0;
    if (padding && worker == 0U) {
        query_info[query] = -1;
        query_info[tiling.queryNum + query] = -1;
        query_info[2U * tiling.queryNum + query] = tiling.tailBase + tiling.blockSize;
        query_info[3U * tiling.queryNum + query] = 0;
        query_info[4U * tiling.queryNum + query] = 0;
        query_info[5U * tiling.queryNum + query] = 0;
        query_info[6U * tiling.queryNum + query] = query + 1;
        query_info[7U * tiling.queryNum + query] = -1;
    }
    const int32_t pool = padding ? -1 : query_info[tiling.queryNum + query];
    const bool valid_pool = pool >= 0 && pool < static_cast<int32_t>(tiling.poolCapacity);
    const int32_t safe_pool = valid_pool ? pool : 0;
    const uint64_t base = static_cast<uint64_t>(query) * width;
    const uint64_t membership_base = static_cast<uint64_t>(query) * storage;
    // Two 12-bit fields avoid per-rank indexed updates to Scalar arrays.
    constexpr uint32_t COUNT_BITS = 12U;
    constexpr uint32_t COUNT_MASK = (1U << COUNT_BITS) - 1U;
    uint32_t counts = 0U, flags = 0U;
    for (uint32_t rank = worker; rank < width; rank += workers) {
        const int32_t token = queries[base + rank];
        int32_t slot = padding ? -1 : mapped[base + rank];
        int32_t miss = padding ? 0 : misses[base + rank];
        if (cold && slot >= tiling.tailBase && slot != tiling.fallbackSlot &&
            token >= 0 && token < query_info[3U * tiling.queryNum + query]) miss = 1;
        mapped[base + rank] = slot;
        misses[base + rank] = miss;
        attention_topk[base + rank] = slot >= 0 ? token : -1;
        const int32_t encoded = token < 0 || slot < 0 || slot == tiling.fallbackSlot ? 0 :
            (miss != 0 ? -slot - 1 : slot + 1);
        membership[membership_base + control - width + rank] = static_cast<int16_t>(encoded);
        if (workers == 1U) {
            if (encoded < 0) {
                const uint32_t half = rank / (width / 2U);
                const uint32_t count = (counts >> (half * COUNT_BITS)) & COUNT_MASK;
                membership[membership_base + DSA_PLAN_MISS_RANKS + half * (width / 2U) + count] =
                    static_cast<int16_t>(rank % (width / 2U));
                counts += 1U << (half * COUNT_BITS);
            }
        } else {
            const uint32_t lane = rank / workers;
            flags |= static_cast<uint32_t>(encoded < 0) << lane;
            flags |= static_cast<uint32_t>(!padding && token >= 0 &&
                (slot < 0 || slot == tiling.fallbackSlot)) << (lane + 16U);
        }
    }
    if (workers == 1U) {
        for (uint32_t half = 0; half < 2U; ++half) {
            membership[membership_base + DSA_PLAN_MISS_DESCRIPTOR + half * 16U] = static_cast<int16_t>((counts >> (half * COUNT_BITS)) & COUNT_MASK);
            membership[membership_base + DSA_PLAN_MISS_DESCRIPTOR + half * 16U + 1U] = DSA_PLAN_MISS_READY;
            membership[membership_base + DSA_PLAN_MISS_DESCRIPTOR + half * 16U + 2U] = DSA_PLAN_COMPACT_READY;
        }
    }
    if (emit_tables)
        DsaEmitPlanTables(host_table, query_table, query_info, query_host_table,
                          query, active_queries, worker, workers, tiling);
    if (worker == 0U) {
        int32_t fallback = 0;
        for (uint32_t rank = 0; workers == 1U && rank < width; ++rank) {
            const int32_t slot = padding ? -1 : mapped[base + rank];
            if (!padding && queries[base + rank] >= 0 && (slot < 0 || slot == tiling.fallbackSlot)) ++fallback;
        }
        const uint32_t position = padding ? 0U : static_cast<uint32_t>(query_info[query]);
        const bool write_host = !padding && valid_pool && query_info[query] >= 0 && tiling.writeHost != 0U;
        const int16_t controls[16] = {
            0x5A4D, 0x5A45, 2048, 14336, static_cast<int16_t>(safe_pool), 0x5A44,
            static_cast<int16_t>(stride), 0, static_cast<int16_t>(fallback),
            static_cast<int16_t>(padding ? 0 : (valid_pool ? heads[pool * 16] : 1)),
            0x5A46, static_cast<int16_t>(position & 0xffffU), static_cast<int16_t>(position >> 16U),
            static_cast<int16_t>(write_host),
            static_cast<int16_t>(padding ? 0 : query_info[2U * tiling.queryNum + query] - safe_pool * stride),
            CURRENT_KV_DESCRIPTOR_MARKER};
        for (uint32_t item = 0; item < 16U; ++item) membership[membership_base + control + item] = controls[item];
    }
    return flags;
}

#undef DSA_PLAN_INLINE
#endif

#endif  // DSA_LOOKUP_UPDATE_COMMON_H
