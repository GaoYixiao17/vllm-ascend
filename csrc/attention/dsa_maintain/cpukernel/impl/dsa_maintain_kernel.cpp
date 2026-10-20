#include "dsa_maintain_kernel.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

#include "cpu_kernel_utils.h"
#include "cpu_tensor.h"
#include "cpu_types.h"
#include "cust_op/cust_cpu_utils.h"
#include "log.h"
#include "status.h"

#define DSA_MAINTAIN "DsaMaintain"

namespace {
constexpr uint32_t TOKEN_POSITION_TO_RESIDENT_SLOT_INPUT = 0U;
constexpr uint32_t RESIDENT_SLOT_TO_TOKEN_POSITION_INPUT = 1U;
constexpr uint32_t FREE_RESIDENT_SLOTS_INPUT = 2U;
constexpr uint32_t FREE_LIST_STATE_INPUT = 3U;
constexpr uint32_t REQUEST_POOL_INDICES_INPUT = 4U;
constexpr uint32_t RESIDENT_SLOTS_INPUT = 5U;
constexpr uint32_t REQUEST_MODES_INPUT = 6U;
constexpr uint32_t TOKEN_POSITION_TO_RESIDENT_SLOT_OUTPUT = 0U;
constexpr uint32_t RESIDENT_SLOT_TO_TOKEN_POSITION_OUTPUT = 1U;
constexpr uint32_t FREE_RESIDENT_SLOTS_OUTPUT = 2U;
constexpr uint32_t FREE_LIST_STATE_OUTPUT = 3U;

// 几何随 mtp 变化（slot_count / free_slot_count / free_head_stride / rows_per_request /
// slot_half* / protected_word_count），由 Compute 从输入张量 NumElements + mtp 属性派生，
// 打包进 MaintainGeometry 传入各 phase。resident 每 half（4096）与每行 free（2048）是固定不变量。
constexpr uint32_t RESIDENT_SLOT_HALF = 4U * 1024U;
constexpr uint32_t QUERY_COUNT = 2U * 1024U;
constexpr int32_t SPARSE_ROW_MODE = 2;
// Mode 3 is only for immutable External Plan consumers. Metadata may be
// evicted from a current slot, but its KV payload must not be overwritten
// until all readers finish. Mode 2 retains the original hard protection.
constexpr int32_t METADATA_ONLY_ROW_MODE = 3;

bool IsSparseRow(int32_t mode)
{
    return mode == SPARSE_ROW_MODE || mode == METADATA_ONLY_ROW_MODE;
}
constexpr uint32_t FREE_HEAD_SEG_STRIDE = 16U;  // 每段 head 独占一个 64B cache line（16 int32）
constexpr uint32_t PREDICTION_START_OFFSET = 1U;
constexpr uint32_t CLOCK_CURSOR_BASE = 6U;      // CLOCK 游标：head[6+half]（maintain 专用，lookup 不写）
constexpr uint32_t PROTECTED_WORD_BITS = 64U;
constexpr uint32_t CACHE_LINE_BYTES = 64U;
constexpr uint32_t INDEX_CACHE_LINE_ELEMENTS =
    CACHE_LINE_BYTES / sizeof(int32_t);
constexpr uint32_t INDEX_TILE_ELEMENTS = 16U * 1024U;
constexpr uint32_t MAX_INDEX_ELEMENTS = 1024U * 1024U;
constexpr uint32_t REFERENCE_BIT = 1U << 30U;
constexpr uint32_t PENDING_TAG = 1U << 31U;
constexpr uint32_t TOKEN_ID_MASK = REFERENCE_BIT - 1U;
constexpr int32_t NOT_FOUND = -1;

// 运行时几何（随 mtp 派生），在各 phase 之间传递。
struct MaintainGeometry {
    uint32_t index_width;
    uint32_t index_cache_word_count;
    uint32_t slot_count;
    uint32_t free_slot_count;
    uint32_t rows_per_request;
    uint32_t free_slot_per_row;
    uint32_t free_slot_half;
    uint32_t free_head_stride;
    uint32_t slot_half0_end;
    uint32_t slot_half1_start;
    uint32_t slot_half1_size;
    uint32_t protected_word_count;
};

enum MaintainInvariantCode : uint32_t {
    MAINTAIN_OK = 0U,
    INVALID_TENSOR_SHAPE = 1001U,
    INVALID_POOL_ENTRY = 1101U,
    INVALID_FREE_HEAD = 1102U,
    PROTECTED_SLOT_OUT_OF_RANGE = 1103U,
    PROTECTED_SLOT_UNMAPPED = 1104U,
    VICTIM_TOKEN_OUT_OF_RANGE = 1105U,
    NO_UNPROTECTED_VICTIM = 1106U,
    PROTECTED_SLOT_FORWARD_MISMATCH = 1107U,
    VICTIM_SLOT_FORWARD_MISMATCH = 1108U,
    DUPLICATE_ACTIVE_POOL_ENTRY = 1109U,
    NO_UNPROTECTED_VICTIM_HALF0 = 1110U,
    NO_UNPROTECTED_VICTIM_HALF1 = 1111U,
    INVALID_FREE_SLOT = 1112U,
    MAPPED_FREE_SLOT = 1113U,
    DUPLICATE_FREE_SLOT = 1114U,
    INSUFFICIENT_EMPTY_SLOT = 1115U,
    RESIDENT_COUNT_MISMATCH = 1116U,
    MIXED_PROTECTION_MODES = 1117U,
    NO_CPU_WORKER = 1201U,
    PARALLEL_FOR_FAILED = 1202U,
};

const char* InvariantName(uint32_t invariant_code)
{
    switch (invariant_code) {
        case MAINTAIN_OK:
            return "MAINTAIN_OK";
        case INVALID_TENSOR_SHAPE:
            return "INVALID_TENSOR_SHAPE";
        case INVALID_POOL_ENTRY:
            return "INVALID_POOL_ENTRY";
        case INVALID_FREE_HEAD:
            return "INVALID_FREE_HEAD";
        case PROTECTED_SLOT_OUT_OF_RANGE:
            return "PROTECTED_SLOT_OUT_OF_RANGE";
        case PROTECTED_SLOT_UNMAPPED:
            return "PROTECTED_SLOT_UNMAPPED";
        case VICTIM_TOKEN_OUT_OF_RANGE:
            return "VICTIM_TOKEN_OUT_OF_RANGE";
        case NO_UNPROTECTED_VICTIM:
            return "NO_UNPROTECTED_VICTIM";
        case PROTECTED_SLOT_FORWARD_MISMATCH:
            return "PROTECTED_SLOT_FORWARD_MISMATCH";
        case VICTIM_SLOT_FORWARD_MISMATCH:
            return "VICTIM_SLOT_FORWARD_MISMATCH";
        case DUPLICATE_ACTIVE_POOL_ENTRY:
            return "DUPLICATE_ACTIVE_POOL_ENTRY";
        case NO_UNPROTECTED_VICTIM_HALF0:
            return "NO_UNPROTECTED_VICTIM_HALF0";
        case NO_UNPROTECTED_VICTIM_HALF1:
            return "NO_UNPROTECTED_VICTIM_HALF1";
        case INVALID_FREE_SLOT:
            return "INVALID_FREE_SLOT";
        case MAPPED_FREE_SLOT:
            return "MAPPED_FREE_SLOT";
        case DUPLICATE_FREE_SLOT:
            return "DUPLICATE_FREE_SLOT";
        case INSUFFICIENT_EMPTY_SLOT:
            return "INSUFFICIENT_EMPTY_SLOT";
        case RESIDENT_COUNT_MISMATCH:
            return "RESIDENT_COUNT_MISMATCH";
        case MIXED_PROTECTION_MODES:
            return "MIXED_PROTECTION_MODES";
        case NO_CPU_WORKER:
            return "NO_CPU_WORKER";
        case PARALLEL_FOR_FAILED:
            return "PARALLEL_FOR_FAILED";
        default:
            return "UNKNOWN_INVARIANT";
    }
}

bool IsReferenced(int32_t slot_state)
{
    return (static_cast<uint32_t>(slot_state) & REFERENCE_BIT) != 0U;
}

bool IsPending(int32_t value)
{
    return (static_cast<uint32_t>(value) & (PENDING_TAG | REFERENCE_BIT)) == PENDING_TAG;
}

int32_t PendingValue(int32_t value)
{
    return static_cast<int32_t>(static_cast<uint32_t>(value) & ~PENDING_TAG);
}

int32_t SetReferenced(int32_t slot_state)
{
    return static_cast<int32_t>(
        static_cast<uint32_t>(slot_state) | REFERENCE_BIT);
}

int32_t ClearReferenced(int32_t slot_state)
{
    return static_cast<int32_t>(
        static_cast<uint32_t>(slot_state) & TOKEN_ID_MASK);
}

void ClearProtectedSlots(uint64_t* protected_slots, uint32_t protected_word_count)
{
    for (uint32_t i = 0; i < protected_word_count; ++i) {
        protected_slots[i] = 0ULL;
    }
}

void MarkProtectedSlot(uint64_t* protected_slots, uint32_t slot)
{
    const uint64_t mask = 1ULL << (slot % PROTECTED_WORD_BITS);
    uint64_t& word = protected_slots[slot / PROTECTED_WORD_BITS];
    word |= mask;
}

bool IsProtectedSlot(const uint64_t* protected_slots, uint32_t slot)
{
    return (protected_slots[slot / PROTECTED_WORD_BITS] &
            (1ULL << (slot % PROTECTED_WORD_BITS))) != 0ULL;
}

void ClearModifiedIndexLines(uint64_t* modified_lines, uint32_t word_count)
{
    for (uint32_t i = 0; i < word_count; ++i) {
        modified_lines[i] = 0ULL;
    }
}

void MarkModifiedIndexLine(uint64_t* modified_lines, uint32_t token_id)
{
    const uint32_t line = token_id / INDEX_CACHE_LINE_ELEMENTS;
    modified_lines[line / PROTECTED_WORD_BITS] |=
        1ULL << (line % PROTECTED_WORD_BITS);
}

void CopyState(const int32_t* source, int32_t* destination, uint64_t element_count)
{
    if (source != destination) {
        std::memcpy(destination, source, element_count * sizeof(int32_t));
    }
}

static inline void FlushDataCacheNoSync(const void* addr, size_t size)
{
    const char* ptr = static_cast<const char*>(addr);
    const char* end = ptr + size;
    for (; ptr < end; ptr += 64U) {
        __asm__ volatile("dc civac, %0" :: "r"(ptr) : "memory");
    }
}

static inline void DataCacheSyncBarrier()
{
    __asm__ volatile("dsb sy" ::: "memory");
}

void FlushModifiedTokenPositionToResidentSlotLines(int32_t* token_position_to_resident_slot,
                             const uint64_t* modified_lines,
                             uint32_t word_count)
{
    for (uint32_t word_id = 0; word_id < word_count;
         ++word_id) {
        uint64_t word = modified_lines[word_id];
        while (word != 0ULL) {
            const uint32_t bit =
                static_cast<uint32_t>(__builtin_ctzll(word));
            const uint32_t line =
                word_id * PROTECTED_WORD_BITS + bit;
            FlushDataCacheNoSync(
                token_position_to_resident_slot + line * INDEX_CACHE_LINE_ELEMENTS,
                CACHE_LINE_BYTES);
            word &= word - 1ULL;
        }
    }
}

// Commit the pending forward index and protect the canonical copy while the
// query row is in cache. Duplicate misses remain orphaned for free-list reuse.
uint32_t CommitAndProtectRow(int32_t* token_position_to_resident_slot,
                             int32_t* resident_slot_to_token_position,
                             const int32_t* resident_slots,
                             uint64_t* modified_index_lines,
                             uint64_t* protected_slots,
                             uint32_t pool_entry,
                             uint32_t req_id,
                             const MaintainGeometry& geo,
                             bool pending_predictions)
{
    int32_t* req_token_position_to_resident_slot =
        token_position_to_resident_slot + static_cast<uint64_t>(pool_entry) * geo.index_width;
    int32_t* req_slot_to_index =
        resident_slot_to_token_position + pool_entry * geo.slot_count;
    const int32_t* req_last_query_slots =
        resident_slots + req_id * QUERY_COUNT;

    for (uint32_t i = 0; i < QUERY_COUNT; ++i) {
        const int32_t slot_value = req_last_query_slots[i];
        if (slot_value == NOT_FOUND) {
            continue;
        }
        if (slot_value < 0 || static_cast<uint32_t>(slot_value) >= geo.slot_count) {
            KERNEL_LOG_ERROR(
                "DsaMaintain invariant failed: "
                "invariant_code=%u invariant_name=%s "
                "req_id=%u pool_entry=%u query_offset=%u slot=%d",
                PROTECTED_SLOT_OUT_OF_RANGE,
                InvariantName(PROTECTED_SLOT_OUT_OF_RANGE),
                req_id, pool_entry, i, slot_value);
            return PROTECTED_SLOT_OUT_OF_RANGE;
        }
        const uint32_t slot = static_cast<uint32_t>(slot_value);
        const int32_t slot_state = req_slot_to_index[slot];
        if (slot_state == NOT_FOUND) {
            continue;
        }
        const int32_t token_id = ClearReferenced(slot_state);
        if (token_id < 0 || static_cast<uint32_t>(token_id) >= geo.index_width) {
            return VICTIM_TOKEN_OUT_OF_RANGE;
        }
        const int32_t cur = req_token_position_to_resident_slot[static_cast<uint32_t>(token_id)];
        const bool replace_unused_prediction = pending_predictions && IsPending(cur) &&
            PendingValue(cur) >= 0 && static_cast<uint32_t>(PendingValue(cur)) < geo.slot_count &&
            IsPending(req_slot_to_index[static_cast<uint32_t>(PendingValue(cur))]);
        if (cur == NOT_FOUND || (pending_predictions && IsPending(cur) && PendingValue(cur) == slot_value) ||
            replace_unused_prediction) {
            req_token_position_to_resident_slot[static_cast<uint32_t>(token_id)] = static_cast<int32_t>(slot);
            MarkModifiedIndexLine(modified_index_lines,
                                  static_cast<uint32_t>(token_id));
        } else if (cur != static_cast<int32_t>(slot)) {
            // 孤儿：同一 token 跨 MTP 行重复 miss，本 slot 冗余，回收成空洞
            req_slot_to_index[slot] = NOT_FOUND;
            continue;
        }
        MarkProtectedSlot(protected_slots, slot);
        req_slot_to_index[slot] = SetReferenced(slot_state);
    }
    return MAINTAIN_OK;
}

uint32_t ClockEvictHalf(int32_t* token_position_to_resident_slot,
                        int32_t* resident_slot_to_token_position,
                        int32_t* free_list_state,
                        uint64_t* modified_index_lines,
                        const uint64_t* protected_slots,
                        bool metadata_only,
                        uint32_t pool_entry,
                        uint32_t half,
                        uint32_t req_id,
                        const MaintainGeometry& geo,
                        bool pending_predictions)
{
    const uint32_t slot_range_start = half == 0U ? 0U : geo.slot_half1_start;
    const uint32_t slot_range_size = half == 0U ? geo.slot_half0_end : geo.slot_half1_size;
    const uint32_t slot_range_end = slot_range_start + slot_range_size;
    const uint32_t fail_code =
        (half == 0U) ? NO_UNPROTECTED_VICTIM_HALF0 : NO_UNPROTECTED_VICTIM_HALF1;

    uint32_t resident_count = 0U;
    for (uint32_t slot = slot_range_start; slot < slot_range_end; ++slot) {
        const int32_t state = resident_slot_to_token_position[slot];
        if (pending_predictions && IsPending(state)) {
            // Exact pending hits have been committed and marked referenced.
            // Everything still pending belongs to an unused prediction.
            const uint32_t token = static_cast<uint32_t>(PendingValue(state));
            if (token >= geo.index_width) { return VICTIM_TOKEN_OUT_OF_RANGE; }
            const int32_t forward = token_position_to_resident_slot[token];
            if (IsPending(forward) && PendingValue(forward) == static_cast<int32_t>(slot)) {
                token_position_to_resident_slot[token] = NOT_FOUND;
                MarkModifiedIndexLine(modified_index_lines, token);
            }
            resident_slot_to_token_position[slot] = NOT_FOUND;
            continue;
        }
        if (resident_slot_to_token_position[slot] != NOT_FOUND) {
            ++resident_count;
        }
    }
    if (resident_count <= RESIDENT_SLOT_HALF) {
        return MAINTAIN_OK;
    }
    const uint32_t eviction_count = resident_count - RESIDENT_SLOT_HALF;

    uint32_t slot = slot_range_start +
        static_cast<uint32_t>(free_list_state[CLOCK_CURSOR_BASE + half]) %
            slot_range_size;
    uint32_t evicted = 0U;
    bool allow_current_eviction = false;
    while (evicted < eviction_count) {
        bool released = false;
        for (uint32_t scanned = 0; scanned < 2U * slot_range_size; ++scanned) {
            const int32_t slot_state = resident_slot_to_token_position[slot];
            if (slot_state != NOT_FOUND &&
                (!IsProtectedSlot(protected_slots, slot) || allow_current_eviction)) {
                if (IsReferenced(slot_state)) {
                    resident_slot_to_token_position[slot] =
                        ClearReferenced(slot_state);
                } else {
                    const int32_t token_id = ClearReferenced(slot_state);
                    if (token_id < 0 ||
                        static_cast<uint32_t>(token_id) >= geo.index_width) {
                        return VICTIM_TOKEN_OUT_OF_RANGE;
                    }
                    if (token_position_to_resident_slot[static_cast<uint32_t>(token_id)] !=
                        static_cast<int32_t>(slot)) {
                        KERNEL_LOG_ERROR(
                            "DsaMaintain invariant failed: "
                            "invariant_code=%u invariant_name=%s "
                            "req_id=%u pool_entry=%u half=%u slot=%u token=%d "
                            "forward_slot=%d",
                            VICTIM_SLOT_FORWARD_MISMATCH,
                            InvariantName(VICTIM_SLOT_FORWARD_MISMATCH),
                            req_id, pool_entry, half, slot, token_id,
                            token_position_to_resident_slot[static_cast<uint32_t>(token_id)]);
                        return VICTIM_SLOT_FORWARD_MISMATCH;
                    }
                    token_position_to_resident_slot[static_cast<uint32_t>(token_id)] = NOT_FOUND;
                    MarkModifiedIndexLine(
                        modified_index_lines,
                        static_cast<uint32_t>(token_id));
                    resident_slot_to_token_position[slot] = NOT_FOUND;
                    ++evicted;
                    released = true;
                }
            }
            ++slot;
            if (slot == slot_range_end) {
                slot = slot_range_start;
            }
            if (released) {
                break;
            }
        }
        if (!released) {
            if (metadata_only && !allow_current_eviction) {
                // Preserve current hits whenever possible. A skewed MTP union
                // can exceed one half's resident budget; only mode-3 slots
                // may lose metadata in this fallback. Payloads stay in place.
                allow_current_eviction = true;
                continue;
            }
            KERNEL_LOG_ERROR(
                "DsaMaintain invariant failed: "
                "invariant_code=%u invariant_name=%s "
                "req_id=%u pool_entry=%u half=%u range=[%u, %u)",
                fail_code,
                InvariantName(fail_code),
                req_id,
                pool_entry,
                half,
                slot_range_start,
                slot_range_end);
            return fail_code;
        }
    }

    free_list_state[CLOCK_CURSOR_BASE + half] =
        static_cast<int32_t>(slot - slot_range_start);
    return MAINTAIN_OK;
}

uint32_t RebuildFreeListHalf(int32_t* resident_slot_to_token_position,
                             int32_t* free_resident_slots,
                             int32_t* free_list_state,
                             uint32_t half,
                             const MaintainGeometry& geo)
{
    const uint32_t slot_range_start = half == 0U ? 0U : geo.slot_half1_start;
    const uint32_t slot_range_size = half == 0U ? geo.slot_half0_end : geo.slot_half1_size;
    const uint32_t slot_range_end = slot_range_start + slot_range_size;

    // 把该 half 内的空洞（NOT_FOUND）按升序写回 Q 个 free 段（每段 1024），
    // 并复位每段 head=0。段分配：hole 0..1023 → row0，1024..2047 → row1，...
    const uint32_t holes_per_half = geo.free_slot_half * geo.rows_per_request;
    uint32_t hole_count = 0U;
    for (uint32_t slot = slot_range_start; slot < slot_range_end; ++slot) {
        if (resident_slot_to_token_position[slot] == NOT_FOUND) {
            const uint32_t row = hole_count / geo.free_slot_half;
            const uint32_t idx = hole_count % geo.free_slot_half;
            free_resident_slots[row * geo.free_slot_per_row + half * geo.free_slot_half + idx] =
                static_cast<int32_t>(slot);
            ++hole_count;
            if (hole_count >= holes_per_half) {
                break;
            }
        }
    }
    if (hole_count < holes_per_half) {
        return INSUFFICIENT_EMPTY_SLOT;
    }
    for (uint32_t row = 0U; row < geo.rows_per_request; ++row) {
        const uint32_t head = (row * 2U + half) * FREE_HEAD_SEG_STRIDE;
        free_list_state[head] = 0;
        free_list_state[head + 1U] = 0;
        free_list_state[head + 2U] = 0;
    }
    return MAINTAIN_OK;
}

uint32_t MaintainOneRequest(int32_t* token_position_to_resident_slot,
                            int32_t* resident_slot_to_token_position,
                            int32_t* free_resident_slots,
                            int32_t* free_list_state,
                            const int32_t* request_pool_indices,
                            const int32_t* resident_slots,
                            const int32_t* request_modes,
                            uint32_t pool_capacity,
                            uint32_t num_requests,
                            uint32_t req_id,
                            uint32_t eviction_seed,
                            const MaintainGeometry& geo)
{
    if (!IsSparseRow(request_modes[req_id])) {
        return MAINTAIN_OK;
    }
    const int32_t pool_entry_value = request_pool_indices[req_id];
    if (pool_entry_value < 0 ||
        static_cast<uint32_t>(pool_entry_value) >= pool_capacity) {
        KERNEL_LOG_ERROR(
            "DsaMaintain invariant failed: "
            "invariant_code=%u invariant_name=%s "
            "req_id=%u pool_entry=%d pool_capacity=%u",
            INVALID_POOL_ENTRY,
            InvariantName(INVALID_POOL_ENTRY),
            req_id,
            pool_entry_value,
            pool_capacity);
        return INVALID_POOL_ENTRY;
    }
    const uint32_t pool_entry = static_cast<uint32_t>(pool_entry_value);
    int32_t* req_token_position_to_resident_slot =
        token_position_to_resident_slot + static_cast<uint64_t>(pool_entry) * geo.index_width;
    int32_t* req_slot_to_index = resident_slot_to_token_position + pool_entry * geo.slot_count;
    int32_t* req_free_slots = free_resident_slots + pool_entry * geo.free_slot_count;
    int32_t* req_free_head = free_list_state + pool_entry * geo.free_head_stride;

    FlushDataCacheNoSync(req_free_head, geo.free_head_stride * sizeof(int32_t));
    DataCacheSyncBarrier();

    {
        std::vector<uint64_t> modified_index_lines(geo.index_cache_word_count);
        std::vector<uint64_t> protected_slots(geo.protected_word_count);
        bool has_metadata_only_rows = false;
        bool pending_predictions = false;
        for (uint32_t segment = 0U; segment < geo.rows_per_request * 2U; ++segment) {
            pending_predictions |= req_free_head[segment * FREE_HEAD_SEG_STRIDE + PREDICTION_START_OFFSET] < 0;
        }
        ClearModifiedIndexLines(modified_index_lines.data(), geo.index_cache_word_count);
        ClearProtectedSlots(protected_slots.data(), geo.protected_word_count);

        // Phase 0 + 1：处理该 pool 的所有行（3 行共享），孤儿回收 + 保护
        for (uint32_t r = 0U; r < num_requests; ++r) {
            if (!IsSparseRow(request_modes[r])) {
                continue;
            }
            if (static_cast<uint32_t>(request_pool_indices[r]) != pool_entry) {
                continue;
            }
            has_metadata_only_rows |= request_modes[r] == METADATA_ONLY_ROW_MODE;
            const int32_t* row_query_slots = resident_slots + r * QUERY_COUNT;
            FlushDataCacheNoSync(row_query_slots, QUERY_COUNT * sizeof(int32_t));
            DataCacheSyncBarrier();

            // Commit index entries and protect canonical slots in one scan.
            const uint32_t status = CommitAndProtectRow(
                token_position_to_resident_slot,
                resident_slot_to_token_position,
                resident_slots,
                modified_index_lines.data(),
                protected_slots.data(),
                pool_entry,
                r,
                geo,
                pending_predictions);
            if (status != MAINTAIN_OK) {
                return status;
            }
        }

        // Phase 2 + 3：每 half CLOCK 淘汰 + 重建 free-list（2Q 段）
        for (uint32_t half = 0U; half < 2U; ++half) {
            uint32_t status = ClockEvictHalf(
                req_token_position_to_resident_slot,
                req_slot_to_index,
                req_free_head,
                modified_index_lines.data(),
                protected_slots.data(),
                has_metadata_only_rows,
                pool_entry,
                half,
                req_id,
                geo,
                pending_predictions);
            if (status != MAINTAIN_OK) {
                return status;
            }
            status = RebuildFreeListHalf(
                req_slot_to_index,
                req_free_slots,
                req_free_head,
                half,
                geo);
            if (status != MAINTAIN_OK) {
                return status;
            }
        }

        FlushModifiedTokenPositionToResidentSlotLines(
            req_token_position_to_resident_slot,
            modified_index_lines.data(),
            geo.index_cache_word_count);
        DataCacheSyncBarrier();
    }

    (void)eviction_seed;
    std::atomic_thread_fence(std::memory_order_release);
    FlushDataCacheNoSync(req_slot_to_index, geo.slot_count * sizeof(int32_t));
    FlushDataCacheNoSync(req_free_slots, geo.free_slot_count * sizeof(int32_t));
    FlushDataCacheNoSync(req_free_head, geo.free_head_stride * sizeof(int32_t));
    DataCacheSyncBarrier();
    return MAINTAIN_OK;
}

uint32_t MaintainEviction(aicpu::CpuKernelContext& ctx,
                          int32_t* token_position_to_resident_slot,
                          int32_t* resident_slot_to_token_position,
                          int32_t* free_resident_slots,
                          int32_t* free_list_state,
                          const int32_t* request_pool_indices,
                          const int32_t* resident_slots,
                          const int32_t* request_modes,
                          uint32_t pool_capacity,
                          uint32_t num_requests,
                          uint32_t eviction_seed,
                          const MaintainGeometry& geo)
{
    std::vector<int32_t> pool_modes(pool_capacity, 0);
    for (uint32_t req_id = 0; req_id < num_requests; ++req_id) {
        if (!IsSparseRow(request_modes[req_id])) {
            continue;
        }
        const int32_t pool_entry = request_pool_indices[req_id];
        if (pool_entry < 0 ||
            static_cast<uint32_t>(pool_entry) >= pool_capacity) {
            KERNEL_LOG_ERROR(
                "DsaMaintain invariant failed: "
                "invariant_code=%u invariant_name=%s "
                "req_id=%u pool_entry=%d pool_capacity=%u",
                INVALID_POOL_ENTRY,
                InvariantName(INVALID_POOL_ENTRY),
                req_id,
                pool_entry,
                pool_capacity);
            return INVALID_POOL_ENTRY;
        }
        // A pool has one consumer contract. Mixing soft and hard protection
        // would make duplicate-miss canonicalization depend on row ordering.
        if (pool_modes[pool_entry] != 0 &&
            pool_modes[pool_entry] != request_modes[req_id]) {
            KERNEL_LOG_ERROR("DsaMaintain pool %d mixes protection modes", pool_entry);
            return MIXED_PROTECTION_MODES;
        }
        pool_modes[pool_entry] = request_modes[req_id];
    }

    if (num_requests == 1U) {
        return MaintainOneRequest(token_position_to_resident_slot,
                                  resident_slot_to_token_position,
                                  free_resident_slots,
                                  free_list_state,
                                  request_pool_indices,
                                  resident_slots,
                                  request_modes,
                                  pool_capacity,
                                  num_requests,
                                  0U,
                                  eviction_seed,
                                  geo);
    }

    std::atomic<uint32_t> first_invariant_code(MAINTAIN_OK);
    const uint32_t worker_num = std::min(
        num_requests, aicpu::CpuKernelUtils::GetCPUNum(ctx));
    if (worker_num == 0U) {
        return NO_CPU_WORKER;
    }
    const int64_t per_unit_size =
        static_cast<int64_t>((num_requests + worker_num - 1U) / worker_num);
    const uint32_t parallel_status = aicpu::CpuKernelUtils::ParallelFor(
        ctx,
        static_cast<int64_t>(num_requests),
        per_unit_size,
        [=, &first_invariant_code](int64_t start, int64_t end) {
            for (int64_t req_id = start; req_id < end; ++req_id) {
                const uint32_t request_id =
                    static_cast<uint32_t>(req_id);
                if (!IsSparseRow(request_modes[request_id])) {
                    continue;
                }
                const int32_t pool_entry =
                    request_pool_indices[request_id];
                bool is_first_owner = true;
                for (uint32_t prior = 0; prior < request_id; ++prior) {
                    if (IsSparseRow(request_modes[prior]) &&
                        request_pool_indices[prior] == pool_entry) {
                        is_first_owner = false;
                        break;
                    }
                }
                if (!is_first_owner) {
                    continue;
                }
                const uint32_t invariant_code = MaintainOneRequest(
                    token_position_to_resident_slot,
                    resident_slot_to_token_position,
                    free_resident_slots,
                    free_list_state,
                    request_pool_indices,
                    resident_slots,
                    request_modes,
                    pool_capacity,
                    num_requests,
                    request_id,
                    eviction_seed,
                    geo);
                if (invariant_code != MAINTAIN_OK) {
                    uint32_t expected = MAINTAIN_OK;
                    first_invariant_code.compare_exchange_strong(
                        expected,
                        invariant_code,
                        std::memory_order_relaxed);
                }
            }
        });
    if (parallel_status != 0U) {
        return PARALLEL_FOR_FAILED;
    }
    return first_invariant_code.load(std::memory_order_relaxed);
}

}  // namespace

namespace aicpu {
uint32_t DsaMaintainCpuKernel::Compute(CpuKernelContext& ctx)
{
    const uint32_t num_requests =
        static_cast<uint32_t>(ctx.GetAttr("num_requests")->GetInt());
    const uint32_t eviction_seed =
        static_cast<uint32_t>(ctx.GetAttr("eviction_seed")->GetInt());
    const uint32_t mtp =
        static_cast<uint32_t>(ctx.GetAttr("mtp")->GetInt());

    const auto* token_position_to_resident_slot_input =
        reinterpret_cast<const int32_t*>(ctx.Input(TOKEN_POSITION_TO_RESIDENT_SLOT_INPUT)->GetData());
    const auto* resident_slot_to_token_position_input = reinterpret_cast<const int32_t*>(
        ctx.Input(RESIDENT_SLOT_TO_TOKEN_POSITION_INPUT)->GetData());
    const auto* free_resident_slots_input = reinterpret_cast<const int32_t*>(
        ctx.Input(FREE_RESIDENT_SLOTS_INPUT)->GetData());
    const auto* free_list_state_input = reinterpret_cast<const int32_t*>(
        ctx.Input(FREE_LIST_STATE_INPUT)->GetData());
    const auto* request_pool_indices = reinterpret_cast<const int32_t*>(
        ctx.Input(REQUEST_POOL_INDICES_INPUT)->GetData());
    const auto* resident_slots = reinterpret_cast<const int32_t*>(
        ctx.Input(RESIDENT_SLOTS_INPUT)->GetData());
    const auto* request_modes = reinterpret_cast<const int32_t*>(
        ctx.Input(REQUEST_MODES_INPUT)->GetData());

    auto* token_position_to_resident_slot =
        reinterpret_cast<int32_t*>(ctx.Output(TOKEN_POSITION_TO_RESIDENT_SLOT_OUTPUT)->GetData());
    auto* resident_slot_to_token_position = reinterpret_cast<int32_t*>(
        ctx.Output(RESIDENT_SLOT_TO_TOKEN_POSITION_OUTPUT)->GetData());
    auto* free_resident_slots = reinterpret_cast<int32_t*>(
        ctx.Output(FREE_RESIDENT_SLOTS_OUTPUT)->GetData());
    auto* free_list_state = reinterpret_cast<int32_t*>(
        ctx.Output(FREE_LIST_STATE_OUTPUT)->GetData());

    const int64_t token_position_to_resident_slot_elements = ctx.Input(TOKEN_POSITION_TO_RESIDENT_SLOT_INPUT)->NumElements();
    const int64_t slot_elements =
        ctx.Input(RESIDENT_SLOT_TO_TOKEN_POSITION_INPUT)->NumElements();
    const int64_t free_slot_elements =
        ctx.Input(FREE_RESIDENT_SLOTS_INPUT)->NumElements();
    const int64_t free_list_state_elements =
        ctx.Input(FREE_LIST_STATE_INPUT)->NumElements();
    // 几何随 mtp 派生：Q = mtp + 1，free 总量 = Q×2048，槽总量 = 8192 + free 总量。
    MaintainGeometry geo;
    geo.rows_per_request = mtp + 1U;
    geo.free_slot_count = geo.rows_per_request * 2048U;
    geo.slot_count = 8192U + geo.free_slot_count;
    geo.free_slot_per_row = geo.free_slot_count / geo.rows_per_request;  // 2048
    geo.free_slot_half = geo.free_slot_per_row / 2U;                     // 1024
    geo.free_head_stride = geo.rows_per_request * 2U * FREE_HEAD_SEG_STRIDE;
    geo.slot_half0_end = geo.slot_count / 2U;
    geo.slot_half1_start = geo.slot_half0_end;
    geo.slot_half1_size = geo.slot_count - geo.slot_half1_start;
    geo.protected_word_count =
        (geo.slot_count + PROTECTED_WORD_BITS - 1U) / PROTECTED_WORD_BITS;

    const uint32_t pool_capacity =
        slot_elements > 0 && slot_elements % static_cast<int64_t>(geo.slot_count) == 0
            ? static_cast<uint32_t>(slot_elements / static_cast<int64_t>(geo.slot_count))
            : 0U;
    const int64_t index_width =
        pool_capacity > 0 && token_position_to_resident_slot_elements > 0 &&
                token_position_to_resident_slot_elements % static_cast<int64_t>(pool_capacity) == 0
            ? token_position_to_resident_slot_elements / static_cast<int64_t>(pool_capacity)
            : 0;
    geo.index_width = index_width > 0 && index_width <= MAX_INDEX_ELEMENTS
        ? static_cast<uint32_t>(index_width) : 0U;
    geo.index_cache_word_count = geo.index_width / INDEX_CACHE_LINE_ELEMENTS /
                                 PROTECTED_WORD_BITS;

    if (pool_capacity == 0U ||
        geo.index_width < INDEX_TILE_ELEMENTS ||
        geo.index_width % INDEX_TILE_ELEMENTS != 0U ||
        geo.index_cache_word_count == 0U ||
        slot_elements !=
            static_cast<int64_t>(pool_capacity) *
                static_cast<int64_t>(geo.slot_count) ||
        free_slot_elements !=
            static_cast<int64_t>(pool_capacity) *
                static_cast<int64_t>(geo.free_slot_count) ||
        free_list_state_elements !=
            static_cast<int64_t>(pool_capacity) *
                static_cast<int64_t>(geo.free_head_stride) ||
        ctx.Input(REQUEST_POOL_INDICES_INPUT)->NumElements() <
            static_cast<int64_t>(num_requests) ||
        ctx.Input(RESIDENT_SLOTS_INPUT)->NumElements() <
            static_cast<int64_t>(num_requests) * QUERY_COUNT ||
        ctx.Input(REQUEST_MODES_INPUT)->NumElements() <
            static_cast<int64_t>(num_requests)) {
        CUST_KERNEL_LOG_ERROR(
            ctx,
            "DsaMaintain invariant failed: "
            "invariant_code=%u invariant_name=%s "
            "num_requests=%u mtp=%u token_position_to_resident_slot=%ld resident_slot_to_token_position=%ld free_resident_slots=%ld "
            "free_list_state=%ld request_pool_indices=%ld resident_slots=%ld "
            "request_modes=%ld",
            INVALID_TENSOR_SHAPE,
            InvariantName(INVALID_TENSOR_SHAPE),
            num_requests,
            mtp,
            static_cast<long>(token_position_to_resident_slot_elements),
            static_cast<long>(slot_elements),
            static_cast<long>(free_slot_elements),
            static_cast<long>(free_list_state_elements),
            static_cast<long>(
                ctx.Input(REQUEST_POOL_INDICES_INPUT)->NumElements()),
            static_cast<long>(
                ctx.Input(RESIDENT_SLOTS_INPUT)->NumElements()),
            static_cast<long>(
                ctx.Input(REQUEST_MODES_INPUT)->NumElements()));
        return KERNEL_STATUS_PARAM_INVALID;
    }

    CopyState(token_position_to_resident_slot_input, token_position_to_resident_slot, static_cast<uint64_t>(token_position_to_resident_slot_elements));
    CopyState(resident_slot_to_token_position_input,
              resident_slot_to_token_position,
              static_cast<uint64_t>(slot_elements));
    CopyState(free_resident_slots_input,
              free_resident_slots,
              static_cast<uint64_t>(free_slot_elements));
    CopyState(free_list_state_input,
              free_list_state,
              static_cast<uint64_t>(free_list_state_elements));

    FlushDataCacheNoSync(request_pool_indices,
                         static_cast<size_t>(num_requests) * sizeof(int32_t));
    FlushDataCacheNoSync(request_modes,
                         static_cast<size_t>(num_requests) * sizeof(int32_t));
    DataCacheSyncBarrier();

    const uint32_t status = MaintainEviction(ctx,
                                             token_position_to_resident_slot,
                                             resident_slot_to_token_position,
                                             free_resident_slots,
                                             free_list_state,
                                             request_pool_indices,
                                             resident_slots,
                                             request_modes,
                                             pool_capacity,
                                             num_requests,
                                             eviction_seed,
                                             geo);

    if (status != 0U) {
        CUST_KERNEL_LOG_ERROR(
            ctx,
            "DsaMaintain maintenance failed: "
            "invariant_code=%u invariant_name=%s "
            "num_requests=%u eviction_seed=%u pool_capacity=%u",
            status,
            InvariantName(status),
            num_requests,
            eviction_seed,
            pool_capacity);
    }

    return status == 0U ? KERNEL_STATUS_OK : KERNEL_STATUS_PARAM_INVALID;
}

REGISTER_CPU_KERNEL(DSA_MAINTAIN,
                    DsaMaintainCpuKernel);
}  // namespace aicpu
