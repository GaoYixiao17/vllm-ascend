/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#ifndef DSA_SPARSE_TURBO_LOOKUP_UPDATE_BATCH_SIM_COMMON_H
#define DSA_SPARSE_TURBO_LOOKUP_UPDATE_BATCH_SIM_COMMON_H

#include <cstdint>

constexpr uint32_t DSA_SPARSE_TURBO_SIM_SIMT_THREADS = 256U;
constexpr uint32_t DSA_SPARSE_TURBO_SIM_INDEX_CAPACITY = 128U * 1024U;
constexpr uint32_t DSA_SPARSE_TURBO_SIM_A3_WORKSPACE_BYTES = 44U * 1024U;
constexpr uint32_t DSA_SPARSE_TURBO_SIM_SLOT_COUNT = 10U * 1024U;
constexpr uint32_t DSA_SPARSE_TURBO_SIM_FREE_SLOT_COUNT = 2U * 1024U;
constexpr uint32_t DSA_SPARSE_TURBO_SIM_QUERY_WIDTH = 2U * 1024U;
constexpr uint32_t DSA_SPARSE_TURBO_SIM_FREE_HEAD_STRIDE = 16U;
constexpr uint32_t DSA_SPARSE_TURBO_SIM_WARP_SIZE = 32U;
constexpr uint32_t DSA_SPARSE_TURBO_SIM_WARP_COUNT =
    DSA_SPARSE_TURBO_SIM_SIMT_THREADS / DSA_SPARSE_TURBO_SIM_WARP_SIZE;
constexpr uint32_t DSA_SPARSE_TURBO_SIM_PROTECTED_WORDS =
    DSA_SPARSE_TURBO_SIM_SLOT_COUNT / 32U;
constexpr uint32_t DSA_SPARSE_TURBO_SIM_SHARED_SCALARS = 7U;
constexpr uint32_t DSA_SPARSE_TURBO_SIM_UB_SCRATCH_WORDS =
    DSA_SPARSE_TURBO_SIM_PROTECTED_WORDS +
    DSA_SPARSE_TURBO_SIM_WARP_COUNT +
    DSA_SPARSE_TURBO_SIM_SHARED_SCALARS;
constexpr int32_t DSA_SPARSE_TURBO_SIM_NOT_FOUND = -1;
constexpr int32_t DSA_SPARSE_TURBO_SIM_FALLBACK_SLOT =
    static_cast<int32_t>(DSA_SPARSE_TURBO_SIM_SLOT_COUNT);

static_assert(
    DSA_SPARSE_TURBO_SIM_QUERY_WIDTH % DSA_SPARSE_TURBO_SIM_SIMT_THREADS == 0U,
    "query work must divide evenly across SIMT threads");
static_assert(
    DSA_SPARSE_TURBO_SIM_SLOT_COUNT % DSA_SPARSE_TURBO_SIM_SIMT_THREADS == 0U,
    "slot scan must divide evenly across SIMT threads");
static_assert(
    DSA_SPARSE_TURBO_SIM_SIMT_THREADS % DSA_SPARSE_TURBO_SIM_WARP_SIZE == 0U,
    "SIMT thread count must contain complete warps");

struct DsaSparseTurboLookupUpdateBatchSimTilingData {
    uint32_t reqNum;
    uint32_t poolCapacity;
    uint32_t queryNum;
    uint32_t indexCapacity;
    int32_t replaceableBase;
    int32_t tailBase;
    int32_t fallbackSlot;
    int32_t blockSize;
};

#endif  // DSA_SPARSE_TURBO_LOOKUP_UPDATE_BATCH_SIM_COMMON_H
