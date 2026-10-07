/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#ifndef DSA_LOOKUP_UPDATE_A3_COMMON_H
#define DSA_LOOKUP_UPDATE_A3_COMMON_H

#include <cstdint>

constexpr uint32_t DSA_LOOKUP_UPDATE_A3_SIMT_THREADS = 256U;
constexpr uint32_t DSA_LOOKUP_UPDATE_A3_INDEX_CAPACITY = 128U * 1024U;
constexpr uint32_t DSA_LOOKUP_UPDATE_A3_A3_WORKSPACE_BYTES = 44U * 1024U;
constexpr uint32_t DSA_LOOKUP_UPDATE_A3_SLOT_COUNT = 10U * 1024U;
constexpr uint32_t DSA_LOOKUP_UPDATE_A3_FREE_SLOT_COUNT = 2U * 1024U;
constexpr uint32_t DSA_LOOKUP_UPDATE_A3_QUERY_WIDTH = 2U * 1024U;
constexpr uint32_t DSA_LOOKUP_UPDATE_A3_FREE_HEAD_STRIDE = 16U;
constexpr uint32_t DSA_LOOKUP_UPDATE_A3_WARP_SIZE = 32U;
constexpr uint32_t DSA_LOOKUP_UPDATE_A3_WARP_COUNT =
    DSA_LOOKUP_UPDATE_A3_SIMT_THREADS / DSA_LOOKUP_UPDATE_A3_WARP_SIZE;
constexpr uint32_t DSA_LOOKUP_UPDATE_A3_PROTECTED_WORDS =
    DSA_LOOKUP_UPDATE_A3_SLOT_COUNT / 32U;
constexpr uint32_t DSA_LOOKUP_UPDATE_A3_SHARED_SCALARS = 7U;
constexpr uint32_t DSA_LOOKUP_UPDATE_A3_UB_SCRATCH_WORDS =
    DSA_LOOKUP_UPDATE_A3_PROTECTED_WORDS +
    DSA_LOOKUP_UPDATE_A3_WARP_COUNT +
    DSA_LOOKUP_UPDATE_A3_SHARED_SCALARS;
constexpr int32_t DSA_LOOKUP_UPDATE_A3_NOT_FOUND = -1;
constexpr int32_t DSA_LOOKUP_UPDATE_A3_FALLBACK_SLOT =
    static_cast<int32_t>(DSA_LOOKUP_UPDATE_A3_SLOT_COUNT);

static_assert(
    DSA_LOOKUP_UPDATE_A3_QUERY_WIDTH % DSA_LOOKUP_UPDATE_A3_SIMT_THREADS == 0U,
    "query work must divide evenly across SIMT threads");
static_assert(
    DSA_LOOKUP_UPDATE_A3_SLOT_COUNT % DSA_LOOKUP_UPDATE_A3_SIMT_THREADS == 0U,
    "slot scan must divide evenly across SIMT threads");
static_assert(
    DSA_LOOKUP_UPDATE_A3_SIMT_THREADS % DSA_LOOKUP_UPDATE_A3_WARP_SIZE == 0U,
    "SIMT thread count must contain complete warps");

struct DsaLookupUpdateA3TilingData {
    uint32_t reqNum;
    uint32_t poolCapacity;
    uint32_t queryNum;
    uint32_t indexCapacity;
    int32_t replaceableBase;
    int32_t tailBase;
    int32_t fallbackSlot;
    int32_t blockSize;
};

#endif  // DSA_LOOKUP_UPDATE_A3_COMMON_H
