/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#include "kernel_operator.h"

#include "dsa_lookup_update_a3_turbo.h"
#include "dsa_sparse_turbo_lookup_update_batch_sim_common.h"

extern "C" __global__ __aicore__ void dsa_sparse_turbo_lookup_update_batch_sim(
    GM_ADDR index,
    GM_ADDR slot_to_index,
    GM_ADDR free_slots,
    GM_ADDR free_head,
    GM_ADDR req_pool_entries,
    GM_ADDR query_start_loc,
    GM_ADDR query_index,
    GM_ADDR query_positions,
    GM_ADDR tail_starts,
    GM_ADDR slot_out,
    GM_ADDR miss_out,
    GM_ADDR user_workspace,
    GM_ADDR tiling)
{
#ifdef ASCENDC_CPU_DEBUG
    (void)index;
    (void)slot_to_index;
    (void)free_slots;
    (void)free_head;
    (void)req_pool_entries;
    (void)query_start_loc;
    (void)query_index;
    (void)query_positions;
    (void)tail_starts;
    (void)slot_out;
    (void)miss_out;
    (void)user_workspace;
    (void)tiling;
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(DsaSparseTurboLookupUpdateBatchSimTilingData);
    GET_TILING_DATA_WITH_STRUCT(
        DsaSparseTurboLookupUpdateBatchSimTilingData,
        tiling_data,
        tiling);

    AscendC::TPipe pipe;
    __gm__ int32_t *a3_workspace = reinterpret_cast<__gm__ int32_t *>(
        user_workspace);
    DsaLookupUpdateA3::GridBarrier barrier;
    barrier.Init(a3_workspace, &pipe);
    __gm__ int32_t *a3_scratch =
        a3_workspace + DsaLookupUpdateA3::kSyncWords;
    DsaLookupUpdateA3::TurboBatch turbo(a3_scratch, barrier);
    turbo.Run(
        reinterpret_cast<__gm__ int32_t*>(index),
        reinterpret_cast<__gm__ int32_t*>(slot_to_index),
        reinterpret_cast<__gm__ int32_t*>(free_slots),
        reinterpret_cast<__gm__ int32_t*>(free_head),
        reinterpret_cast<__gm__ int32_t*>(req_pool_entries),
        reinterpret_cast<__gm__ int32_t*>(query_start_loc),
        reinterpret_cast<__gm__ int32_t*>(query_index),
        reinterpret_cast<__gm__ int32_t*>(query_positions),
        reinterpret_cast<__gm__ int32_t*>(tail_starts),
        reinterpret_cast<__gm__ int32_t*>(slot_out),
        reinterpret_cast<__gm__ int32_t*>(miss_out), tiling_data);
#endif
}
