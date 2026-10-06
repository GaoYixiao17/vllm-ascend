/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#include "kernel_operator.h"

#include "dsa_sparse_turbo_fused_lookup_update_batch_common.h"
#if (__CCE_AICORE__ == 310)
#include "arch35/dsa_sparse_turbo_fused_lookup_update_batch_simt.h"
#else
#include "arch32/dsa_lookup_update_a3_turbo.h"
#endif

extern "C" __global__ __aicore__ void dsa_sparse_turbo_fused_lookup_update_batch(
    GM_ADDR index,
    GM_ADDR slot_to_index,
    GM_ADDR free_slots,
    GM_ADDR free_head,
    GM_ADDR request_rows,
    GM_ADDR query_start_loc,
    GM_ADDR query_index,
    GM_ADDR query_positions,
    GM_ADDR verify_starts,
    GM_ADDR tail_starts,
    GM_ADDR mapped_indices,
    GM_ADDR miss_mask,
    GM_ADDR membership,
    GM_ADDR attention_topk,
    GM_ADDR query_table,
    GM_ADDR query_info,
    GM_ADDR query_host_table,
    GM_ADDR query_count,
    GM_ADDR user_workspace,
    GM_ADDR tiling)
{
#ifdef ASCENDC_CPU_DEBUG
    (void)index;
    (void)slot_to_index;
    (void)free_slots;
    (void)free_head;
    (void)request_rows;
    (void)query_start_loc;
    (void)query_index;
    (void)query_positions;
    (void)verify_starts;
    (void)tail_starts;
    (void)mapped_indices;
    (void)miss_mask;
    (void)user_workspace;
    (void)tiling;
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(DsaSparseTurboFusedLookupUpdateBatchTilingData);
    GET_TILING_DATA_WITH_STRUCT(
        DsaSparseTurboFusedLookupUpdateBatchTilingData,
        tiling_data,
        tiling);

#if (__CCE_AICORE__ == 310)
    __ubuf__ uint32_t
        shared_scratch[DSA_SPARSE_TURBO_FUSED_UB_SCRATCH_WORDS];
    asc_vf_call<
        DsaSparseTurboFusedLookupUpdateBatch::DsaSparseTurboFusedLookupUpdateBatchSimt>(
        dim3(DSA_SPARSE_TURBO_FUSED_SIMT_THREADS),
        reinterpret_cast<__gm__ int32_t*>(index),
        reinterpret_cast<__gm__ int32_t*>(slot_to_index),
        reinterpret_cast<__gm__ int32_t*>(free_slots),
        reinterpret_cast<__gm__ int32_t*>(free_head),
        reinterpret_cast<__gm__ int32_t*>(request_rows),
        reinterpret_cast<__gm__ int32_t*>(query_start_loc),
        reinterpret_cast<__gm__ int32_t*>(query_index),
        reinterpret_cast<__gm__ int32_t*>(query_positions),
        reinterpret_cast<__gm__ int32_t*>(verify_starts),
        reinterpret_cast<__gm__ int32_t*>(tail_starts),
        reinterpret_cast<__gm__ int32_t*>(mapped_indices),
        reinterpret_cast<__gm__ int32_t*>(miss_mask),
        shared_scratch,
        AscendC::GetBlockIdx(),
        AscendC::GetBlockNum(),
        tiling_data.reqNum,
        tiling_data.poolCapacity,
        tiling_data.queryNum,
        tiling_data.indexCapacity,
        tiling_data.isMtp,
        tiling_data.replaceableBase,
        tiling_data.tailBase,
        tiling_data.fallbackSlot,
        tiling_data.blockSize,
        tiling_data.preparePlan,
        tiling_data.metadataFlags,
        tiling_data.hostPages,
        tiling_data.writeHost,
        reinterpret_cast<__gm__ int32_t*>(user_workspace),
        reinterpret_cast<__gm__ int16_t*>(membership),
        reinterpret_cast<__gm__ int32_t*>(attention_topk),
        reinterpret_cast<__gm__ int32_t*>(query_table),
        reinterpret_cast<__gm__ int32_t*>(query_info),
        reinterpret_cast<__gm__ int32_t*>(query_host_table),
        reinterpret_cast<__gm__ int32_t*>(query_count));
#else
    // The A3 vector kernel executes the same 10K transaction and accepts
    // the unified fused ABI. verify_starts and isMtp do not affect either
    // architecture's current history/tail classification.
    (void)verify_starts;
    AscendC::TPipe pipe;
    __gm__ int32_t* a3_workspace =
        reinterpret_cast<__gm__ int32_t*>(user_workspace);
    auto* transaction_workspace = a3_workspace + (tiling_data.preparePlan != 0U ?
        AscendC::GetBlockIdx() * (DSA_SPARSE_TURBO_SIM_A3_WORKSPACE_BYTES / sizeof(int32_t)) : 0U);
    DsaLookupUpdateA3::GridBarrier barrier;
    barrier.Init(transaction_workspace, &pipe);
    DsaLookupUpdateA3::TurboBatch turbo(
        transaction_workspace + DsaLookupUpdateA3::kSyncWords, barrier, tiling_data.preparePlan != 0U);
    if (tiling_data.preparePlan != 0U) {
        auto* request_scratch = a3_workspace + tiling_data.reqNum *
            (DSA_SPARSE_TURBO_SIM_A3_WORKSPACE_BYTES / sizeof(int32_t));
        auto* info = reinterpret_cast<__gm__ int32_t*>(query_info);
        auto* ids = reinterpret_cast<__gm__ int32_t*>(request_rows);
        auto* cumulative = reinterpret_cast<__gm__ int32_t*>(query_start_loc);
        auto* lengths = reinterpret_cast<__gm__ int32_t*>(query_positions);
        auto* mapping = reinterpret_cast<__gm__ int32_t*>(verify_starts);
        auto* heads = reinterpret_cast<__gm__ int32_t*>(free_head);
        const int32_t active_count = DsaPlanInteger(cumulative, tiling_data.reqNum - 1U,
                                                  tiling_data.metadataFlags & 2U);
        const uint32_t active = active_count >= 0 && active_count <= static_cast<int32_t>(tiling_data.queryNum) ?
            static_cast<uint32_t>(active_count) : 0U;
        if (AscendC::GetBlockIdx() == 0U) reinterpret_cast<__gm__ int32_t*>(query_count)[0] = active;
        DsaLookupUpdateA3::GridBarrier group_barrier;
        group_barrier.Init(a3_workspace, &pipe);
        if (AscendC::GetBlockIdx() == 0U) {
            for (uint32_t request = 0; request < tiling_data.reqNum; ++request) {
                auto* metadata = request_scratch + request * 160U;
                DsaPreparePlanRequest(ids, cumulative, lengths, mapping, metadata, info,
                                      request, 0U, 1U, tiling_data);
                const int32_t pool = metadata[0];
                const bool valid = pool >= 0 && pool < static_cast<int32_t>(tiling_data.poolCapacity);
                metadata[1] = valid ? 0 : -1;
                for (uint32_t item = 0; item < 16U; ++item)
                    metadata[128U + item] = valid ? heads[pool * 16 + item] : 0;
            }
        }
        group_barrier.Wait(AscendC::GetBlockNum());
        auto request_tiling = tiling_data;
        request_tiling.reqNum = 1U;
        request_tiling.poolCapacity = 1U;
        for (uint32_t request = AscendC::GetBlockIdx(); request < tiling_data.reqNum;
             request += AscendC::GetBlockNum()) {
            auto* metadata = request_scratch + request * 160U;
            const int32_t pool = metadata[0];
            const int32_t safe_pool = pool >= 0 && pool < static_cast<int32_t>(tiling_data.poolCapacity) ? pool : 0;
            turbo.Run(reinterpret_cast<__gm__ int32_t*>(index) +
                    static_cast<uint64_t>(safe_pool) * tiling_data.indexCapacity,
                reinterpret_cast<__gm__ int32_t*>(slot_to_index) +
                    static_cast<uint64_t>(safe_pool) * DSA_SPARSE_TURBO_FUSED_SLOT_COUNT,
                reinterpret_cast<__gm__ int32_t*>(free_slots) +
                    static_cast<uint64_t>(safe_pool) * DSA_SPARSE_TURBO_FUSED_FREE_SLOT_COUNT,
                metadata + 128, metadata + 1, metadata + 32,
                reinterpret_cast<__gm__ int32_t*>(query_index), info, metadata + 96,
                reinterpret_cast<__gm__ int32_t*>(mapped_indices),
                reinterpret_cast<__gm__ int32_t*>(miss_mask), request_tiling);
        }
        group_barrier.Wait(AscendC::GetBlockNum());
        if (AscendC::GetBlockIdx() == 0U) {
            for (uint32_t request = 0; request < tiling_data.reqNum; ++request) {
                auto* metadata = request_scratch + request * 160U;
                const int32_t pool = metadata[0];
                if (pool >= 0 && pool < static_cast<int32_t>(tiling_data.poolCapacity)) {
                    for (uint32_t item = 0; item < 16U; ++item)
                        heads[pool * 16 + item] = metadata[128U + item];
                }
            }
            for (uint32_t query = active; query < tiling_data.queryNum; ++query)
                DsaEmitPlanQuery(reinterpret_cast<__gm__ int32_t*>(query_index),
                    reinterpret_cast<__gm__ int32_t*>(mapped_indices),
                    reinterpret_cast<__gm__ int32_t*>(miss_mask), heads,
                    reinterpret_cast<__gm__ int32_t*>(tail_starts),
                    reinterpret_cast<__gm__ int16_t*>(membership),
                    reinterpret_cast<__gm__ int32_t*>(attention_topk),
                    reinterpret_cast<__gm__ int32_t*>(query_table), info,
                    reinterpret_cast<__gm__ int32_t*>(query_host_table),
                    query, active, false, 0U, 1U, tiling_data, false);
            for (uint32_t query = 0; query < tiling_data.queryNum; ++query)
                DsaEmitPlanTables(reinterpret_cast<__gm__ int32_t*>(tail_starts),
                    reinterpret_cast<__gm__ int32_t*>(query_table), info,
                    reinterpret_cast<__gm__ int32_t*>(query_host_table), query, active, 0U, 1U, tiling_data);
        }
        group_barrier.Wait(AscendC::GetBlockNum());
        for (uint32_t request = AscendC::GetBlockIdx(); request < tiling_data.reqNum;
             request += AscendC::GetBlockNum()) {
            auto* metadata = request_scratch + request * 160U;
            const bool cold = metadata[130] == 0;
            const int32_t begin = metadata[32], end = metadata[33];
            if (begin >= 0 && end >= begin && end <= static_cast<int32_t>(tiling_data.queryNum)) {
                for (int32_t query = begin; query < end; ++query)
                    DsaEmitPlanQuery(reinterpret_cast<__gm__ int32_t*>(query_index),
                        reinterpret_cast<__gm__ int32_t*>(mapped_indices),
                        reinterpret_cast<__gm__ int32_t*>(miss_mask), heads,
                        reinterpret_cast<__gm__ int32_t*>(tail_starts),
                        reinterpret_cast<__gm__ int16_t*>(membership),
                        reinterpret_cast<__gm__ int32_t*>(attention_topk),
                        reinterpret_cast<__gm__ int32_t*>(query_table), info,
                        reinterpret_cast<__gm__ int32_t*>(query_host_table),
                        query, active, cold, 0U, 1U, tiling_data, false);
            }
        }
        group_barrier.Wait(AscendC::GetBlockNum());
        if (AscendC::GetBlockIdx() == 0U) {
            for (uint32_t request = 0; request < tiling_data.reqNum; ++request) {
                const int32_t pool = request_scratch[request * 160U];
                if (pool >= 0 && pool < static_cast<int32_t>(tiling_data.poolCapacity) && heads[pool * 16] == 0)
                    heads[pool * 16 + 2] = 1;
            }
        }
        barrier.Wait(1U);
        return;
    }
    turbo.Run(
        reinterpret_cast<__gm__ int32_t*>(index),
        reinterpret_cast<__gm__ int32_t*>(slot_to_index),
        reinterpret_cast<__gm__ int32_t*>(free_slots),
        reinterpret_cast<__gm__ int32_t*>(free_head),
        reinterpret_cast<__gm__ int32_t*>(request_rows),
        reinterpret_cast<__gm__ int32_t*>(query_start_loc),
        reinterpret_cast<__gm__ int32_t*>(query_index),
        reinterpret_cast<__gm__ int32_t*>(query_positions),
        reinterpret_cast<__gm__ int32_t*>(tail_starts),
        reinterpret_cast<__gm__ int32_t*>(mapped_indices),
        reinterpret_cast<__gm__ int32_t*>(miss_mask), tiling_data);
#endif
#endif
}
