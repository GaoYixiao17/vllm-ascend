// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "dsa_kv_gather_impl.h"
namespace { struct MappedGather { static constexpr bool ENABLED = false; }; }
extern "C" __global__ __aicore__ void dsa_kv_gather(GM_ADDR query, GM_ADDR prefix, GM_ADDR table,
    GM_ADDR membership, GM_ADDR key, GM_ADDR value, GM_ADDR keyOut,
    GM_ADDR valueOut, GM_ADDR ready, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(data, tiling);
    KernelDsaKvGather<MappedGather> op;
    op.Init(query, prefix, table, membership, key, value, ready, data);
    op.Process();
}
