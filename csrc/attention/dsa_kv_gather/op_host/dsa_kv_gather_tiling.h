// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#ifndef DSA_KV_GATHER_TILING_H
#define DSA_KV_GATHER_TILING_H
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(DsaKvGatherTilingData)
TILING_DATA_FIELD_DEF(uint32_t, rows);
TILING_DATA_FIELD_DEF(uint32_t, control);
TILING_DATA_FIELD_DEF(uint32_t, columns);
TILING_DATA_FIELD_DEF(uint32_t, pageSize);
TILING_DATA_FIELD_DEF(uint32_t, hostPages);
TILING_DATA_FIELD_DEF(uint32_t, kBytes);
TILING_DATA_FIELD_DEF(uint32_t, vBytes);
TILING_DATA_FIELD_DEF(uint64_t, hotTokens);
TILING_DATA_FIELD_DEF(uint64_t, hostK);
TILING_DATA_FIELD_DEF(uint64_t, hostV);
TILING_DATA_FIELD_DEF(uint32_t, maxIo);
TILING_DATA_FIELD_DEF(uint32_t, keyMrId);
TILING_DATA_FIELD_DEF(uint32_t, valueMrId);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(DsaKvGather, DsaKvGatherTilingData)
}
#endif
