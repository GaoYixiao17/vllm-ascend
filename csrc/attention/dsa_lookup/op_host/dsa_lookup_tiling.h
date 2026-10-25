#ifndef DSA_LOOKUP_TILING_H
#define DSA_LOOKUP_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DsaLookupTilingData)
TILING_DATA_FIELD_DEF(uint32_t, numRequests);
TILING_DATA_FIELD_DEF(uint32_t, poolCapacity);
TILING_DATA_FIELD_DEF(uint32_t, indexWidth);
TILING_DATA_FIELD_DEF(uint32_t, rowsPerRequest);
TILING_DATA_FIELD_DEF(uint32_t, rowsPerGroup);
TILING_DATA_FIELD_DEF(uint32_t, subCount);
TILING_DATA_FIELD_DEF(uint32_t, slotCount);
TILING_DATA_FIELD_DEF(uint32_t, freeSlotCount);
TILING_DATA_FIELD_DEF(uint32_t, freeHeadStride);
TILING_DATA_FIELD_DEF(uint32_t, planTokens);
TILING_DATA_FIELD_DEF(uint32_t, cacheStride);
TILING_DATA_FIELD_DEF(uint32_t, prepareMode);
TILING_DATA_FIELD_DEF(uint32_t, tableColumns);
TILING_DATA_FIELD_DEF(uint32_t, idWordStride);
TILING_DATA_FIELD_DEF(uint32_t, writeHost);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DsaLookup, DsaLookupTilingData)
}  // namespace optiling

#endif  // DSA_LOOKUP_TILING_H
