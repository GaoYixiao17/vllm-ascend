#ifndef ASU_KV_CORE_POLICY_H
#define ASU_KV_CORE_POLICY_H

#include "kernel_operator.h"

#include "asu_mtp_geometry.h"

namespace asu_kv_core {

using namespace AscendC;

constexpr uint32_t QUERY_COUNT = 2U * 1024U;

template <uint32_t MTP>
struct MtpGeom {
    static_assert(MTP <= 3U, "MTP must be in [0,3]");
    static constexpr uint32_t G = MTP + 1U;
    static constexpr uint32_t SLOT = 10U * 1024U;
    static constexpr uint32_t FREE = 2U * 1024U;
};
template <> struct MtpGeom<1U> {
    static constexpr uint32_t G = 2U;
    static constexpr uint32_t SLOT = 12U * 1024U;
    static constexpr uint32_t FREE = 4U * 1024U;
};
template <> struct MtpGeom<2U> {
    static constexpr uint32_t G = 3U;
    static constexpr uint32_t SLOT = 14U * 1024U;
    static constexpr uint32_t FREE = 6U * 1024U;
};
template <> struct MtpGeom<3U> {
    static constexpr uint32_t G = 4U;
    static constexpr uint32_t SLOT = 16U * 1024U;
    static constexpr uint32_t FREE = 8U * 1024U;
};

static_assert(MtpGeom<ASU_MTP_LEVEL>::SLOT == SLOT_COUNT, "MTP slot width drift");
static_assert(MtpGeom<ASU_MTP_LEVEL>::FREE == FREE_SLOT_COUNT, "MTP free width drift");
static_assert(MtpGeom<ASU_MTP_LEVEL>::G == MTP_FACTOR, "MTP factor drift");
static_assert(MTP_FACTOR == ASU_MTP_LEVEL + 1u, "MTP_FACTOR must equal level+1");

static_assert(REQ_QUERY_WIDTH == MtpGeom<ASU_MTP_LEVEL>::G * QUERY_COUNT, "row width contract drift");

template <uint32_t MTP>
struct MtpPart {
    static constexpr uint32_t SLOT = MtpGeom<MTP>::SLOT / 2U;
    static constexpr uint32_t FREE = MtpGeom<MTP>::FREE / 2U;
};
constexpr int32_t  NOT_FOUND = -1;
constexpr int32_t  PAD_QUERY = -1;

constexpr int16_t A2_UNASSIGNED = static_cast<int16_t>(-1);

__aicore__ inline int16_t A2EncodeNewAlloc(int32_t slot) {
    return static_cast<int16_t>(-slot - 2);
}

__aicore__ inline bool A2IsNewAlloc(int16_t v) {
    return v <= static_cast<int16_t>(-2);
}

__aicore__ inline int32_t A2Decode(int16_t v) {
    if (v >= 0) { return static_cast<int32_t>(v); }
    if (v == A2_UNASSIGNED) { return NOT_FOUND; }
    return static_cast<int32_t>(-v - 2);
}

enum class LookupSink : uint8_t {
    EncodeInSlot = 0,
    ToGm         = 1,
};

template <typename MissT>
struct MissCopyTraits {
    using ParamsT = DataCopyExtParams;
};

template <>
struct MissCopyTraits<int32_t> {
    using ParamsT = DataCopyParams;
};

struct LookupBindings {
    GM_ADDR index;
    GM_ADDR slotToIndex;
    GM_ADDR freeSlots;
    GM_ADDR freeHead;
    GM_ADDR reqPoolEntries;
    GM_ADDR queryIndex;
    GM_ADDR activeRowMask;
    GM_ADDR slotOut;
    GM_ADDR missOut;
};

enum class KvMissSource : uint8_t {
    SlotEncoding = 0,
    GmMask       = 1,
};

struct KvgBindings {
    GM_ADDR destinationKvCache;
    GM_ADDR destinationKRope;
    GM_ADDR destinationBlockTable;
    GM_ADDR sourceKvCache;
    GM_ADDR sourceKRope;
    GM_ADDR sourceBlockTable;
    GM_ADDR reqPoolEntries;
    GM_ADDR tokenPositions;
    GM_ADDR destinationSlots;
    GM_ADDR missMask;

};

}

#endif
