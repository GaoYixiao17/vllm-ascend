#ifndef L0_DSA_MAINTAIN_H
#define L0_DSA_MAINTAIN_H

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor* DsaMaintain(
    const aclTensor* tokenPositionToResidentSlot,
    const aclTensor* residentSlotToTokenPosition,
    const aclTensor* freeResidentSlots,
    const aclTensor* freeListState,
    const aclTensor* requestPoolIndices,
    const aclTensor* residentSlots,
    const aclTensor* requestModes,
    int64_t numRequests,
    int64_t evictionSeed,
    int64_t mtp,
    int64_t updateOnly,
    const aclTensor* tokenPositionToResidentSlotOut,
    const aclTensor* residentSlotToTokenPositionOut,
    const aclTensor* freeResidentSlotsOut,
    const aclTensor* freeListStateOut,
    aclOpExecutor* executor);

}  // namespace l0op

#endif  // L0_DSA_MAINTAIN_H
