#ifndef ACLNN_DSA_MAINTAIN_H
#define ACLNN_DSA_MAINTAIN_H

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) aclnnStatus
aclnnDsaMaintainGetWorkspaceSize(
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
    aclTensor* tokenPositionToResidentSlotOut,
    aclTensor* residentSlotToTokenPositionOut,
    aclTensor* freeResidentSlotsOut,
    aclTensor* freeListStateOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus
aclnnDsaMaintain(void* workspace,
                 uint64_t workspaceSize,
                 aclOpExecutor* executor,
                 aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ACLNN_DSA_MAINTAIN_H
