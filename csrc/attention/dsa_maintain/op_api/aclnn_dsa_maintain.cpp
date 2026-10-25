#include "aclnn_dsa_maintain.h"

#include "l0_dsa_maintain.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnDsaMaintainGetWorkspaceSize(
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
    aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnDsaMaintain,
                   DFX_IN(tokenPositionToResidentSlot,
                          residentSlotToTokenPosition,
                          freeResidentSlots,
                          freeListState,
                          requestPoolIndices,
                          residentSlots,
                          requestModes,
                          numRequests,
                          evictionSeed,
                          mtp,
                          updateOnly),
                   DFX_OUT(tokenPositionToResidentSlotOut,
                           residentSlotToTokenPositionOut,
                           freeResidentSlotsOut,
                           freeListStateOut));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr,
              ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto output = l0op::DsaMaintain(tokenPositionToResidentSlot,
                                    residentSlotToTokenPosition,
                                    freeResidentSlots,
                                    freeListState,
                                    requestPoolIndices,
                                    residentSlots,
                                    requestModes,
                                    numRequests,
                                    evictionSeed,
                                    mtp,
                                    updateOnly,
                                    tokenPositionToResidentSlotOut,
                                    residentSlotToTokenPositionOut,
                                    freeResidentSlotsOut,
                                    freeListStateOut,
                                    uniqueExecutor.get());
    CHECK_RET(output != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDsaMaintain(void* workspace,
                             uint64_t workspaceSize,
                             aclOpExecutor* executor,
                             aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnDsaMaintain);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
