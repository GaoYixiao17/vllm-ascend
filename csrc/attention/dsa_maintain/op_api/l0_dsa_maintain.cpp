#include "l0_dsa_maintain.h"

#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(DsaMaintain);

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
    aclOpExecutor* executor)
{
    L0_DFX(DsaMaintain,
           tokenPositionToResidentSlot,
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
           freeListStateOut);

    static internal::AicpuTaskSpace space("DsaMaintain");
    space.SetRef(0);
    space.SetRef(1);
    space.SetRef(2);
    space.SetRef(3);
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
        DsaMaintain,
        OP_ATTR_NAMES({"num_requests", "eviction_seed", "mtp", "update_only"}),
        OP_INPUT(tokenPositionToResidentSlot,
                 residentSlotToTokenPosition,
                 freeResidentSlots,
                 freeListState,
                 requestPoolIndices,
                 residentSlots,
                 requestModes),
        OP_OUTPUT(tokenPositionToResidentSlotOut,
                  residentSlotToTokenPositionOut,
                  freeResidentSlotsOut,
                  freeListStateOut),
        OP_ATTR(numRequests, evictionSeed, mtp, updateOnly));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR,
                     "DsaMaintain ADD_TO_LAUNCHER_LIST_AICPU failed."),
             return nullptr);
    return tokenPositionToResidentSlotOut;
}

}  // namespace l0op
