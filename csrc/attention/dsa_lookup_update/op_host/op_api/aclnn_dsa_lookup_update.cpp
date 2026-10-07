/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#include "aclnn_dsa_lookup_update.h"

#ifdef __cplusplus
extern "C" {
#endif

extern aclnnStatus
aclnnInnerDsaLookupUpdateGetWorkspaceSize(
    const aclTensor* index,
    const aclTensor* slotToIndex,
    const aclTensor* freeSlots,
    const aclTensor* freeHead,
    const aclTensor* requestRows,
    const aclTensor* queryStartLoc,
    const aclTensor* queryIndex,
    const aclTensor* queryPositions,
    const aclTensor* verifyStarts,
    const aclTensor* tailStarts,
    int64_t reqNum,
    int64_t blockSize,
    int64_t isMtp,
    bool preparePlan,
    bool writeHost,
    const aclTensor* mappedIndices,
    const aclTensor* missMask,
    const aclTensor* membership,
    const aclTensor* attentionTopk,
    const aclTensor* queryTable,
    const aclTensor* queryInfo,
    const aclTensor* queryHostTable,
    const aclTensor* queryCount,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

extern aclnnStatus aclnnInnerDsaLookupUpdate(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

aclnnStatus aclnnDsaLookupUpdateGetWorkspaceSize(
    const aclTensor* index,
    const aclTensor* slotToIndex,
    const aclTensor* freeSlots,
    const aclTensor* freeHead,
    const aclTensor* requestRows,
    const aclTensor* queryStartLoc,
    const aclTensor* queryIndex,
    const aclTensor* queryPositions,
    const aclTensor* verifyStarts,
    const aclTensor* tailStarts,
    int64_t reqNum,
    int64_t blockSize,
    int64_t isMtp,
    bool preparePlan,
    bool writeHost,
    const aclTensor* mappedIndices,
    const aclTensor* missMask,
    const aclTensor* membership,
    const aclTensor* attentionTopk,
    const aclTensor* queryTable,
    const aclTensor* queryInfo,
    const aclTensor* queryHostTable,
    const aclTensor* queryCount,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    return aclnnInnerDsaLookupUpdateGetWorkspaceSize(
        index,
        slotToIndex,
        freeSlots,
        freeHead,
        requestRows,
        queryStartLoc,
        queryIndex,
        queryPositions,
        verifyStarts,
        tailStarts,
        reqNum,
        blockSize,
        isMtp,
        preparePlan,
        writeHost,
        mappedIndices,
        missMask,
        membership,
        attentionTopk,
        queryTable,
        queryInfo,
        queryHostTable,
        queryCount,
        workspaceSize,
        executor);
}

aclnnStatus aclnnDsaLookupUpdate(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    return aclnnInnerDsaLookupUpdate(
        workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
