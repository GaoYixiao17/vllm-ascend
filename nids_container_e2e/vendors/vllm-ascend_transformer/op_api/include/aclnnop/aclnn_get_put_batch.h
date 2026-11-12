
/*
 * calution: this file was generated automaticlly donot change it.
*/

#ifndef ACLNN_GET_PUT_BATCH_H_
#define ACLNN_GET_PUT_BATCH_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* funtion: aclnnGetPutBatchGetWorkspaceSize
 * parameters :
 * taskId : required
 * modelId : required
 * pdFlag : required
 * ioNums : required
 * opcode : required
 * mrIds : required
 * blockIds : required
 * mrOffsets : required
 * storageOffsets : required
 * blockLengths : required
 * hashTableOptional : optional
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnGetPutBatchGetWorkspaceSize(
    const aclTensor *taskId,
    const aclTensor *modelId,
    const aclTensor *pdFlag,
    const aclTensor *ioNums,
    const aclTensor *opcode,
    const aclTensor *mrIds,
    const aclTensor *blockIds,
    const aclTensor *mrOffsets,
    const aclTensor *storageOffsets,
    const aclTensor *blockLengths,
    const aclTensor *hashTableOptional,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* funtion: aclnnGetPutBatch
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnGetPutBatch(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
