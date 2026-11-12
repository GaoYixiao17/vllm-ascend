
/*
 * calution: this file was generated automaticlly donot change it.
*/

#ifndef ACLNN_DSA_KV_GATHER_LOCAL_H_
#define ACLNN_DSA_KV_GATHER_LOCAL_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* funtion: aclnnDsaKvGatherLocalGetWorkspaceSize
 * parameters :
 * query : required
 * prefix : required
 * table : required
 * membership : required
 * key : required
 * value : required
 * hostK : required
 * hostV : required
 * hostPages : required
 * pageSize : required
 * kBytes : required
 * vBytes : required
 * control : required
 * cores : optional
 * keyOutOut : required
 * valueOutOut : required
 * readyOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnDsaKvGatherLocalGetWorkspaceSize(
    const aclTensor *query,
    const aclTensor *prefix,
    const aclTensor *table,
    const aclTensor *membership,
    const aclTensor *key,
    const aclTensor *value,
    int64_t hostK,
    int64_t hostV,
    int64_t hostPages,
    int64_t pageSize,
    int64_t kBytes,
    int64_t vBytes,
    int64_t control,
    int64_t cores,
    const aclTensor *keyOutOut,
    const aclTensor *valueOutOut,
    const aclTensor *readyOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* funtion: aclnnDsaKvGatherLocal
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnDsaKvGatherLocal(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
