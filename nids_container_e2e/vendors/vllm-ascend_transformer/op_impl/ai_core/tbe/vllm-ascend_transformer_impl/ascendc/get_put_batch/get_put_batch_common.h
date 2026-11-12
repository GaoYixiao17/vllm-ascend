// SPDX-License-Identifier: Apache-2.0
// get_put_batch_common.h
//
// Kernel 辅助符号（与原版一致，无 RDMA 依赖）

#ifndef GET_PUT_BATCH_COMMON_H
#define GET_PUT_BATCH_COMMON_H

#include "kernel_operator.h"

namespace get_put_batch_kernel {

enum class Opcode : uint8_t { GET = 0x46, PUT = 0x45 };  // UCM SQE: BatchRetrieve=0x46, BatchStore=0x45

enum class ErrorCode : int32_t {
    SUCCESS = 0,
    ERR_INVALID_PARAM = -1,
    ERR_NOT_INITIALIZED = -2,
    ERR_STRIPE_FULL = -3,
    ERR_MEMCPY_FAILED = -4,
    ERR_INTERNAL = -5,
    ERR_TASK_NOT_FOUND = -6
};

__aicore__ inline void WriteErrorCode(GM_ADDR addr, ErrorCode errorCode)
{
    AscendC::GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(addr), 1);
    output.SetValue(0, static_cast<int32_t>(errorCode));
}

}  // namespace get_put_batch_kernel

#endif
