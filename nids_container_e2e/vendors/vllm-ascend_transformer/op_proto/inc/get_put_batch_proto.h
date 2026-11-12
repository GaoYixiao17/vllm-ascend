#ifndef GET_PUT_BATCH_PROTO_H_
#define GET_PUT_BATCH_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(GetPutBatch)
    .INPUT(task_id, ge::TensorType::ALL())
    .INPUT(model_id, ge::TensorType::ALL())
    .INPUT(pd_flag, ge::TensorType::ALL())
    .INPUT(io_nums, ge::TensorType::ALL())
    .INPUT(opcode, ge::TensorType::ALL())
    .INPUT(mr_ids, ge::TensorType::ALL())
    .INPUT(block_ids, ge::TensorType::ALL())
    .INPUT(mr_offsets, ge::TensorType::ALL())
    .INPUT(storage_offsets, ge::TensorType::ALL())
    .INPUT(block_lengths, ge::TensorType::ALL())
    .OPTIONAL_INPUT(hash_table, ge::TensorType::ALL())
    .OUTPUT(error_code, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(GetPutBatch);

}

#endif
