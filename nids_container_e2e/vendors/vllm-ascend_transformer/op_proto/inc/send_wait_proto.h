#ifndef SEND_WAIT_PROTO_H_
#define SEND_WAIT_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(SendWait)
    .INPUT(task_id, ge::TensorType::ALL())
    .INPUT(io_nums, ge::TensorType::ALL())
    .OUTPUT(output_ptr, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(SendWait);

}

#endif
