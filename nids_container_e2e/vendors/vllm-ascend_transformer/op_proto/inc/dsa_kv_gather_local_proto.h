#ifndef DSA_KV_GATHER_LOCAL_PROTO_H_
#define DSA_KV_GATHER_LOCAL_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(DsaKvGatherLocal)
    .INPUT(query, ge::TensorType::ALL())
    .INPUT(prefix, ge::TensorType::ALL())
    .INPUT(table, ge::TensorType::ALL())
    .INPUT(membership, ge::TensorType::ALL())
    .INPUT(key, ge::TensorType::ALL())
    .INPUT(value, ge::TensorType::ALL())
    .OUTPUT(key_out, ge::TensorType::ALL())
    .OUTPUT(value_out, ge::TensorType::ALL())
    .OUTPUT(ready, ge::TensorType::ALL())
    .REQUIRED_ATTR(host_k, Int)
    .REQUIRED_ATTR(host_v, Int)
    .REQUIRED_ATTR(host_pages, Int)
    .REQUIRED_ATTR(page_size, Int)
    .REQUIRED_ATTR(k_bytes, Int)
    .REQUIRED_ATTR(v_bytes, Int)
    .REQUIRED_ATTR(control, Int)
    .ATTR(cores, Int, 8)
    .OP_END_FACTORY_REG(DsaKvGatherLocal);

}

#endif
