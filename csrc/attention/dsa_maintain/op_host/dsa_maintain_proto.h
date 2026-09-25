#ifndef DSA_MAINTAIN_OP_PROTO_H
#define DSA_MAINTAIN_OP_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
REG_OP(DsaMaintain)
    .INPUT(token_position_to_resident_slot, TensorType({DT_INT32}))
    .INPUT(resident_slot_to_token_position, TensorType({DT_INT32}))
    .INPUT(free_resident_slots, TensorType({DT_INT32}))
    .INPUT(free_list_state, TensorType({DT_INT32}))
    .INPUT(request_pool_indices, TensorType({DT_INT32}))
    .INPUT(resident_slots, TensorType({DT_INT32}))
    .INPUT(request_modes, TensorType({DT_INT32}))
    .OUTPUT(token_position_to_resident_slot_out, TensorType({DT_INT32}))
    .OUTPUT(resident_slot_to_token_position_out, TensorType({DT_INT32}))
    .OUTPUT(free_resident_slots_out, TensorType({DT_INT32}))
    .OUTPUT(free_list_state_out, TensorType({DT_INT32}))
    .REQUIRED_ATTR(num_requests, Int)
    .REQUIRED_ATTR(eviction_seed, Int)
    .REQUIRED_ATTR(mtp, Int)
    .OP_END_FACTORY_REG(DsaMaintain)

}  // namespace ge

#endif  // DSA_MAINTAIN_OP_PROTO_H
