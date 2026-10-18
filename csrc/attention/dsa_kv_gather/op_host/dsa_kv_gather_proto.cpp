// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "register/op_impl_registry.h"
namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
    *context->GetOutputShape(0) = *context->GetInputShape(4);
    *context->GetOutputShape(1) = *context->GetInputShape(5);
    *context->GetOutputShape(2) = *context->GetInputShape(3);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferType(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, ge::DT_UINT8);
    context->SetOutputDataType(1, ge::DT_UINT8);
    context->SetOutputDataType(2, ge::DT_INT16);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(DsaKvGather).InferShape(InferShape).InferDataType(InferType);
}
