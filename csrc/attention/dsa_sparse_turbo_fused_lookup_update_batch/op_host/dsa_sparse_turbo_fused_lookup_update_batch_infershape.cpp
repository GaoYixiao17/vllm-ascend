/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#include <cstddef>
#include <cstdint>

#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t kQueryIndexInput = 6;
constexpr size_t kMappedIndicesOutput = 0;
constexpr size_t kMissMaskOutput = 1;
}

static ge::graphStatus InferShapeForDsaSparseTurboFusedLookupUpdateBatch(
    gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* query_shape =
        context->GetInputShape(kQueryIndexInput);
    gert::Shape* mapped_shape =
        context->GetOutputShape(kMappedIndicesOutput);
    gert::Shape* miss_mask_shape =
        context->GetOutputShape(kMissMaskOutput);
    if (query_shape == nullptr || mapped_shape == nullptr ||
        miss_mask_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    mapped_shape->SetDimNum(query_shape->GetDimNum());
    miss_mask_shape->SetDimNum(query_shape->GetDimNum());
    for (size_t dim = 0; dim < query_shape->GetDimNum(); ++dim) {
        const int64_t value = query_shape->GetDim(dim);
        mapped_shape->SetDim(dim, value);
        miss_mask_shape->SetDim(dim, value);
    }
    const auto* attrs = context->GetAttrs();
    const bool* prepare = attrs == nullptr ? nullptr : attrs->GetAttrPointer<bool>(3);
    const bool prepare_plan = prepare != nullptr && *prepare;
    const int64_t rows = query_shape->GetDim(0);
    const int64_t* block = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(1);
    if (block == nullptr || *block <= 0) return ge::GRAPH_FAILED;
    const int64_t pages = (8192 + *block - 1) / *block + (2048 + *block - 1) / *block + 3;
    const auto* host_table = context->GetInputShape(9);
    if (host_table == nullptr || (prepare_plan && host_table->GetDimNum() != 2)) return ge::GRAPH_FAILED;
    const int64_t host_pages = prepare_plan ? host_table->GetDim(1) : 1;
    const int64_t output_rows = prepare_plan ? rows : 1;
    const int64_t output_shapes[][3] = {
        {output_rows, 1, prepare_plan ? 16400 : 16},
        {output_rows, prepare_plan ? 2048 : 1, 0},
        {output_rows, prepare_plan ? pages : 1, 0},
        {8, output_rows, 0},
        {output_rows, host_pages, 0},
        {1, 0, 0},
    };
    for (size_t output = 2; output < 8; ++output) {
        auto* shape = context->GetOutputShape(output);
        if (shape == nullptr) return ge::GRAPH_FAILED;
        const size_t dimensions = output == 2 ? 3 : (output == 7 ? 1 : 2);
        shape->SetDimNum(dimensions);
        for (size_t dimension = 0; dimension < dimensions; ++dimension)
            shape->SetDim(dimension, output_shapes[output - 2][dimension]);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForDsaSparseTurboFusedLookupUpdateBatch(
    gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(kMappedIndicesOutput, ge::DT_INT32);
    context->SetOutputDataType(kMissMaskOutput, ge::DT_INT32);
    context->SetOutputDataType(2, ge::DT_INT16);
    for (size_t output = 3; output < 8; ++output) context->SetOutputDataType(output, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DsaSparseTurboFusedLookupUpdateBatch)
    .InferShape(InferShapeForDsaSparseTurboFusedLookupUpdateBatch)
    .InferDataType(InferDataTypeForDsaSparseTurboFusedLookupUpdateBatch);

}  // namespace ops
