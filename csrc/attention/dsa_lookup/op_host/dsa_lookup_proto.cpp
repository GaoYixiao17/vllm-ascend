#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>

#include "error/ops_error.h"

using namespace ge;

namespace ops {
namespace {
constexpr uint32_t TOPK_TOKEN_POSITIONS_INPUT = 5U;
constexpr uint32_t RESIDENT_SLOTS_OUTPUT = 0U;
constexpr uint32_t MISS_MASK_OUTPUT = 1U;
constexpr uint32_t ATTENTION_SLOTS_OUTPUT = 2U;
constexpr uint32_t STATE_OUTPUT_OFFSET = 3U;
constexpr uint32_t STATE_COUNT = 4U;

ge::graphStatus CopyInputShapeToOutput(
    gert::InferShapeContext* context,
    uint32_t input_index,
    uint32_t output_index)
{
    const gert::Shape* input_shape = context->GetInputShape(input_index);
    OPS_LOG_E_IF_NULL(context, input_shape, return ge::GRAPH_FAILED);
    gert::Shape* output_shape = context->GetOutputShape(output_index);
    OPS_LOG_E_IF_NULL(context, output_shape, return ge::GRAPH_FAILED);
    output_shape->SetDimNum(input_shape->GetDimNum());
    for (size_t dim = 0; dim < input_shape->GetDimNum(); ++dim) {
        output_shape->SetDim(dim, input_shape->GetDim(dim));
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace

static ge::graphStatus InferShapeDsaLookup(gert::InferShapeContext* context)
{
    OPS_ERR_IF(context == nullptr, OPS_LOG_E("DsaLookup", "InferShapeContext is nullptr."),
               return ge::GRAPH_FAILED);

    const gert::Shape* query_shape = context->GetInputShape(TOPK_TOKEN_POSITIONS_INPUT);
    OPS_LOG_E_IF_NULL(context, query_shape, return ge::GRAPH_FAILED);
    gert::Shape* out_shape = context->GetOutputShape(RESIDENT_SLOTS_OUTPUT);
    OPS_LOG_E_IF_NULL(context, out_shape, return ge::GRAPH_FAILED);

    out_shape->SetDimNum(query_shape->GetDimNum());
    for (size_t dim = 0; dim < query_shape->GetDimNum(); ++dim) {
        out_shape->SetDim(dim, query_shape->GetDim(dim));
    }
    gert::Shape* miss_shape = context->GetOutputShape(MISS_MASK_OUTPUT);
    OPS_LOG_E_IF_NULL(context, miss_shape, return ge::GRAPH_FAILED);
    miss_shape->SetDimNum(query_shape->GetDimNum());
    for (size_t dim = 0; dim < query_shape->GetDimNum(); ++dim) {
        miss_shape->SetDim(dim, query_shape->GetDim(dim));
    }
    gert::Shape* mapped_slot_shape =
        context->GetOutputShape(ATTENTION_SLOTS_OUTPUT);
    OPS_LOG_E_IF_NULL(context, mapped_slot_shape, return ge::GRAPH_FAILED);
    mapped_slot_shape->SetDimNum(query_shape->GetDimNum());
    for (size_t dim = 0; dim < query_shape->GetDimNum(); ++dim) {
        mapped_slot_shape->SetDim(dim, query_shape->GetDim(dim));
    }
    for (uint32_t state = 0U; state < STATE_COUNT; ++state) {
        if (CopyInputShapeToOutput(
                context, state, STATE_OUTPUT_OFFSET + state) !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto* attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED);
    const auto* tokens = attrs->GetAttrPointer<int64_t>(2U);
    const auto* stride = attrs->GetAttrPointer<int64_t>(3U);
    OPS_LOG_E_IF_NULL(context, tokens, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, stride, return ge::GRAPH_FAILED);
    const auto* mode = attrs->GetAttrPointer<int64_t>(4U);
    OPS_LOG_E_IF_NULL(context, mode, return ge::GRAPH_FAILED);
    const bool compact = (*mode & 4) != 0;
    OPS_ERR_IF(((*mode >> 3) & 3) != 0 && !compact,
               OPS_LOG_E(context->GetNodeName(), "Prediction lookup requires compact plans."),
               return ge::GRAPH_FAILED);
    if (compact) {
        miss_shape->SetDim(0, 0);
        mapped_slot_shape->SetDim(0, 0);
    }
    const int64_t widths[] = {compact ? 2096 : 16400, 2048, *stride / 128, 1, 2064};
    for (uint32_t i = 0; i < 5; ++i) {
        auto* shape = context->GetOutputShape(7U + i);
        OPS_LOG_E_IF_NULL(context, shape, return ge::GRAPH_FAILED);
        shape->SetDimNum(i == 3 ? 1 : 2);
        shape->SetDim(0, compact && i != 0 && !(i == 1 && (*mode & 64)) ? 0 : *tokens);
        if (i != 3) { shape->SetDim(1, widths[i]); }
    }

    auto* prepared = context->GetOutputShape(12U);
    OPS_LOG_E_IF_NULL(context, prepared, return ge::GRAPH_FAILED);
    prepared->SetDimNum(1);
    int64_t preparedSize = 0;
    if (*mode != 0) {
        const auto* table = context->GetInputShape(14U);
        OPS_LOG_E_IF_NULL(context, table, return ge::GRAPH_FAILED);
        preparedSize = query_shape->GetDim(0) * (2048 + 6) + *tokens * (2048 + 7 + table->GetDim(1));
        if (((*mode >> 3) & 3) == 2) { preparedSize = (preparedSize + 7) / 8 * 8 + *tokens * 1048; }
    }
    prepared->SetDim(0, preparedSize);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeDsaLookup(gert::InferDataTypeContext* context)
{
    OPS_ERR_IF(context == nullptr, OPS_LOG_E("DsaLookup", "InferDataTypeContext is nullptr."),
               return ge::GRAPH_FAILED);

    for (uint32_t i = 0; i < 5; ++i) {
        context->SetOutputDataType(7U + i, i == 0 ? ge::DT_INT16 : ge::DT_INT32);
    }
    context->SetOutputDataType(12U, ge::DT_INT32);
    context->SetOutputDataType(RESIDENT_SLOTS_OUTPUT, ge::DT_INT32);
    context->SetOutputDataType(MISS_MASK_OUTPUT, ge::DT_INT32);
    context->SetOutputDataType(ATTENTION_SLOTS_OUTPUT, ge::DT_INT32);
    for (uint32_t state = 0U; state < STATE_COUNT; ++state) {
        context->SetOutputDataType(
            STATE_OUTPUT_OFFSET + state,
            context->GetInputDataType(state));
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DsaLookup)
    .InferShape(InferShapeDsaLookup)
    .InferDataType(InferDataTypeDsaLookup);
}  // namespace ops
