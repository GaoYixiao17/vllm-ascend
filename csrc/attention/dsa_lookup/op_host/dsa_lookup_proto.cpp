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
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeDsaLookup(gert::InferDataTypeContext* context)
{
    OPS_ERR_IF(context == nullptr, OPS_LOG_E("DsaLookup", "InferDataTypeContext is nullptr."),
               return ge::GRAPH_FAILED);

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
