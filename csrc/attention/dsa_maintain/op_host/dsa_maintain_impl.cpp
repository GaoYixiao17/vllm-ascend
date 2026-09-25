#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>

using namespace ge;

namespace ops {
namespace {
constexpr uint32_t STATE_OUTPUT_COUNT = 4U;

ge::graphStatus CopyInputShapeToOutput(gert::InferShapeContext* context, uint32_t input_index, uint32_t output_index)
{
    const gert::Shape* input_shape = context->GetInputShape(input_index);
    if (input_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* output_shape = context->GetOutputShape(output_index);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    output_shape->SetDimNum(input_shape->GetDimNum());
    for (size_t dim = 0; dim < input_shape->GetDimNum(); ++dim) {
        output_shape->SetDim(dim, input_shape->GetDim(dim));
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace

static ge::graphStatus InferShapeDsaMaintain(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    for (uint32_t i = 0; i < STATE_OUTPUT_COUNT; ++i) {
        if (CopyInputShapeToOutput(context, i, i) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeDsaMaintain(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    for (uint32_t i = 0; i < STATE_OUTPUT_COUNT; ++i) {
        context->SetOutputDataType(i, ge::DT_INT32);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DsaMaintain)
    .InferShape(InferShapeDsaMaintain)
    .InferDataType(InferDataTypeDsaMaintain);
}  // namespace ops
