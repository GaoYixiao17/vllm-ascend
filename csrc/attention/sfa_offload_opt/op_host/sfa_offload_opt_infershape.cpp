#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>

#include "error/ops_error.h"

namespace ops {
namespace {

constexpr uint32_t IN_QUERY = 0U;
constexpr uint32_t OUT_ATTENTION = 0U;
constexpr uint32_t OUT_SOFTMAX_MAX = 1U;
constexpr uint32_t OUT_SOFTMAX_SUM = 2U;
constexpr int64_t SFA_NOPE_DIM = 512;

inline void CopyShape(const gert::Shape* in, gert::Shape* out)
{
    out->SetDimNum(in->GetDimNum());
    for (size_t dim = 0; dim < in->GetDimNum(); ++dim) {
        out->SetDim(dim, in->GetDim(dim));
    }
}
}

static ge::graphStatus InferShapeSfaOffloadOpt(gert::InferShapeContext* context)
{
    OPS_ERR_IF(context == nullptr,
               OPS_LOG_E("SfaOffloadOpt", "InferShapeContext is nullptr."),
               return ge::GRAPH_FAILED);

    const gert::Shape* query_shape = context->GetInputShape(IN_QUERY);
    OPS_LOG_E_IF_NULL(context, query_shape, return ge::GRAPH_FAILED);

    gert::Shape* attention_shape = context->GetOutputShape(OUT_ATTENTION);
    OPS_LOG_E_IF_NULL(context, attention_shape, return ge::GRAPH_FAILED);

    CopyShape(query_shape, attention_shape);
    const size_t dim_num = attention_shape->GetDimNum();
    if (dim_num >= 1U) {
        attention_shape->SetDim(dim_num - 1U, SFA_NOPE_DIM);
    }

    gert::Shape* softmax_max_shape = context->GetOutputShape(OUT_SOFTMAX_MAX);
    gert::Shape* softmax_sum_shape = context->GetOutputShape(OUT_SOFTMAX_SUM);
    OPS_LOG_E_IF_NULL(context, softmax_max_shape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, softmax_sum_shape, return ge::GRAPH_FAILED);
    softmax_max_shape->SetDimNum(1U);
    softmax_max_shape->SetDim(0, 0);
    softmax_sum_shape->SetDimNum(1U);
    softmax_sum_shape->SetDim(0, 0);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeSfaOffloadOpt(gert::InferDataTypeContext* context)
{
    OPS_ERR_IF(context == nullptr,
               OPS_LOG_E("SfaOffloadOpt", "InferDataTypeContext is nullptr."),
               return ge::GRAPH_FAILED);
    context->SetOutputDataType(OUT_ATTENTION, context->GetInputDataType(IN_QUERY));
    context->SetOutputDataType(OUT_SOFTMAX_MAX, ge::DT_FLOAT);
    context->SetOutputDataType(OUT_SOFTMAX_SUM, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SfaOffloadOpt)
    .InferShape(InferShapeSfaOffloadOpt)
    .InferDataType(InferDataTypeSfaOffloadOpt);
}
