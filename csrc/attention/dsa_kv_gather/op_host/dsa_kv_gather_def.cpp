// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "register/op_def_registry.h"
namespace ops {
class DsaKvGather : public OpDef {
public:
    explicit DsaKvGather(const char *name) : OpDef(name) {
        for (const auto *input : {"query", "prefix", "table"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_INT32})
                .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        }
        this->Input("membership").ParamType(REQUIRED).DataType({ge::DT_INT16})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        for (const auto *input : {"key", "value"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_UINT8})
                .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        }
        for (const auto *output : {"key_out", "value_out"}) {
            this->Output(output).ParamType(REQUIRED).DataType({ge::DT_UINT8})
                .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        this->Output("ready").ParamType(REQUIRED).DataType({ge::DT_INT16})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        for (const auto *attr : {"host_k", "host_v", "host_pages", "page_size", "k_bytes", "v_bytes", "control"}) {
            this->Attr(attr).AttrType(REQUIRED).Int();
        }
        this->Attr("cores").AttrType(OPTIONAL).Int(8);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend910_93", config);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(DsaKvGather);
}
