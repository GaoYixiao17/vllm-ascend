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
        // ---- UB 数据通路内部描述符（不属于对外契约）----
        // io_nums[0] = 实际描述符数（host 清零，kernel 原子累加）；
        // io_nums[1] = 因 max_io 上限被丢弃的描述符数。
        // 用 int64 是为了直接作为 GetPutBatch 的 io_nums 标量输入。
        for (const auto *input : {"io_nums", "mr_ids", "block_ids", "mr_offsets", "block_lengths", "hash_table"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_INT64})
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
        this->Attr("max_io").AttrType(OPTIONAL).Int(131072);
        this->Attr("key_mr_id").AttrType(OPTIONAL).Int(0);
        this->Attr("value_mr_id").AttrType(OPTIONAL).Int(1);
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
