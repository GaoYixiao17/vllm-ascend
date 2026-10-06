#include "register/op_def_registry.h"

namespace ops {
class DsaLookup : public OpDef {
public:
    explicit DsaLookup(const char* name) : OpDef(name)
    {
        this->Input("token_position_to_resident_slot")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("resident_slot_to_token_position")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("free_resident_slots")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("free_list_state")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("request_pool_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("topk_token_positions")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("request_modes")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("sequence_tail_block_starts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("resident_tail_block_starts")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("plan_rows")
            .ParamType(REQUIRED).DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();

        this->Input("raw_topk")
            .ParamType(REQUIRED).DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("raw_ids")
            .ParamType(REQUIRED).DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("raw_lengths")
            .ParamType(REQUIRED).DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("raw_cumulative")
            .ParamType(REQUIRED).DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("raw_table")
            .ParamType(REQUIRED).DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();

        this->Output("resident_slots")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("miss_mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("attention_slots")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Same-name outputs describe the four mutable Torch inputs as GE
        // reference outputs.  ACLNN still exposes each state tensor once.
        this->Output("token_position_to_resident_slot")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("resident_slot_to_token_position")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("free_resident_slots")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("free_list_state")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("plan_membership")
            .ParamType(REQUIRED).DataType({ge::DT_INT16})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("plan_indices")
            .ParamType(REQUIRED).DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("plan_table")
            .ParamType(REQUIRED).DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("plan_lengths")
            .ParamType(REQUIRED).DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("plan_status")
            .ParamType(REQUIRED).DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("prepared")
            .ParamType(REQUIRED).DataType({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("num_requests").AttrType(REQUIRED).Int();
        this->Attr("mtp").AttrType(REQUIRED).Int();

        this->Attr("plan_tokens").AttrType(REQUIRED).Int();
        this->Attr("cache_stride").AttrType(REQUIRED).Int();

        this->Attr("prepare_mode").AttrType(REQUIRED).Int();
        this->Attr("write_host").AttrType(OPTIONAL).Bool(false);

        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("jitCompile.flag", "static_true");
        this->AICore().AddConfig("ascend910b", aicore_config);
        this->AICore().AddConfig("ascend910_93", aicore_config);
        this->AICore().AddConfig("ascend950", aicore_config);
    }
};

OP_ADD(DsaLookup);
}  // namespace ops
