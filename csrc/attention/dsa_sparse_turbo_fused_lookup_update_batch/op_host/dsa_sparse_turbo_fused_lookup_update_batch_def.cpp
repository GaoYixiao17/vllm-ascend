/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#include "register/op_def_registry.h"
#include <vector>

namespace ops {
namespace {

void AddInt32Input(OpDef& op, const char* name)
{
    op.Input(name)
        .ParamType(REQUIRED)
        .DataType(std::vector<ge::DataType>(16, ge::DT_INT32))
        .Format(std::vector<ge::Format>(16, ge::FORMAT_ND))
        .UnknownShapeFormat(std::vector<ge::Format>(16, ge::FORMAT_ND))
        .AutoContiguous();
}

void AddInt32Output(OpDef& op, const char* name)
{
    op.Output(name)
        .ParamType(REQUIRED)
        .DataType(std::vector<ge::DataType>(16, ge::DT_INT32))
        .Format(std::vector<ge::Format>(16, ge::FORMAT_ND))
        .UnknownShapeFormat(std::vector<ge::Format>(16, ge::FORMAT_ND));
}

void AddIntegerInput(OpDef& op, const char* name, uint32_t bit)
{
    std::vector<ge::DataType> types;
    for (uint32_t variant = 0; variant < 16; ++variant)
        types.push_back((variant & (1U << bit)) != 0 ? ge::DT_INT64 : ge::DT_INT32);
    op.Input(name).ParamType(REQUIRED)
        .DataType(types)
        .Format(std::vector<ge::Format>(16, ge::FORMAT_ND))
        .UnknownShapeFormat(std::vector<ge::Format>(16, ge::FORMAT_ND))
        .AutoContiguous();
}

}  // namespace

class DsaSparseTurboFusedLookupUpdateBatch : public OpDef {
public:
    explicit DsaSparseTurboFusedLookupUpdateBatch(const char* name) : OpDef(name)
    {
        AddInt32Input(*this, "index");
        AddInt32Input(*this, "slotToIndex");
        AddInt32Input(*this, "freeSlots");
        AddInt32Input(*this, "freeHead");
        AddIntegerInput(*this, "requestRows", 0);
        AddIntegerInput(*this, "queryStartLoc", 1);
        AddInt32Input(*this, "queryIndex");
        AddIntegerInput(*this, "queryPositions", 2);
        AddIntegerInput(*this, "verifyStarts", 3);
        AddInt32Input(*this, "tailStarts");
        AddInt32Output(*this, "mappedIndices");
        AddInt32Output(*this, "missMask");
        this->Output("membership").ParamType(REQUIRED)
            .DataType(std::vector<ge::DataType>(16, ge::DT_INT16)).Format(std::vector<ge::Format>(16, ge::FORMAT_ND))
            .UnknownShapeFormat(std::vector<ge::Format>(16, ge::FORMAT_ND));
        AddInt32Output(*this, "attentionTopk");
        AddInt32Output(*this, "queryTable");
        AddInt32Output(*this, "queryInfo");
        AddInt32Output(*this, "queryHostTable");
        AddInt32Output(*this, "queryCount");
        this->Attr("req_num").AttrType(REQUIRED).Int();
        this->Attr("block_size").AttrType(REQUIRED).Int();
        this->Attr("is_mtp").AttrType(REQUIRED).Int();
        this->Attr("prepare_plan").AttrType(OPTIONAL).Bool(false);
        this->Attr("write_host").AttrType(OPTIONAL).Bool(false);

        this->AICore().AddConfig("ascend910_93");
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(DsaSparseTurboFusedLookupUpdateBatch);

}  // namespace ops
