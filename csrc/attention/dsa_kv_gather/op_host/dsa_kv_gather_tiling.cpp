// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "dsa_kv_gather_tiling.h"
#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext *context) {
    const auto *query = context->GetInputShape(0);
    const auto *table = context->GetInputShape(2);
    const auto *member = context->GetInputShape(3);
    const auto *attrs = context->GetAttrs();
    if (!query || !table || !member || !attrs) { return ge::GRAPH_FAILED; }
    auto attr = [attrs](uint32_t index) { return *attrs->GetAttrPointer<int64_t>(index); };
    const auto rows = query->GetStorageShape().GetDim(0);
    const int64_t control = attr(6), kBytes = attr(4), vBytes = attr(5);
    if (query->GetStorageShape().GetDim(1) != 2048 || rows <= 0 ||
        (control != 2080 && control != 16384) || member->GetStorageShape().GetShapeSize() != rows * (control + 16) ||
        table->GetStorageShape().GetDim(0) != rows || attr(3) <= 0 || attr(2) <= 0 ||
        kBytes <= 0 || kBytes > 4096 || vBytes < 0 || vBytes > 4096 || attr(7) <= 0) {
        return ge::GRAPH_FAILED;
    }
    DsaKvGatherTilingData data;
    data.set_rows(rows); data.set_control(control);
    data.set_columns(table->GetStorageShape().GetDim(1));
    data.set_pageSize(attr(3)); data.set_hostPages(attr(2));
    data.set_kBytes(kBytes); data.set_vBytes(vBytes);
    data.set_hotTokens(context->GetInputShape(4)->GetStorageShape().GetShapeSize() / kBytes);
    data.set_hostK(attr(0)); data.set_hostV(attr(1));
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    context->SetBlockDim(std::min({static_cast<uint32_t>(rows * 8), platform.GetCoreNumAiv(), static_cast<uint32_t>(attr(7))}));
    context->SetTilingKey(0);
    context->GetWorkspaceSizes(1)[0] = 0;
    data.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
struct CompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext *) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(DsaKvGather).Tiling(Tiling).TilingParse<CompileInfo>(Parse);
}
