/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#include "dsa_sparse_turbo_lookup_update_batch_sim_tiling.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include "log/ops_log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {

constexpr uint32_t kIndex = 0;
constexpr uint32_t kSlotToIndex = 1;
constexpr uint32_t kFreeSlots = 2;
constexpr uint32_t kFreeHead = 3;
constexpr uint32_t kReqPoolEntries = 4;
constexpr uint32_t kQueryStartLoc = 5;
constexpr uint32_t kQueryIndex = 6;
constexpr uint32_t kQueryPositions = 7;
constexpr uint32_t kTailStarts = 8;
constexpr uint32_t kSlotOut = 0;
constexpr uint32_t kMissOut = 1;
constexpr uint32_t kReqNumAttr = 0;
constexpr uint32_t kBlockSizeAttr = 1;

constexpr int64_t kSlotCount = 10 * 1024;
constexpr int64_t kFreeSlotCount = 2 * 1024;
constexpr int64_t kQueryWidth = 2 * 1024;
constexpr int64_t kFreeHeadStride = 16;
constexpr uint64_t kA3UserWorkspaceBytes = DSA_SPARSE_TURBO_SIM_A3_WORKSPACE_BYTES;

bool GetInputOneDim(
    gert::TilingContext* context,
    uint32_t input_index,
    const char* input_name,
    int64_t& dim0)
{
    const gert::StorageShape* shape =
        context->GetInputShape(input_index);
    if (shape == nullptr) {
        OPS_LOG_E(context->GetNodeName(), "%s shape is null.",
                  input_name);
        return false;
    }
    const auto& storage_shape = shape->GetStorageShape();
    if (storage_shape.GetDimNum() != 1) {
        OPS_LOG_E(context->GetNodeName(), "%s must be rank 1.",
                  input_name);
        return false;
    }
    dim0 = storage_shape.GetDim(0);
    return dim0 > 0;
}

bool GetInputTwoDims(
    gert::TilingContext* context,
    uint32_t input_index,
    const char* input_name,
    int64_t& dim0,
    int64_t& dim1)
{
    const gert::StorageShape* shape =
        context->GetInputShape(input_index);
    if (shape == nullptr) {
        OPS_LOG_E(context->GetNodeName(), "%s shape is null.",
                  input_name);
        return false;
    }
    const auto& storage_shape = shape->GetStorageShape();
    if (storage_shape.GetDimNum() != 2) {
        OPS_LOG_E(context->GetNodeName(), "%s must be rank 2.",
                  input_name);
        return false;
    }
    dim0 = storage_shape.GetDim(0);
    dim1 = storage_shape.GetDim(1);
    return dim0 > 0 && dim1 > 0;
}

bool GetOutputTwoDims(
    gert::TilingContext* context,
    uint32_t output_index,
    const char* output_name,
    int64_t& dim0,
    int64_t& dim1)
{
    const gert::StorageShape* shape =
        context->GetOutputShape(output_index);
    if (shape == nullptr) {
        OPS_LOG_E(context->GetNodeName(), "%s shape is null.",
                  output_name);
        return false;
    }
    const auto& storage_shape = shape->GetStorageShape();
    if (storage_shape.GetDimNum() != 2) {
        OPS_LOG_E(context->GetNodeName(), "%s must be rank 2.",
                  output_name);
        return false;
    }
    dim0 = storage_shape.GetDim(0);
    dim1 = storage_shape.GetDim(1);
    return dim0 > 0 && dim1 > 0;
}

bool RequireInputShape(
    gert::TilingContext* context,
    uint32_t input_index,
    const char* input_name,
    int64_t expected0,
    int64_t expected1)
{
    int64_t actual0 = 0;
    int64_t actual1 = 0;
    if (!GetInputTwoDims(
            context, input_index, input_name, actual0, actual1)) {
        return false;
    }
    if (actual0 != expected0 || actual1 != expected1) {
        OPS_LOG_E(
            context->GetNodeName(),
            "%s has shape [%ld, %ld], expected [%ld, %ld].",
            input_name, actual0, actual1, expected0, expected1);
        return false;
    }
    return true;
}

bool RequireOutputShape(
    gert::TilingContext* context,
    uint32_t output_index,
    const char* output_name,
    int64_t expected0,
    int64_t expected1)
{
    int64_t actual0 = 0;
    int64_t actual1 = 0;
    if (!GetOutputTwoDims(
            context, output_index, output_name, actual0, actual1)) {
        return false;
    }
    if (actual0 != expected0 || actual1 != expected1) {
        OPS_LOG_E(
            context->GetNodeName(),
            "%s has shape [%ld, %ld], expected [%ld, %ld].",
            output_name, actual0, actual1, expected0, expected1);
        return false;
    }
    return true;
}

}  // namespace

namespace optiling {

static ge::graphStatus DsaSparseTurboLookupUpdateBatchSimTilingFunc(
    gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OPS_LOG_E(context->GetNodeName(), "attrs is null.");
        return ge::GRAPH_FAILED;
    }
    const int64_t* req_num_attr =
        attrs->GetAttrPointer<int64_t>(kReqNumAttr);
    if (req_num_attr == nullptr || *req_num_attr <= 0 ||
        static_cast<uint64_t>(*req_num_attr) >
            std::numeric_limits<uint32_t>::max()) {
        OPS_LOG_E(context->GetNodeName(),
                  "reqNum must fit a positive uint32.");
        return ge::GRAPH_FAILED;
    }
    const int64_t req_num = *req_num_attr;
    const int64_t* block_size_attr = attrs->GetAttrPointer<int64_t>(kBlockSizeAttr);
    if (block_size_attr == nullptr || *block_size_attr <= 0 ||
        *block_size_attr > std::numeric_limits<int32_t>::max()) {
        OPS_LOG_E(context->GetNodeName(), "blockSize must fit a positive int32.");
        return ge::GRAPH_FAILED;
    }
    const int64_t block_size = *block_size_attr;

    int64_t pool_capacity = 0;
    int64_t index_width = 0;
    if (!GetInputTwoDims(
            context, kIndex, "index", pool_capacity, index_width)) {
        return ge::GRAPH_FAILED;
    }
    if (index_width < kSlotCount || req_num > pool_capacity ||
        pool_capacity > std::numeric_limits<uint32_t>::max() ||
        index_width > std::numeric_limits<uint32_t>::max()) {
        OPS_LOG_E(context->GetNodeName(),
                  "index shape or reqNum is invalid.");
        return ge::GRAPH_FAILED;
    }

    int64_t req_entries = 0;
    int64_t query_offsets = 0;
    int64_t query_num = 0;
    int64_t query_width = 0;
    if (!GetInputOneDim(
            context, kReqPoolEntries, "reqPoolEntries",
            req_entries) ||
        req_entries != req_num ||
        !GetInputOneDim(
            context, kQueryStartLoc, "queryStartLoc",
            query_offsets) ||
        query_offsets != req_num + 1 ||
        !GetInputTwoDims(
            context, kQueryIndex, "queryIndex",
            query_num, query_width) ||
        query_num < req_num || query_width != kQueryWidth ||
        query_num > std::numeric_limits<uint32_t>::max() ||
        !RequireInputShape(
            context, kSlotToIndex, "slotToIndex",
            pool_capacity, kSlotCount) ||
        !RequireInputShape(
            context, kFreeSlots, "freeSlots",
            pool_capacity, kFreeSlotCount) ||
        !RequireInputShape(
            context, kFreeHead, "freeHead",
            pool_capacity, kFreeHeadStride) ||
        !GetInputOneDim(context, kQueryPositions, "queryPositions", query_offsets) ||
        query_offsets != query_num ||
        !GetInputOneDim(context, kTailStarts, "tailStarts", query_offsets) ||
        query_offsets != req_num ||
        !RequireOutputShape(
            context, kSlotOut, "slotOut",
            query_num, kQueryWidth) ||
        !RequireOutputShape(
            context, kMissOut, "missOut",
            query_num, kQueryWidth)) {
        return ge::GRAPH_FAILED;
    }

    auto* platform_info = context->GetPlatformInfo();
    if (platform_info == nullptr) {
        OPS_LOG_E(context->GetNodeName(), "platform info is null.");
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platform_info);
    // OpDef/build select ascend910_93. Do not branch on the runtime SocVersion:
    // this ACLNN tiling context does not reliably report ASCEND910_93. Sim
    // always needs its A3 workspace and collective scheduling, on every call.
    const uint32_t aiv_count = platform.GetCoreNumAiv();
    if (aiv_count == 0U) {
        OPS_LOG_E(context->GetNodeName(), "No AIV core is available.");
        return ge::GRAPH_FAILED;
    }

    auto* tiling_data =
        context->GetTilingData<DsaSparseTurboLookupUpdateBatchSimTilingData>();
    if (tiling_data == nullptr) {
        OPS_LOG_E(context->GetNodeName(), "tiling data is null.");
        return ge::GRAPH_FAILED;
    }
    tiling_data->reqNum = static_cast<uint32_t>(req_num);
    tiling_data->poolCapacity = static_cast<uint32_t>(pool_capacity);
    tiling_data->queryNum = static_cast<uint32_t>(query_num);
    tiling_data->indexCapacity = static_cast<uint32_t>(index_width);
    const int64_t resident_blocks = (8192 + block_size - 1) / block_size;
    const int64_t free_blocks = (2048 + block_size - 1) / block_size;
    const int64_t replaceable_base = resident_blocks * block_size;
    const int64_t tail_base = (resident_blocks + free_blocks) * block_size;
    if (tail_base + 3 * block_size > std::numeric_limits<int32_t>::max()) {
        OPS_LOG_E(context->GetNodeName(), "hot-cache address overflows int32.");
        return ge::GRAPH_FAILED;
    }
    tiling_data->replaceableBase = static_cast<int32_t>(replaceable_base);
    tiling_data->tailBase = static_cast<int32_t>(tail_base);
    tiling_data->fallbackSlot = static_cast<int32_t>(tail_base + block_size);
    tiling_data->blockSize = static_cast<int32_t>(block_size);

    const uint64_t workspace_bytes = static_cast<uint64_t>(
        platform.GetLibApiWorkSpaceSize()) + kA3UserWorkspaceBytes;
    if (workspace_bytes > static_cast<uint64_t>(
                              std::numeric_limits<size_t>::max())) {
        OPS_LOG_E(context->GetNodeName(),
                  "workspace size overflows size_t.");
        return ge::GRAPH_FAILED;
    }
    size_t* system_workspace = context->GetWorkspaceSizes(1);
    if (system_workspace == nullptr) {
        OPS_LOG_E(context->GetNodeName(),
                  "system workspace descriptor is null.");
        return ge::GRAPH_FAILED;
    }
    system_workspace[0] = static_cast<size_t>(workspace_bytes);

    context->SetTilingKey(0);
    // Every AIV must reach the grid barriers, including reqNum == 1.
    context->SetScheduleMode(1);
    context->SetBlockDim(aiv_count);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDsaSparseTurboLookupUpdateBatchSim(
    gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DsaSparseTurboLookupUpdateBatchSim)
    .Tiling(DsaSparseTurboLookupUpdateBatchSimTilingFunc)
    .TilingParse<DsaSparseTurboLookupUpdateBatchSimCompileInfo>(
        TilingParseForDsaSparseTurboLookupUpdateBatchSim);

}  // namespace optiling
