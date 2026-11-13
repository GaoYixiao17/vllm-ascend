#include "dsa_lookup_tiling.h"

#include <algorithm>
#include <limits>

#include "error/ops_error.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr uint32_t TOKEN_POSITION_TO_RESIDENT_SLOT_INPUT = 0U;
constexpr uint32_t RESIDENT_SLOT_TO_TOKEN_POSITION_INPUT = 1U;
constexpr uint32_t FREE_RESIDENT_SLOTS_INPUT = 2U;
constexpr uint32_t FREE_LIST_STATE_INPUT = 3U;
constexpr uint32_t REQUEST_POOL_INDICES_INPUT = 4U;
constexpr uint32_t TOPK_TOKEN_POSITIONS_INPUT = 5U;
constexpr uint32_t REQUEST_MODES_INPUT = 6U;
constexpr uint32_t SEQUENCE_TAIL_BLOCK_STARTS_INPUT = 7U;
constexpr uint32_t RESIDENT_TAIL_BLOCK_STARTS_INPUT = 8U;
constexpr uint32_t RESIDENT_SLOTS_OUTPUT = 0U;
constexpr uint32_t MISS_MASK_OUTPUT = 1U;
constexpr uint32_t ATTENTION_SLOTS_OUTPUT = 2U;
constexpr uint32_t ATTR_NUM_REQUESTS = 0U;
constexpr uint32_t ATTR_MTP = 1U;
constexpr int64_t QUERY_WIDTH = 2 * 1024;
// 几何随 mtp 派生：Q = mtp + 1，free 总量 = Q × 2048，槽总量 = 8192 + free 总量。
// resident 与每行 free 是固定不变量；其余宽度由 tiling 从 mtp 属性算出并与输入张量
// 实际 shape 核对一致后透传给 kernel。
constexpr int64_t RESIDENT_SLOT_COUNT = 8 * 1024;
constexpr int64_t FREE_SLOT_PER_ROW = 2 * 1024;
constexpr int64_t FREE_HEAD_SEG_STRIDE = 16;  // 每段 head 独占一个 64B cache line
constexpr int64_t INDEX_TILE_LEN = 16 * 1024;  // lookup 阶段 2 整表载入 UB 的 tile 上限
constexpr int64_t MAX_INDEX_WIDTH = 1024 * 1024;

bool IsPlainStorageFormat(ge::Format storage_format)
{
    const auto primary_format = static_cast<ge::Format>(
        ge::GetPrimaryFormat(storage_format));
    return primary_format == ge::FORMAT_ND ||
           primary_format == ge::FORMAT_NCHW;
}

static ge::graphStatus CheckTensorContract(
    gert::TilingContext* context,
    uint32_t tensor_index,
    const char* tensor_name,
    bool is_output,
    size_t expected_rank,
    const gert::StorageShape*& storage_shape)
{
    const auto* desc = is_output ? context->GetOutputDesc(tensor_index)
                                 : context->GetInputDesc(tensor_index);
    OPS_ERR_IF(desc == nullptr,
               OPS_LOG_E(context->GetNodeName(),
                         "%s descriptor is nullptr.",
                         tensor_name),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(desc->GetDataType() != ge::DT_INT32,
               OPS_LOG_E(context->GetNodeName(),
                         "%s must have int32 dtype.",
                         tensor_name),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        !IsPlainStorageFormat(desc->GetStorageFormat()),
        OPS_LOG_E(context->GetNodeName(),
                  "%s must use plain ND/NCHW storage.",
                  tensor_name),
        return ge::GRAPH_FAILED);

    storage_shape = is_output ? context->GetOutputShape(tensor_index)
                              : context->GetInputShape(tensor_index);
    OPS_ERR_IF(storage_shape == nullptr,
               OPS_LOG_E(context->GetNodeName(),
                         "%s storage shape is nullptr.",
                         tensor_name),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(storage_shape->GetStorageShape().GetDimNum() != expected_rank,
               OPS_LOG_E(context->GetNodeName(),
                         "%s rank must be %zu.",
                         tensor_name,
                         expected_rank),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckContracts(gert::TilingContext* context,
                                      int64_t num_requests,
                                      int64_t slot_count,
                                      int64_t free_slot_count,
                                      int64_t free_head_stride,
                                      uint32_t& pool_capacity,
                                      uint32_t& index_width, bool compact)
{
    const gert::StorageShape* token_position_to_resident_slot_shape = nullptr;
    const gert::StorageShape* resident_slot_to_token_position_shape = nullptr;
    const gert::StorageShape* free_resident_slots_shape = nullptr;
    const gert::StorageShape* free_list_state_shape = nullptr;
    const gert::StorageShape* request_pool_indices_shape = nullptr;
    const gert::StorageShape* topk_token_positions_shape = nullptr;
    const gert::StorageShape* request_modes_shape = nullptr;
    const gert::StorageShape* sequence_tail_block_starts_shape = nullptr;
    const gert::StorageShape* resident_tail_block_starts_shape = nullptr;
    const gert::StorageShape* resident_slots_shape = nullptr;
    const gert::StorageShape* miss_mask_shape = nullptr;
    const gert::StorageShape* attention_slots_shape = nullptr;

    OPS_ERR_IF(
        CheckTensorContract(context,
                            TOKEN_POSITION_TO_RESIDENT_SLOT_INPUT,
                            "token_position_to_resident_slot",
                            false,
                            2U,
                            token_position_to_resident_slot_shape) != ge::GRAPH_SUCCESS ||
            CheckTensorContract(context,
                                RESIDENT_SLOT_TO_TOKEN_POSITION_INPUT,
                                "resident_slot_to_token_position",
                                false,
                                2U,
                                resident_slot_to_token_position_shape) != ge::GRAPH_SUCCESS ||
            CheckTensorContract(context,
                                FREE_RESIDENT_SLOTS_INPUT,
                                "free_resident_slots",
                                false,
                                2U,
                                free_resident_slots_shape) != ge::GRAPH_SUCCESS ||
            CheckTensorContract(context,
                                FREE_LIST_STATE_INPUT,
                                "free_list_state",
                                false,
                                2U,
                                free_list_state_shape) != ge::GRAPH_SUCCESS ||
            CheckTensorContract(context,
                                REQUEST_POOL_INDICES_INPUT,
                                "request_pool_indices",
                                false,
                                1U,
                                request_pool_indices_shape) !=
                ge::GRAPH_SUCCESS ||
            CheckTensorContract(context,
                                TOPK_TOKEN_POSITIONS_INPUT,
                                "topk_token_positions",
                                false,
                                2U,
                                topk_token_positions_shape) != ge::GRAPH_SUCCESS ||
            CheckTensorContract(context,
                                REQUEST_MODES_INPUT,
                                "request_modes",
                                false,
                                1U,
                                request_modes_shape) != ge::GRAPH_SUCCESS ||
            CheckTensorContract(context,
                                SEQUENCE_TAIL_BLOCK_STARTS_INPUT,
                                "sequence_tail_block_starts",
                                false,
                                1U,
                                sequence_tail_block_starts_shape) !=
                ge::GRAPH_SUCCESS ||
            CheckTensorContract(context,
                                RESIDENT_TAIL_BLOCK_STARTS_INPUT,
                                "resident_tail_block_starts",
                                false,
                                1U,
                                resident_tail_block_starts_shape) !=
                ge::GRAPH_SUCCESS ||
            CheckTensorContract(context,
                                RESIDENT_SLOTS_OUTPUT,
                                "resident_slots",
                                true,
                                2U,
                                resident_slots_shape) != ge::GRAPH_SUCCESS ||
            CheckTensorContract(context,
                                MISS_MASK_OUTPUT,
                                "miss_mask",
                                true,
                                2U,
                                miss_mask_shape) != ge::GRAPH_SUCCESS ||
            CheckTensorContract(context,
                                ATTENTION_SLOTS_OUTPUT,
                                "attention_slots",
                                true,
                                2U,
                                attention_slots_shape) !=
                ge::GRAPH_SUCCESS,
        OPS_LOG_E(context->GetNodeName(), "Tensor contract check failed."),
        return ge::GRAPH_FAILED);

    const gert::Shape& token_position_to_resident_slot =
        token_position_to_resident_slot_shape->GetStorageShape();
    const gert::Shape& resident_slot_to_token_position =
        resident_slot_to_token_position_shape->GetStorageShape();
    const gert::Shape& free_resident_slots = free_resident_slots_shape->GetStorageShape();
    const gert::Shape& free_list_state = free_list_state_shape->GetStorageShape();
    const gert::Shape& request_pool_indices =
        request_pool_indices_shape->GetStorageShape();
    const gert::Shape& topk_token_positions = topk_token_positions_shape->GetStorageShape();
    const gert::Shape& request_modes = request_modes_shape->GetStorageShape();
    const gert::Shape& sequence_tail_block_starts =
        sequence_tail_block_starts_shape->GetStorageShape();
    const gert::Shape& resident_tail_block_starts =
        resident_tail_block_starts_shape->GetStorageShape();
    const gert::Shape& resident_slots = resident_slots_shape->GetStorageShape();
    const gert::Shape& miss_mask = miss_mask_shape->GetStorageShape();
    const gert::Shape& attention_slots =
        attention_slots_shape->GetStorageShape();

    const int64_t capacity = token_position_to_resident_slot.GetDim(0);
    OPS_ERR_IF(
        capacity <= 0 ||
            capacity >
                static_cast<int64_t>(
                    std::numeric_limits<uint32_t>::max()),
        OPS_LOG_E(context->GetNodeName(),
                  "pool_capacity must be in [1, UINT32_MAX]."),
        return ge::GRAPH_FAILED);
    const int64_t width = token_position_to_resident_slot.GetDim(1);
    OPS_ERR_IF(width < INDEX_TILE_LEN || width > MAX_INDEX_WIDTH ||
                   width % INDEX_TILE_LEN != 0,
               OPS_LOG_E(context->GetNodeName(),
                         "token_position_to_resident_slot must be "
                         "[pool_capacity, index_width], where index_width is "
                         "16K-aligned and no greater than 1M."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(resident_slot_to_token_position.GetDim(0) != capacity ||
                   resident_slot_to_token_position.GetDim(1) != slot_count,
               OPS_LOG_E(context->GetNodeName(),
                         "resident_slot_to_token_position width must equal 8192 + (mtp+1)*2048."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(free_resident_slots.GetDim(0) != capacity ||
                   free_resident_slots.GetDim(1) != free_slot_count,
               OPS_LOG_E(context->GetNodeName(),
                         "free_resident_slots width must equal (mtp+1)*2048."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(free_list_state.GetDim(0) != capacity ||
                   free_list_state.GetDim(1) != free_head_stride,
               OPS_LOG_E(context->GetNodeName(),
                         "free_list_state width must equal (mtp+1)*2*16."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(request_pool_indices.GetDim(0) != num_requests,
               OPS_LOG_E(context->GetNodeName(),
                         "request_pool_indices size must equal num_requests."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(topk_token_positions.GetDim(0) != num_requests ||
                   topk_token_positions.GetDim(1) != QUERY_WIDTH,
               OPS_LOG_E(context->GetNodeName(),
                         "topk_token_positions must be [num_requests, 2K]."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(request_modes.GetDim(0) != num_requests ||
                   sequence_tail_block_starts.GetDim(0) != num_requests ||
                   resident_tail_block_starts.GetDim(0) != num_requests,
               OPS_LOG_E(context->GetNodeName(),
                         "row metadata sizes must equal num_requests."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(resident_slots.GetDim(0) != num_requests ||
                   resident_slots.GetDim(1) != QUERY_WIDTH ||
                   miss_mask.GetDim(0) != (compact ? 0 : num_requests) ||
                   miss_mask.GetDim(1) != QUERY_WIDTH ||
                   attention_slots.GetDim(0) != (compact ? 0 : num_requests) ||
                   attention_slots.GetDim(1) != QUERY_WIDTH,
               OPS_LOG_E(context->GetNodeName(),
                         "outputs must be [num_requests, 2K]."),
               return ge::GRAPH_FAILED);

    pool_capacity = static_cast<uint32_t>(capacity);
    index_width = static_cast<uint32_t>(width);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

static ge::graphStatus DsaLookupTilingFunc(gert::TilingContext* context)
{
    OPS_ERR_IF(context == nullptr, OPS_LOG_E("DsaLookup", "TilingContext is nullptr."),
               return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED);
    const int64_t* req_num_attr = attrs->GetAttrPointer<int64_t>(ATTR_NUM_REQUESTS);
    OPS_LOG_E_IF_NULL(context, req_num_attr, return ge::GRAPH_FAILED);
    OPS_ERR_IF(*req_num_attr <= 0 ||
                   *req_num_attr >
                       static_cast<int64_t>(
                           std::numeric_limits<uint32_t>::max()),
               OPS_LOG_E(context->GetNodeName(),
                         "num_requests must be in [1, UINT32_MAX]."),
               return ge::GRAPH_FAILED);

    const int64_t* mtp_attr = attrs->GetAttrPointer<int64_t>(ATTR_MTP);
    OPS_LOG_E_IF_NULL(context, mtp_attr, return ge::GRAPH_FAILED);
    OPS_ERR_IF(*mtp_attr < 0 || *mtp_attr > 3,
               OPS_LOG_E(context->GetNodeName(),
                         "mtp must be in [0, 3] (Q = mtp+1 <= 4; lookup 阶段 2 "
                         "整表载入 16K UB tile，slot 总量 8192+Q*2048 须 <= 16384)."),
               return ge::GRAPH_FAILED);

    const auto* prepare_mode = attrs->GetAttrPointer<int64_t>(4U);
    OPS_LOG_E_IF_NULL(context, prepare_mode, return ge::GRAPH_FAILED);
    OPS_ERR_IF((*prepare_mode & ~int64_t(0x5f)) != 0,
               OPS_LOG_E(context->GetNodeName(), "Unknown Lookup preparation bits."), return ge::GRAPH_FAILED);
    const int64_t preparation = *prepare_mode & 7;
    const int64_t lookup_phase = (*prepare_mode >> 3) & 3;
    const bool emit_misses = (*prepare_mode & 64) != 0;
    OPS_ERR_IF(emit_misses && ((*prepare_mode & 4) == 0 || lookup_phase != 0),
               OPS_LOG_E(context->GetNodeName(), "Miss export requires compact NORMAL Lookup."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((preparation != 0 && preparation != 1 && preparation != 2 &&
                    preparation != 5 && preparation != 6) ||
                   lookup_phase < 0 || lookup_phase > 2,
               OPS_LOG_E(context->GetNodeName(), "Invalid preparation mode."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(lookup_phase != 0 && preparation == 0,
               OPS_LOG_E(context->GetNodeName(),
                         "Prediction lookup requires prepared plan metadata."),
               return ge::GRAPH_FAILED);
    const bool compact = (preparation & 4) != 0;
    OPS_ERR_IF(lookup_phase != 0 && !compact,
               OPS_LOG_E(context->GetNodeName(), "Prediction lookup requires compact plans."),
               return ge::GRAPH_FAILED);

    // Q = mtp + 1；free 总量 = Q × 2048；槽总量 = 8192 + free 总量。
    const int64_t rows_per_request = *mtp_attr + 1;
    OPS_ERR_IF(*req_num_attr % rows_per_request != 0,
               OPS_LOG_E(context->GetNodeName(),
                         "num_requests query rows must be divisible by mtp+1."),
               return ge::GRAPH_FAILED);
    const int64_t free_slot_count = rows_per_request * FREE_SLOT_PER_ROW;
    const int64_t slot_count = RESIDENT_SLOT_COUNT + free_slot_count;
    const int64_t free_head_stride = rows_per_request * 2 * FREE_HEAD_SEG_STRIDE;

    uint32_t pool_capacity = 0U;
    uint32_t index_width = 0U;
    OPS_ERR_IF(CheckContracts(context, *req_num_attr, slot_count, free_slot_count,
                              free_head_stride, pool_capacity, index_width, compact) !=
                   ge::GRAPH_SUCCESS,
               OPS_LOG_E(context->GetNodeName(),
                         "Public tensor contract validation failed."),
               return ge::GRAPH_FAILED);

    fe::PlatFormInfos* platform_info = context->GetPlatformInfo();
    OPS_LOG_E_IF_NULL(context, platform_info, return ge::GRAPH_FAILED);
    auto ascendc_platform = platform_ascendc::PlatformAscendC(platform_info);
    uint32_t aiv_num = ascendc_platform.GetCoreNumAiv();
    OPS_ERR_IF(aiv_num == 0, OPS_LOG_E(context->GetNodeName(), "AIV core count is 0."),
               return ge::GRAPH_FAILED);

    const auto* plan_tokens = attrs->GetAttrPointer<int64_t>(2U);
    const auto* cache_stride = attrs->GetAttrPointer<int64_t>(3U);
    OPS_LOG_E_IF_NULL(context, plan_tokens, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, cache_stride, return ge::GRAPH_FAILED);
    OPS_ERR_IF(*plan_tokens < 0 || *plan_tokens > *req_num_attr ||
                   (*plan_tokens > 0 && (*cache_stride < slot_count + rows_per_request ||
                    *cache_stride >= 32768 || *cache_stride % 128 != 0)),
               OPS_LOG_E(context->GetNodeName(), "Invalid external plan geometry."),
               return ge::GRAPH_FAILED);
    const gert::StorageShape* plan_rows = nullptr;
    OPS_ERR_IF(CheckTensorContract(context, 9U, "plan_rows", false, 1U, plan_rows) != ge::GRAPH_SUCCESS ||
                   plan_rows->GetStorageShape().GetDim(0) != *req_num_attr,
               OPS_LOG_E(context->GetNodeName(), "plan_rows must have num_requests entries."),
               return ge::GRAPH_FAILED);
    const int64_t widths[] = {compact ? 2096 : 16400, 2048, *cache_stride / 128, 1, 2064};
    for (uint32_t i = 0; i < 5; ++i) {
        const auto* shape = context->GetOutputShape(7U + i);
        const auto* desc = context->GetOutputDesc(7U + i);
        OPS_ERR_IF(shape == nullptr || desc == nullptr,
                   OPS_LOG_E(context->GetNodeName(), "Missing external plan output."), return ge::GRAPH_FAILED);
        const auto& dims = shape->GetStorageShape();
        OPS_ERR_IF(desc->GetDataType() != (i == 0 ? ge::DT_INT16 : ge::DT_INT32) ||
                       dims.GetDimNum() != (i == 3 ? 1U : 2U) || dims.GetDim(0) != (compact && i != 0 && !(i == 1 && emit_misses) ? 0 : *plan_tokens) ||
                       (i != 3 && dims.GetDim(1) != widths[i]),
                   OPS_LOG_E(context->GetNodeName(), "Invalid external plan output shape or dtype."),
                   return ge::GRAPH_FAILED);
    }
    DsaLookupTilingData tiling;
    uint32_t columns = 0, idWordStride = 1;
    if (preparation != 0) {
        const int64_t requests = *req_num_attr / rows_per_request;
        const gert::StorageShape* shape = nullptr;
        for (uint32_t i = 10; i < 15; ++i) {
            const bool matrix = i == 10 || i == 14;
            OPS_ERR_IF(CheckTensorContract(context, i, "raw input", false, matrix ? 2U : 1U, shape)
                       != ge::GRAPH_SUCCESS, OPS_LOG_E(context->GetNodeName(), "Invalid raw input."),
                       return ge::GRAPH_FAILED);
            const auto& dims = shape->GetStorageShape();
            OPS_ERR_IF((dims.GetDim(0) != (i == 10 ? *plan_tokens : requests) &&
                        !(i == 11 && dims.GetDim(0) == 2 * requests)) ||
                       (i == 10 && dims.GetDim(1) != 2048),
                       OPS_LOG_E(context->GetNodeName(), "Invalid raw input geometry."), return ge::GRAPH_FAILED);
            if (i == 11) { idWordStride = dims.GetDim(0) / requests; }
            if (i == 14) {
                OPS_ERR_IF(dims.GetDim(1) <= 0 || dims.GetDim(1) > 131072,
                           OPS_LOG_E(context->GetNodeName(), "Invalid raw table width."), return ge::GRAPH_FAILED);
                columns = static_cast<uint32_t>(dims.GetDim(1));
            }
        }
    }
    const gert::StorageShape* prepared = nullptr;
    const int64_t baseSize = *req_num_attr * (2048 + 6) + *plan_tokens * (2048 + 7 + columns);
    const int64_t preparedSize = preparation == 0 ? 0 :
        (lookup_phase == 2 ? (baseSize + 7) / 8 * 8 + *plan_tokens * 1048 : baseSize);
    OPS_ERR_IF(CheckTensorContract(context, 12U, "prepared", true, 1U, prepared) != ge::GRAPH_SUCCESS ||
               prepared->GetStorageShape().GetDim(0) != preparedSize,
               OPS_LOG_E(context->GetNodeName(), "Invalid preparation output."), return ge::GRAPH_FAILED);
    const auto* write_host = attrs->GetAttrPointer<bool>(5U);
    tiling.set_writeHost(write_host != nullptr && *write_host ? 1U : 0U);
    tiling.set_prepareMode(static_cast<uint32_t>(*prepare_mode));
    tiling.set_tableColumns(columns);
    tiling.set_idWordStride(idWordStride);
    tiling.set_planTokens(static_cast<uint32_t>(*plan_tokens));
    tiling.set_cacheStride(static_cast<uint32_t>(*cache_stride));
    uint32_t num_requests = static_cast<uint32_t>(*req_num_attr);
    tiling.set_numRequests(num_requests);
    tiling.set_poolCapacity(pool_capacity);
    tiling.set_indexWidth(index_width);
    tiling.set_rowsPerRequest(static_cast<uint32_t>(rows_per_request));
    tiling.set_slotCount(static_cast<uint32_t>(slot_count));
    tiling.set_freeSlotCount(static_cast<uint32_t>(free_slot_count));
    tiling.set_freeHeadStride(static_cast<uint32_t>(free_head_stride));
    uint32_t rows_per_group = static_cast<uint32_t>(rows_per_request);
    const uint64_t rows = num_requests;
    const bool is_ascend950 = ascendc_platform.GetSocVersion() ==
        platform_ascendc::SocVersion::ASCEND950;
    OPS_ERR_IF(emit_misses && !is_ascend950,
               OPS_LOG_E(context->GetNodeName(), "Miss export currently requires Ascend950."), return ge::GRAPH_FAILED);
    if (!is_ascend950 && lookup_phase == 0 && rows * 2U <= aiv_num) {
        // Small batches need row parallelism before sharing index reads is
        // useful. Keep groups inside one request and preserve its existing
        // row/half free-list segments and allocation order. Maintain rebuilds
        // those segments in ascending, disjoint physical-slot ranges.
        rows_per_group = 1U;
    }
    tiling.set_rowsPerGroup(rows_per_group);
    const uint64_t group_count = rows / rows_per_group;
    // 4 路（一个 (row,half) 由两个 block 均分）的硬前提：
    //   * 必须是预载模式（descriptor 的 16B 复位被挪进 Prepare，依赖它末尾的
    //     grid SyncAll —— 见 dsa_lookup.cpp 的同段注释）；
    //   * 只在 NORMAL：PREDICT 要逐 request 快照、RECONCILE 要独占 free 段；
    //   * Q >= 2：free 段才被 maintain 按「低组/高组」二分（mtp==0 没有 split）；
    //   * rows*4 <= aiv：大 batch 退回 2 路是纯性能选择（A3 实测强开 4 路 +18.9%）；
    //   * A3 还要求 rows_per_group == 1（上面 rows*2<=aiv 的档已自动满足），
    //     避免「行组 × sub」两个维度交叉改 ProcessHalf。
    const bool four_way = lookup_phase == 0 && preparation != 0 &&
        rows_per_request >= 2 && rows * 4U <= static_cast<uint64_t>(aiv_num) &&
        (is_ascend950 || rows_per_group == 1U);
    tiling.set_subCount(four_way ? 2U : 1U);
    // Prediction/reconciliation retain a single owner for the complete
    // request. A5 retains the existing flattened row/half geometry.
    const uint64_t jobs = (is_ascend950 ? rows : group_count) * (four_way ? 4U : 2U);
    context->SetBlockDim(static_cast<uint32_t>(std::min(jobs, static_cast<uint64_t>(aiv_num))));
    if (is_ascend950 && (preparation != 0 || lookup_phase == 2)) {
        // Reconciliation publishes request-owned metadata before flattened
        // readers on other cores. Its SyncAll requires synchronous scheduling.
        context->SetScheduleMode(1);
    }

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

struct DsaLookupCompileInfo {};

static ge::graphStatus TilingParseForDsaLookup(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DsaLookup)
    .Tiling(DsaLookupTilingFunc)
    .TilingParse<DsaLookupCompileInfo>(TilingParseForDsaLookup);
}  // namespace optiling
