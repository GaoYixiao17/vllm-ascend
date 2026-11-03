#ifndef ASU_KVQ_ENABLE
#define ASU_KVQ_ENABLE 1
#endif
#ifndef ASU_KVQ_DST_ROW_BYTES
#define ASU_KVQ_DST_ROW_BYTES 672U
#endif

#include <cstdio>
#include "sfa_offload_opt_tiling.h"
#include "asu_miss_pack_sfa_tiling.h"
#include "asu_miss_pack_sfa_tiling_impl.h"
#include "sfa_offload_opt_aux.h"
#include "../asu_kv_core/asu_mtp_geometry.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "error/ops_error.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
using namespace mps_b1_fused;

namespace {

constexpr uint32_t DESTINATION_KV_INPUT = 1U;
constexpr uint32_t DESTINATION_ROPE_INPUT = 1U;
constexpr uint32_t SPARSE_INDICES_INPUT = 3U;
constexpr uint32_t OFFLOAD_QUERY_INPUT = 9U;
constexpr uint32_t OFFLOAD_MEMBERSHIP_INPUT = 10U;
constexpr uint32_t BLOCK_TABLE_INPUT = 6U;
constexpr uint32_t HOST_BLOCK_TABLE_INPUT = 11U;
constexpr uint32_t STABLE_PREFIX_INPUT = 12U;

constexpr int64_t kSlotMaxPhysRows = 32766;

constexpr uint32_t ATTR_SCALE_VALUE = 0U;
constexpr uint32_t ATTR_LAYOUT_QUERY = 4U;
constexpr uint32_t ATTR_LAYOUT_KV = 5U;
constexpr uint32_t ATTR_ATTENTION_MODE = 9U;
constexpr uint32_t ATTR_HOST_KV_ADDRESS = 14U;
constexpr uint32_t ATTR_HOST_BLOCK_COUNT = 15U;
constexpr uint32_t ATTR_MEMBERSHIP_CONTROL_OFFSET = 16U;

constexpr size_t FUSED_WORKSPACE_BYTES = 1024U * 1024U;

// ── Step 2（s2 切核 + phaseC）的落地开关 ─────────────────────────────────────
// false：按下面的公式真正切核（生产态）。B 小时的核空转问题由它解决。
// true ：强制 nSeg=1，行为与 Step 1 逐位一致，用于出问题时的回滚门。
constexpr bool kForceSplitS2 = false;

// ── phaseC 总开关（2026-10-31 定版顺序：先关它，把 phaseB 对齐 FUSED）──────────
// false：nSeg 恒 1 ⇒ fdBytes=0、内核尾部整段 phaseC（AsuZeroLse / SyncAll / pipe->Reset /
//        InitPhaseCBuffers / AsuPhaseCMerge）在编译期消失，phaseB 与
//        fused_lookup_kvgather_sfa 的 phaseB 逐行同形。
// true ：恢复 s2 切核 + phaseC 合并（小 batch 收益待重新量化）。
// 实测依据：同一 B=1（MTP3/fp16/hit0.9）nSeg=1/2/4 = 124.0 / 134.9 / 139.8 µs ⇒
// **切核当前是负收益**（每核 s2 loop 数 = 2048/512/nSeg，nSeg=4 时只有 1 个，填不满 3 级流水）。
// 重开 phaseC 时必须同时约束 nSeg，见 kMinS2LoopsPerCore。
constexpr bool kEnablePhaseC = true;
// 每核至少要摊到的 s2 loop 数（仅 kEnablePhaseC=true 时生效）：
// 3 级流水（SFA_PRELOAD_TASK_CACHE_SIZE=3）至少要 3~4 个 loop 才不空转。
constexpr uint32_t kMinS2LoopsPerCore = 4U;
// s2 切核段数上限。**必须与 arch35 的 SFA_S2_SPLIT 同值**
// （op_kernel/arch35/sparse_flash_attention_common_arch35.h:34 `static constexpr uint32_t SFA_S2_SPLIT = 4;`）。
// host 侧不能 include device 头，故在这里复述一次；两处任一处改动都要同步。
constexpr uint32_t kSfaS2Split = 4U;
// kSplitG = true 时按 head 切两个 gHalf（mBaseSize = gSize/2）。S0/S1 阶段保持 false。
constexpr bool kSplitG = false;

constexpr int64_t ASU_SRC_ROW_BYTES = 656;

bool IsPositiveUint32(int64_t value)
{
    return value > 0 &&
           static_cast<uint64_t>(value) <=
               std::numeric_limits<uint32_t>::max();
}

bool FitsUint64Product(int64_t first, int64_t second, int64_t third)
{
    const uint64_t first_value = static_cast<uint64_t>(first);
    const uint64_t second_value = static_cast<uint64_t>(second);
    const uint64_t third_value = static_cast<uint64_t>(third);
    const uint64_t limit = std::numeric_limits<uint64_t>::max();
    return first_value <= limit / second_value &&
           first_value * second_value <= limit / third_value;
}

bool IsSupportedDtypePair(ge::DataType kv_dtype, ge::DataType rope_dtype)
{
#if ASU_KVQ_ENABLE
    // def 已在 ascend950 声明 4 组：fp16/bf16 × fp8_e4m3/int8，故 int8 需同时放行 fp16 与 bf16
    // 两种 query dtype（此前只放行 bf16，导致 (fp16, int8) 这组声明了却在 tiling 被拒）。
    return (kv_dtype == ge::DT_FLOAT16 && rope_dtype == ge::DT_FLOAT16) ||
           (kv_dtype == ge::DT_BF16 && rope_dtype == ge::DT_BF16) ||
           (kv_dtype == ge::DT_INT8 &&
            (rope_dtype == ge::DT_BF16 || rope_dtype == ge::DT_FLOAT16)) ||
           (kv_dtype == ge::DT_FLOAT8_E4M3FN);
#else
    return (kv_dtype == ge::DT_FLOAT16 && rope_dtype == ge::DT_FLOAT16) ||
           (kv_dtype == ge::DT_BF16 && rope_dtype == ge::DT_BF16) ||
           (kv_dtype == ge::DT_INT8 && rope_dtype == ge::DT_BF16);
#endif
}

uint32_t GetDataTypeSize(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_INT8:
            return sizeof(int8_t);
#if ASU_KVQ_ENABLE
        case ge::DT_FLOAT8_E4M3FN:
            return sizeof(uint8_t);
#endif
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return sizeof(uint16_t);
        default:
            return 0U;
    }
}

uint64_t RecordElemCount(const gert::Shape &shape)
{
    uint64_t product = 1U;
    for (size_t i = 2U; i < shape.GetDimNum(); ++i) {
        product *= static_cast<uint64_t>(shape.GetDim(i));
    }
    return product;
}
}

static ge::graphStatus SfaOffloadOptTilingFunc(gert::TilingContext* context)
{
    OPS_ERR_IF(context == nullptr,
               OPS_LOG_E("SfaOffloadOpt", "TilingContext is nullptr."),
               return ge::GRAPH_FAILED);
    auto attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED);

    // attr 默认值已与友商 sfa_offload(C8) 对齐（layout_query=BSND / layout_kv=BSND /
    // attention_mode=0），但内核只实现 TND + PA_BSND + attention_mode=2。
    // 这里显式拒绝不一致的组合，避免"声明与内核不一致"时静默按错布局解释。
    {
        const char* layout_query = attrs->GetAttrPointer<char>(ATTR_LAYOUT_QUERY);
        const char* layout_kv = attrs->GetAttrPointer<char>(ATTR_LAYOUT_KV);
        const int64_t* attention_mode = attrs->GetAttrPointer<int64_t>(ATTR_ATTENTION_MODE);
        OPS_ERR_IF(layout_query == nullptr || layout_kv == nullptr || attention_mode == nullptr ||
                       std::strcmp(layout_query, "TND") != 0 ||
                       std::strcmp(layout_kv, "PA_BSND") != 0 || *attention_mode != 2,
                   OPS_LOG_E(context->GetNodeName(),
                             "SfaOffloadOpt only supports layout_query=TND, layout_kv=PA_BSND, "
                             "attention_mode=2 (got %s / %s / %ld)",
                             layout_query != nullptr ? layout_query : "null",
                             layout_kv != nullptr ? layout_kv : "null",
                             static_cast<long>(attention_mode != nullptr ? *attention_mode : -1)),
                   return ge::GRAPH_FAILED);
    }

    const int64_t* host_kv_address =
        attrs->GetAttrPointer<int64_t>(ATTR_HOST_KV_ADDRESS);
    const int64_t* host_block_count =
        attrs->GetAttrPointer<int64_t>(ATTR_HOST_BLOCK_COUNT);
    const int64_t* membership_control_offset =
        attrs->GetAttrPointer<int64_t>(ATTR_MEMBERSHIP_CONTROL_OFFSET);
    OPS_LOG_E_IF_NULL(context, membership_control_offset, return ge::GRAPH_FAILED);

    const gert::StorageShape* destination_kv_shape =
        context->GetInputShape(DESTINATION_KV_INPUT);
    const gert::StorageShape* offload_query_shape =
        context->GetInputShape(OFFLOAD_QUERY_INPUT);
    const gert::StorageShape* membership_shape =
        context->GetInputShape(OFFLOAD_MEMBERSHIP_INPUT);
    const gert::StorageShape* host_table_shape =
        context->GetInputShape(HOST_BLOCK_TABLE_INPUT);
    const gert::StorageShape* stable_prefix_shape =
        context->GetInputShape(STABLE_PREFIX_INPUT);
    OPS_LOG_E_IF_NULL(context, destination_kv_shape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, offload_query_shape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, membership_shape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, host_table_shape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, stable_prefix_shape, return ge::GRAPH_FAILED);

    const gert::Shape& destination_kv_storage =
        destination_kv_shape->GetStorageShape();
    const gert::Shape& offload_query_storage =
        offload_query_shape->GetStorageShape();
    const gert::Shape& membership_storage =
        membership_shape->GetStorageShape();
    const gert::Shape& host_table_storage =
        host_table_shape->GetStorageShape();
    const gert::Shape& stable_prefix_storage =
        stable_prefix_shape->GetStorageShape();

    OPS_ERR_IF(
        (destination_kv_storage.GetDimNum() != 3U &&
         destination_kv_storage.GetDimNum() != 4U) ||
            offload_query_storage.GetDimNum() != 2U ||
            membership_storage.GetDimNum() != 2U ||
            host_table_storage.GetDimNum() != 2U ||
            stable_prefix_storage.GetDimNum() != 1U,
        OPS_LOG_E(context->GetNodeName(), "Invalid input rank."),
        return ge::GRAPH_FAILED);

    const int64_t token_row_count = offload_query_storage.GetDim(0);
    OPS_ERR_IF(!IsPositiveUint32(token_row_count),
               OPS_LOG_E(context->GetNodeName(),
                         "offload_query rows must be positive."),
               return ge::GRAPH_FAILED);
    const int64_t request_count = token_row_count;
    const int64_t query_count = offload_query_storage.GetDim(1);
    OPS_ERR_IF(stable_prefix_storage.GetDim(0) != token_row_count,
               OPS_LOG_E(context->GetNodeName(),
                         "stable_prefix_lens length must equal offload_query rows."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(membership_storage.GetDim(0) != token_row_count,
               OPS_LOG_E(context->GetNodeName(),
                         "offload_membership rows must equal offload_query rows."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(host_table_storage.GetDim(0) != token_row_count,
               OPS_LOG_E(context->GetNodeName(),
                         "host_block_table rows must equal offload_query rows."),
               return ge::GRAPH_FAILED);

    const int64_t block_size = destination_kv_storage.GetDim(1);
    OPS_ERR_IF(!IsPositiveUint32(block_size) || block_size > 1024 ||
                   (block_size % 16) != 0,
               OPS_LOG_E(context->GetNodeName(),
                         "kv_cache page size must be a positive multiple of 16 and <= 1024."),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF(!IsPositiveUint32(query_count) ||
                   !IsPositiveUint32(host_table_storage.GetDim(0)) ||
                   !IsPositiveUint32(host_table_storage.GetDim(1)) ||
                   !IsPositiveUint32(destination_kv_storage.GetDim(0)) ||
                   !IsPositiveUint32(static_cast<int64_t>(RecordElemCount(destination_kv_storage))),
               OPS_LOG_E(context->GetNodeName(),
                         "ASU gather capacities and record dimensions must be "
                         "positive uint32 values."),
               return ge::GRAPH_FAILED);

    // 目的 KV 行宽的「元素数 + 字节数」双校验统一挪到 dtype 解析之后（见 kv_record_bytes 处）：
    // 非量化档（fp16/bf16）行宽是 576 元素 x 2B = 1152B，与量化档 672 x 1B 不同，必须按 dtype 分流。

    const auto* destination_kv_desc =
        context->GetInputDesc(DESTINATION_KV_INPUT);
    const auto* offload_query_desc = context->GetInputDesc(OFFLOAD_QUERY_INPUT);
    const auto* membership_desc = context->GetInputDesc(OFFLOAD_MEMBERSHIP_INPUT);
    const auto* host_table_desc = context->GetInputDesc(HOST_BLOCK_TABLE_INPUT);
    const auto* stable_prefix_desc = context->GetInputDesc(STABLE_PREFIX_INPUT);
    OPS_LOG_E_IF_NULL(context, destination_kv_desc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, offload_query_desc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, membership_desc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, host_table_desc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, stable_prefix_desc, return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        static_cast<ge::Format>(
            ge::GetPrimaryFormat(destination_kv_desc->GetStorageFormat())) !=
                ge::FORMAT_ND ||
            static_cast<ge::Format>(
                ge::GetPrimaryFormat(offload_query_desc->GetStorageFormat())) != ge::FORMAT_ND ||
            static_cast<ge::Format>(
                ge::GetPrimaryFormat(membership_desc->GetStorageFormat())) != ge::FORMAT_ND ||
            static_cast<ge::Format>(
                ge::GetPrimaryFormat(host_table_desc->GetStorageFormat())) != ge::FORMAT_ND ||
            static_cast<ge::Format>(
                ge::GetPrimaryFormat(stable_prefix_desc->GetStorageFormat())) != ge::FORMAT_ND,
        OPS_LOG_E(context->GetNodeName(),
                  "All ASU gather tensors must use contiguous ND storage."),
        return ge::GRAPH_FAILED);

    const ge::DataType kv_dtype = destination_kv_desc->GetDataType();
    // 第二个实参是 rope/query 侧 dtype（基线 kRopeType = Q_T），此前误传 kv_dtype，
    // 使 (int8, bf16) 这一支恒假 —— 只能放行 fp8。改成真正的 query dtype。
    const auto* query_dtype_desc = context->GetInputDesc(QUERY_INPUT_INDEX);
    OPS_LOG_E_IF_NULL(context, query_dtype_desc, return ge::GRAPH_FAILED);
    const ge::DataType query_dtype = query_dtype_desc->GetDataType();
    OPS_ERR_IF(!IsSupportedDtypePair(kv_dtype, query_dtype),
               OPS_LOG_E(context->GetNodeName(),
                         "Unsupported packed KV dtype."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(offload_query_desc->GetDataType() != ge::DT_INT32 ||
                   host_table_desc->GetDataType() != ge::DT_INT32 ||
                   stable_prefix_desc->GetDataType() != ge::DT_INT32 ||
                   membership_desc->GetDataType() != ge::DT_INT16,
               OPS_LOG_E(context->GetNodeName(),
                         "offload_query/host_block_table/stable_prefix must be int32, "
                         "offload_membership must be int16."),
               return ge::GRAPH_FAILED);

    const uint64_t kv_record_bytes =
        RecordElemCount(destination_kv_storage) *
        GetDataTypeSize(kv_dtype);
#if ASU_KVQ_ENABLE
    // 目的 KV 行宽双校验（元素数 + 字节数），按 dtype 分流：
    //   量化档 int8/fp8   -> 672 元素 x 1B = 672B（656 行 + 16 pad）
    //   非量化档 fp16/bf16 -> 576 元素 x 2B = 1152B（512 nope + 64 rope，无 pad）
    // 两者都必须「元素数」与「字节数」同时精确匹配：DT_INT16 能凑出 672 个元素但 1344B，
    // 内核按 672B 行读会静默错位。
    const bool kv_unquantized = (kv_dtype == ge::DT_FLOAT16 || kv_dtype == ge::DT_BF16);
    const uint64_t expect_rec_elms =
        kv_unquantized ? 576ULL : static_cast<uint64_t>(ASU_KVQ_DST_ROW_BYTES);
    OPS_ERR_IF(RecordElemCount(destination_kv_storage) != expect_rec_elms &&
                   (kv_unquantized || RecordElemCount(destination_kv_storage) != 656U),
               OPS_LOG_E(context->GetNodeName(),
                         "destination KV record elems mismatch: 672 for 1B quant, 576 for 2B unquant."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(kv_record_bytes != (kv_unquantized ? 1152ULL : RecordElemCount(destination_kv_storage)),
               OPS_LOG_E(context->GetNodeName(),
                         "destination KV record bytes must be elems x sizeof(dtype) "
                         "(672B quant / 1152B unquant)."),
               return ge::GRAPH_FAILED);
#endif
    OPS_ERR_IF(kv_record_bytes != 656U && kv_record_bytes % 32U != 0U,
               OPS_LOG_E(context->GetNodeName(),
                         "KV record must be 32-byte aligned."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        !FitsUint64Product(destination_kv_storage.GetDim(0),
                           block_size,
                           static_cast<int64_t>(RecordElemCount(destination_kv_storage))),
        OPS_LOG_E(context->GetNodeName(),
                  "Cache element address range exceeds uint64."),
        return ge::GRAPH_FAILED);

    fe::PlatFormInfos* platform_info = context->GetPlatformInfo();
    OPS_LOG_E_IF_NULL(context, platform_info, return ge::GRAPH_FAILED);
    auto platform = platform_ascendc::PlatformAscendC(platform_info);

    // arch22（A3：910b / 910_93）与 arch35（A5：950）共用本 tiling 函数，但内核实现是两套。
    // 凡只为 A3 加的兜底（nSeg 下界、workspace 基址余量）都必须按 SOC 收口，
    // 否则会悄悄改变 A5 已有的行为/workspace 尺寸 —— A3 bring-up 期间就踩过这个面。
    const platform_ascendc::SocVersion socVer = platform.GetSocVersion();
    const bool isArch22Soc = (socVer == platform_ascendc::SocVersion::ASCEND910B) ||
                             (socVer == platform_ascendc::SocVersion::ASCEND910_93);

    constexpr uint32_t kAivPerCluster = 2U;
    uint32_t totalClusterNum = platform.GetCoreNumAic();
    if (totalClusterNum == 0U) {
        totalClusterNum = platform.GetCoreNumAiv() / kAivPerCluster;
    }
    const uint32_t kFusedAivNum = totalClusterNum * kAivPerCluster;
    OPS_LOG_I(context->GetNodeName(), "Offload cluster: total=%u aivPerCluster=%u",
              totalClusterNum, kAivPerCluster);

    uint64_t ub_size = 0U;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    OPS_ERR_IF(kv_record_bytes > ub_size,
               OPS_LOG_E(context->GetNodeName(),
                         "KV record buffers exceed platform UB."),
               return ge::GRAPH_FAILED);

    SfaOffloadOptTilingData tiling;

    // 【A5 及非 A3】blockDim 恒 = 物理 cluster 数。
    //   arch35 的 usedCoreNum 由 kernel 侧 `GetBlockNum()` 自推（arch35/sparse_flash_attention_kernel_mla.h:236），
    //   所以 blockDim 与 tiling 天然解耦，这里不需要也不应该跟着 batch 收缩。
    //   A3(arch22) 的按需设见下方 set_b1S2BaseSize 之后（必须先算出 s2SplitNum）。
    if (!isArch22Soc) {
        uint32_t blkDim = totalClusterNum;

        context->SetBlockDim(blkDim);
    }

    MPSTilingInfo b1Info;
    SfaOffloadOptAux aux = {};
    uint32_t b1UsedCoreNum = 0U;
    uint64_t b1WorkspaceSize = 0U;
    uint64_t b1LibApiSize = 0U;
    OPS_ERR_IF(
        TilingAsuMissPackSfaFusedCalc(context, totalClusterNum, &b1Info, &aux,
                                      b1UsedCoreNum, b1WorkspaceSize, b1LibApiSize) !=
            ge::GRAPH_SUCCESS,
        OPS_LOG_E(context->GetNodeName(), "Phase B1 (MP+SFA-hit) tiling failed."),
        return ge::GRAPH_FAILED);
    OPS_LOG_I(context->GetNodeName(),
              "Fused PhaseB1: usedCoreNum=%u workspaceSize=%lu libApi=%lu",
              b1UsedCoreNum, b1WorkspaceSize, b1LibApiSize);

    OPS_ERR_IF(aux.b1SparseBlockSize != 1,
               OPS_LOG_E(context->GetNodeName(),
                         "B-SFA-merge requires sparseBlockSize == 1, but got %ld.",
                         static_cast<long>(aux.b1SparseBlockSize)),
               return ge::GRAPH_FAILED);

    const int64_t membership_elems =
        static_cast<int64_t>(membership_storage.GetShapeSize());
    const int64_t member_row_stride =
        (token_row_count > 0) ? (membership_elems / token_row_count) : 0;
    int64_t control_offset = *membership_control_offset;
    if (control_offset <= 0) {
        control_offset = (member_row_stride >= 16416) ? 16384 : (member_row_stride - 16);
    }

    OPS_ERR_IF(control_offset < static_cast<int64_t>(asu_kv_core::TOPK),
               OPS_LOG_E(context->GetNodeName(),
                         "membership_control_offset %ld must be >= %u.",
                         static_cast<long>(control_offset),
                         static_cast<unsigned>(asu_kv_core::TOPK)),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF((control_offset % 16) != 0 || (member_row_stride % 16) != 0,
               OPS_LOG_E(context->GetNodeName(),
                         "membership row stride %ld / control offset %ld must be multiples of 16.",
                         static_cast<long>(member_row_stride), static_cast<long>(control_offset)),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(member_row_stride < control_offset + 16,
               OPS_LOG_E(context->GetNodeName(),
                         "membership row stride %ld too small for control offset %ld.",
                         static_cast<long>(member_row_stride), static_cast<long>(control_offset)),
               return ge::GRAPH_FAILED);

    const int64_t host_kv_addr = (host_kv_address != nullptr) ? *host_kv_address : 0;
    OPS_ERR_IF(host_kv_addr == 0,
               OPS_LOG_E(context->GetNodeName(),
                         "host_kv_address attr must be a valid device-accessible pointer."),
               return ge::GRAPH_FAILED);
    const int64_t host_blocks = (host_block_count != nullptr) ? *host_block_count : 0;
    OPS_ERR_IF(!IsPositiveUint32(host_blocks),
               OPS_LOG_E(context->GetNodeName(),
                         "host_block_count attr must be positive."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(host_blocks >
                   static_cast<int64_t>(std::numeric_limits<int32_t>::max()) / block_size,
               OPS_LOG_E(context->GetNodeName(),
                         "host pool rows (%ld * %ld) must fit int32: the read-side row offset "
                         "is int32.",
                         static_cast<long>(host_blocks), static_cast<long>(block_size)),
               return ge::GRAPH_FAILED);
    (void)ASU_SRC_ROW_BYTES;

    tiling.set_offMembershipControlOffset(static_cast<uint32_t>(control_offset));
    tiling.set_offMembershipRowStride(static_cast<uint32_t>(member_row_stride));
    tiling.set_offKvCacheBlockSize(static_cast<uint32_t>(block_size));

    // dtype 位域（复用 offDstPad0 占位，维持 256B 尺寸不变），kernel 入口按它运行期分派：
    //   bit[1:0] = Q_T  : 0 fp16 / 1 bf16
    //   bit[3:2] = KVInT: 0 fp8_e4m3 / 1 int8
    {
        const uint32_t q_sel = (query_dtype == ge::DT_BF16) ? 1U : 0U;
        const uint32_t k_sel = (kv_dtype == ge::DT_INT8) ? 1U : 0U;
        const uint32_t dt_bits = q_sel | (k_sel << 2U);
        tiling.set_offDstPad0(dt_bits);
        OPS_LOG_I(context->GetNodeName(), "SfaOffloadOpt dtype sel: q=%u kv=%u offDstPad0=0x%x",
                  q_sel, k_sel, dt_bits);
    }

    const auto* query_shape = context->GetInputShape(QUERY_INPUT_INDEX);
    OPS_LOG_E_IF_NULL(context, query_shape, return ge::GRAPH_FAILED);
    const gert::Shape& query_storage = query_shape->GetStorageShape();
    OPS_ERR_IF(query_storage.GetDimNum() != 3U ||
                   query_storage.GetDim(2) != 576,
               OPS_LOG_E(context->GetNodeName(),
                         "query must be [T, n1, 576] (512 nope + 64 rope packed)."),
               return ge::GRAPH_FAILED);

    tiling.set_b1BatchSize(aux.b1BatchSize);
    tiling.set_b1SeqSize(aux.b1SeqSize);
    tiling.set_b1QSeqSize(aux.b1QSeqSize);
    tiling.set_b1BlockSize(aux.b1BlockSize);
    tiling.set_b1MaxBlockNumPerBatch(aux.b1MaxBlockNumPerBatch);

    {
        const float *scalePtr = (attrs != nullptr)
            ? attrs->GetAttrPointer<float>(ATTR_SCALE_VALUE) : nullptr;
        OPS_ERR_IF(scalePtr == nullptr,
                   OPS_LOG_E(context->GetNodeName(), "attr scale_value is missing."),
                   return ge::GRAPH_FAILED);
        tiling.set_b1ScaleValue(*scalePtr);
        OPS_LOG_I(context->GetNodeName(),
                  "SfaOffloadOpt scale: aux=%.8f attr=%.8f (attr wins)",
                  static_cast<double>(aux.b1ScaleValue), static_cast<double>(*scalePtr));
    }
    tiling.set_b1NNumOfQInOneGroup(aux.b1NNumOfQInOneGroup);
    tiling.set_b1ActualLenDimsQ(aux.b1ActualLenDimsQ);
    tiling.set_b1ActualLenDimsKV(aux.b1ActualLenDimsKV);
    tiling.set_b1OutputLayout(aux.b1OutputLayout);
    tiling.set_b1SparseMode(aux.b1SparseMode);
    tiling.set_b1PreTokens(aux.b1PreTokens);
    tiling.set_b1NextTokens(aux.b1NextTokens);
    tiling.set_b1AttentionMode(aux.b1AttentionMode);
    tiling.set_b1ReturnSoftmaxLse(aux.b1ReturnSoftmaxLse);
    tiling.set_b1SparseBlockSize(aux.b1SparseBlockSize);
    tiling.set_b1SparseBlockCount(aux.b1SparseBlockCount);

    tiling.set_b1SourceTableWidth(static_cast<uint32_t>(host_table_storage.GetDim(1)));
    tiling.set_b1IsActualLenDimsNull(aux.b1IsActualLenDimsNull);
    tiling.set_b1IsActualLenDimsKVNull(aux.b1IsActualLenDimsKVNull);
    // FD 区行数按 **token 行** 算（= query 的 Dim(0) × gSize），这是 A3 自己的 FD 布局口径，
    // 与下面的 nSeg 无关（nSeg 只决定切几段）。
    const uint32_t kTokenRows = static_cast<uint32_t>(query_storage.GetDim(0));
    // ── s2 切核份数：**逐行沿用 A5(arch35) 的同一套策略**，不要另造公式 ──────────────
    // 真源（device 侧）有三份拷贝，公式逐字相同：
    //   op_kernel/arch35/sparse_flash_attention_kernel_mla.h（成员 S2SplitNum）
    //   op_kernel/arch35/sparse_flash_attention_service_vector_mla.h（第三份）
    //   op_kernel/arch35/sparse_flash_attention_common_arch35.h:91 SfaS2SplitNum（自由函数）
    //   if constexpr (IS_SPLIT_G) return 1;    // split_g 档不切 s2（**只有两个成员版有**，
    //                                          //   自由函数那份没有，其唯一调用点被 gSize>64 守卫）
    //   if (ci.gSize > 64) return 1;           // head 大（>64）不切核
    //   gNum = (gSize > 64) ? 2 : 1;   // 上一行已 return ⇒ 恒 1（三份都是死代码）
    //   tasks = (ci.bSize == 0) ? 1 : ci.bSize;
    //   n = GetBlockNum() / (tasks * gNum);
    //   if (n == 0) n = 1;                     // 大 batch：核被占满 ⇒ 不切核、不跑 phaseC
    //   if (n > SFA_S2_SPLIT) n = SFA_S2_SPLIT;
    //   n = (n >= 4) ? 4 : ((n >= 2) ? 2 : 1); // ★ 只允许 {1,2,4}，见下
    //
    // ★ `bSize` 的口径是 **token 行数 T**，不是 request 数：
    //   bSize = actual_seq_lengths_query 的元素数，而本算子的契约要求该数组是 token 级前缀和
    //   （INTERFACE_AND_WIRING.md §3.1），生产上 sfa_kv_offload.py 生成 arange(1, num_tokens+1)、
    //   num_tokens = num_reqs × MTP_FACTOR ⇒ bSize == T == B_req × MTP_FACTOR。
    //   所以 MTP 已经被 token 展开吸收进 bSize，公式里不需要再乘一次。
    //   举例（MTP3 ⇒ MF=4）：B=2 时 request 数 2、行数 T=8，公式用的是 8 ⇒ n=24/8=3。
    //   （旧注释写"口径是 request 数"，是错的，也是"以为公式丢了 MTP"的根因。）
    //
    // ★ 两条方向性约束，性质不同，别混：
    //   - **没有下界 2**：T >= 核数时 nSeg=1 是设计语义（不切核、FD 区 0 字节、不启 phaseC），
    //     不要为了"看起来快"再加下界（历史上加过、已撤销）。
    //   - **有上界归一 3→2**：这是 merge 模板定义域带来的**永久**硬约束（见下），不是性能取舍。
    uint32_t s2SplitNum = 1U;
    if (kEnablePhaseC && !kForceSplitS2) {
        const uint32_t tasks = (aux.b1BatchSize == 0U) ? 1U : static_cast<uint32_t>(aux.b1BatchSize);
        const bool splitGLikeA5 = kSplitG;                       // 对应 IS_SPLIT_G
        const bool headTooBigLikeA5 = (aux.b1NNumOfQInOneGroup > 64U);
        if (splitGLikeA5 || headTooBigLikeA5) {
            s2SplitNum = 1U;
        } else {
            uint32_t n = totalClusterNum / tasks;                // GetBlockNum() / (tasks * gNum)
            if (n == 0U) { n = 1U; }
            if (n > kSfaS2Split) { n = kSfaS2Split; }
            // ★ 只允许 {1,2,4}：arch35 的 merge 是编译期模板（只有 PhaseCMerge<4>/<2>/<1>
            //   三个运行期桶，phase_c.h 的 static_assert 只挡编译期实参）。nSeg==3 会编译通过、
            //   运行期落进 <1> 桶 ⇒ 写侧按 3 段写 FD、merge 只读第 0 段 ⇒ 静默丢掉 2/3 的 KV。
            //   arch22 的 merge 是运行期循环（2..8）能算对，但两端必须同式：nSeg 同时决定
            //   fdAccumElems 与 blkDim，跨 SOC 分叉会让同一档位在两个平台上语义不同。
            //   向下取 2 的幂：3→2（保 n <= C/T 不超订，只白扔 1/3 的核）。
            n = (n >= 4U) ? 4U : ((n >= 2U) ? 2U : 1U);
            s2SplitNum = n;
        }
    }
    // 【临时·实验】ASU_NSEG 覆盖 nSeg（诊断用）：取值域 **只有 {1,2,4}**。
    // topk=2048 / s2BaseSize=512 ⇒ 每 token 只有 4 个 s2 loop，nSeg=4 时每核仅 1 个 loop，
    // 填不满 3 级流水 —— 这个开关就是用来量"每核 loop 数 vs 流水深度"的。
    // ⚠ v=3 已废弃：nSeg 的取值域由 merge 模板决定（原因见上面归一那段），
    //   白名单不能比公式更宽，否则能人工造出在 A5 上静默算错的配置。

    tiling.set_b1SplitS2(s2SplitNum);
    // 诊断：nSeg 直接决定 blkDim / FD 区字节数 / 是否启 phaseC，是排查的第一现场。
    //   OPS_LOG 在容器里常常落不到 plog（路径随 session 变），这里同时打一行 stderr，
    //   run_*.sh 的 stdout 就能直接看到，省一次"猜 nSeg"的往返。
    // FD partial 只在真切核时需要；nSeg=1 时一律 0，保证 workspace 与 Step1 完全一致。
    const uint64_t fdRowsTotal = static_cast<uint64_t>(kTokenRows) *
                                 static_cast<uint64_t>(aux.b1NNumOfQInOneGroup == 0U ? 1U
                                                                                     : aux.b1NNumOfQInOneGroup);
    // ── FD accum 区大小 ────────────────────────────────────────────────────────
    // 行距必须等于 **kernel 写 accum 时用的 headDim**（arch22: accumRow * constInfo.headDim，
    // headDim 是 kernel_mla.h 里的 constexpr 512），lse 区起点 = accum 区起点 + accumOutSize。
    // ★ 这里**不是** s2BaseSize！旧代码写 aux.b1S2BaseSize 只是因为"512 档下两者恰好相等"。
    //   一旦 s2BaseSize 与 headDim 分离而未同步，FD 区会算错 ⇒ lse 与 accum 重叠，
    //   phaseC 结果错且**不会 Trap**（仍在 8MB guard 内），极难定位。
    const uint64_t fdAccumElems = (s2SplitNum > 1U) ? static_cast<uint64_t>(s2SplitNum) * fdRowsTotal *
                                                          static_cast<uint64_t>(aux.b1HeadDim)
                                                    : 0ULL;
    const uint64_t fdLseElems = (s2SplitNum > 1U) ? static_cast<uint64_t>(s2SplitNum) * fdRowsTotal : 0ULL;
    tiling.set_b1AccumOutSize(static_cast<uint32_t>(fdAccumElems));
    tiling.set_b1LogSumExpSize(static_cast<uint32_t>(2ULL * fdLseElems));
    if (!isArch22Soc) {
        tiling.set_b1UsedCoreNum(aux.b1UsedCoreNum);
    }
    tiling.set_b1MmResUbSize(aux.b1MmResUbSize);
    tiling.set_b1Bmm2ResUbSize(aux.b1Bmm2ResUbSize);
    tiling.set_b1MBaseSize(aux.b1MBaseSize);
    tiling.set_b1S2BaseSize(aux.b1S2BaseSize);

    // ── P0b（仅 A3）：blockDim 按需 = 实际干活的 cluster 数 ─────────────────────────────
    // 背景：`SetBlockDim` 原来恒 24，但 B=1/MTP3 时只有 4 个(nSeg=1)或 16 个(nSeg=4)cluster 有活，
    //   其余纯空转 —— 实测 ASU_BLKDIM=16 vs 24 快 4.2 µs、=4 vs 24 快 8.2 µs。
    // ★ 必须与 `b1UsedCoreNum` **同源同改**：kernel 的 `blockNum` 来自 tiling
    //   （asu_miss_pack_sfa_kernel_mla.h:665），不是 GetBlockNum()（A5 用的是后者，所以 A5 天然安全）。
    //   只改 blockDim 不改 tiling ⇒ kernel 仍按 24 算任务组 ⇒ 尾部分组的 token 无人处理、
    //   lse 尾段无人清、merge 的尾段无人合并 ⇒ **大面积静默错且不 Trap**。
    // 闭式（与 kernel InitCalcParamsEach:664-688 构成不动点）：
    //   U=nSeg, C=floor(24/U), T=token 行数；T>C ⇒ usedCoreNum=24（饱和）；否则 T*U（收缩）。
    if (isArch22Soc) {
        const uint32_t nSeg = (s2SplitNum == 0U) ? 1U : s2SplitNum;
        const uint32_t perGroup = (totalClusterNum / nSeg == 0U) ? 1U : (totalClusterNum / nSeg);
        // TND 下 ΣactS1 == query.Dim(0)。用它只会"偏大"⇒ 多几个空转核（无害）；偏小才是致命的。
        const uint32_t groups = (kTokenRows > perGroup) ? perGroup : kTokenRows;
        uint32_t blkDim = groups * nSeg;
        if (blkDim == 0U) {
            blkDim = nSeg;
        }
        if (blkDim > totalClusterNum) {
            blkDim = totalClusterNum;
        }

        // 【实验开关】ASU_BLKDIM 语义收紧为「只许放大、且必须是 nSeg 倍数」——
        //   保证它不可能造出「启动核数 < usedCoreNum」的致命形态；只用于同 binary 单变量 A/B。

        OPS_ERR_IF((blkDim % nSeg) != 0U,
                   OPS_LOG_E(context->GetNodeName(),
                             "blockDim %u must be a multiple of nSeg %u (segId coverage).",
                             blkDim, nSeg),
                   return ge::GRAPH_FAILED);
        context->SetBlockDim(blkDim);
        tiling.set_b1UsedCoreNum(blkDim);          // ★ 覆盖上面 A5 分支之外的那次赋值
        OPS_LOG_I(context->GetNodeName(),
                  "P0b blkDim=%u (tokRows=%u nSeg=%u perGroup=%u groups=%u)",
                  blkDim, kTokenRows, nSeg, perGroup, groups);
    }

    // ── FD accum / s2 内层基块的两条硬约束 ──────────────────────────────────────
    // ① headDim：kernel 侧是 constexpr（arch22 = 512），host 用 qkHeadDim 填。必须 32 对齐
    //    （accum 行 / DataCopy 的 32B 粒度），否则 FD 区逐行错位。
    OPS_ERR_IF(aux.b1HeadDim == 0U || (aux.b1HeadDim % 32U) != 0U,
               OPS_LOG_E(context->GetNodeName(),
                         "FD accum row stride (headDim) %u must be a non-zero multiple of 32.",
                         static_cast<unsigned>(aux.b1HeadDim)),
               return ge::GRAPH_FAILED);
    // ② s2BaseSize：必须 32 的倍数（nd2nz dValue / DataCopyPad 对齐）且整除 512
    //    （kvMerge 环槽按 512 行排布，nL1Loops 的 N 尾块不能小于一个 tile）。
    OPS_ERR_IF(aux.b1S2BaseSize == 0U || (aux.b1S2BaseSize % 32U) != 0U ||
                   (512U % aux.b1S2BaseSize) != 0U,
               OPS_LOG_E(context->GetNodeName(),
                         "s2BaseSize %u must be a multiple of 32 and divide 512.",
                         static_cast<unsigned>(aux.b1S2BaseSize)),
               return ge::GRAPH_FAILED);

    const auto align512 = [](uint64_t v) -> uint64_t {
        return (v + 511ULL) / 512ULL * 512ULL;
    };
    const uint64_t b1UserWs =
        (b1WorkspaceSize > b1LibApiSize) ? (b1WorkspaceSize - b1LibApiSize) : 0U;
    uint64_t wsOff = align512(b1UserWs);
    const uint64_t wsOffSoftmaxLse = wsOff;
    const uint64_t softmaxBytes = align512(
        static_cast<uint64_t>(b1Info.bSize) * static_cast<uint64_t>(b1Info.s1Size) *
            static_cast<uint64_t>(b1Info.gSize == 0U ? 1U : b1Info.gSize) * sizeof(float) +
        64ULL * sizeof(float));
    wsOff += 2ULL * softmaxBytes;
    const uint64_t wsOffSoftmaxMax = wsOffSoftmaxLse;

    // ── FD partial 区（nSeg>1 才真正占字节；nSeg=1 时 =0）──
    const uint64_t wsOffPartial = align512(wsOff);
    const uint64_t fdBytes = (fdAccumElems + 2ULL * fdLseElems) * sizeof(float);
    wsOff += align512(fdBytes);

    const uint64_t wsOffSlot = wsOffPartial;

    const uint64_t wsTotalUserBytes = align512(wsOff);

    // ── 基址偏差余量（2026-10-31 实测，**必须保留**）────────────────────────────
    // kernel 里 `user = GetUserWorkspace(workspace)` 的实际偏移比 host 侧
    // `b1WorkspaceSize - b1LibApiSize` 大约大 1.5MB（设备侧与 host 侧取 libApi 的路径不同）。
    // 上面所有 wsOff* 都是「user 相对」的，于是尾部两块（softmax scratch / FD partial）
    // 会落到 workspace 分配范围之外 —— 表现是：主 loop 一切正常，但任何碰到 FD 段的
    // MTE 都 507057（module=MTE），极容易被误判成「phaseC 发不出 MTE」。
    // 分配总量里补足 kBaseGuard，使这些固定偏移恒在范围内（实测偏差 ~1.575MB，取 8MB 余量）。
    // **只对 arch22(A3)**：A5 的 user 基址与 b1LibApiSize 一致，加了纯属浪费；
    // 且要保持 A5 的 workspace 尺寸与交付态逐字节相同。
    constexpr uint64_t kBaseGuardArch22 = 8ULL * 1024ULL * 1024ULL;
    const uint64_t kBaseGuard = isArch22Soc ? kBaseGuardArch22 : 0ULL;
    const uint64_t wsRequest =
        b1LibApiSize + wsTotalUserBytes + kBaseGuard + FUSED_WORKSPACE_BYTES;
    tiling.set_wsOffSoftmaxMax(wsOffSoftmaxMax);
    tiling.set_wsOffSlot(wsOffSlot);
    // A3 consumes physical pool geometry from membership. Carry only storage
    // bounds and row bytes here; A5 retains its existing fixed geometry.
    const uint64_t destination_rows = destination_kv_storage.GetDim(0) * block_size;
    OPS_ERR_IF(destination_rows > UINT32_MAX || (!isArch22Soc && kv_record_bytes != 672U),
               OPS_LOG_E(context->GetNodeName(), "Unsupported destination storage."),
               return ge::GRAPH_FAILED);
    tiling.set_offDstPad1(isArch22Soc ? (destination_rows << 32U) | kv_record_bytes : 0ULL);
    tiling.set_offHostKvAddress(static_cast<uint64_t>(host_kv_addr));
    tiling.set_offHostBlockCount(static_cast<uint64_t>(host_blocks));

    const int64_t seg_len = static_cast<int64_t>(aux.b1MaxBlockNumPerBatch) *
                            static_cast<int64_t>(aux.b1BlockSize);

    OPS_ERR_IF(seg_len != static_cast<int64_t>(asu_kv_core::SLOT_COUNT),
               OPS_LOG_E(context->GetNodeName(),
                         "dest segment rows %ld (=maxBlockNumPerBatch %u * blockSize %u) must "
                         "equal SLOT_COUNT %u.",
                         static_cast<long>(seg_len),
                         static_cast<unsigned>(aux.b1MaxBlockNumPerBatch),
                         static_cast<unsigned>(aux.b1BlockSize),
                         static_cast<unsigned>(asu_kv_core::SLOT_COUNT)),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(seg_len > kSlotMaxPhysRows,
               OPS_LOG_E(context->GetNodeName(),
                         "dest segment rows %ld exceeds int16 slot range %ld.",
                         static_cast<long>(seg_len), static_cast<long>(kSlotMaxPhysRows)),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(seg_len < static_cast<int64_t>(aux.b1SparseBlockCount),
               OPS_LOG_E(context->GetNodeName(),
                         "dest segment rows %ld must be >= sparseBlockCount %u.",
                         static_cast<long>(seg_len),
                         static_cast<unsigned>(aux.b1SparseBlockCount)),
               return ge::GRAPH_FAILED);

    {
        const int64_t pools = (token_row_count + static_cast<int64_t>(asu_kv_core::MTP_FACTOR) - 1) /
                              static_cast<int64_t>(asu_kv_core::MTP_FACTOR);
        const int64_t dst_rows = destination_kv_storage.GetDim(0) * block_size;
        OPS_ERR_IF(!isArch22Soc && dst_rows < pools * seg_len,
                   OPS_LOG_E(context->GetNodeName(),
                             "destination rows %ld < pools(%ld) * segLen(%ld).",
                             static_cast<long>(dst_rows), static_cast<long>(pools),
                             static_cast<long>(seg_len)),
                   return ge::GRAPH_FAILED);
    }

    tiling.li.set_bSize(0U);
    tiling.li.set_n2Size(1U);
    tiling.li.set_gSize(0U);
    tiling.li.set_s1Size(0U);
    tiling.li.set_s2Size(0U);
    tiling.li.set_sparseCount(0U);
    tiling.li.set_usedCoreNum(0U);
    tiling.li.set_blockSize(0U);
    tiling.li.set_maxBlockNumPerBatch(0U);
    tiling.li.set_sparseMode(0U);
    tiling.li.set_preTokens(0);
    tiling.li.set_nextTokens(0);
    tiling.li.set_returnValue(0U);

    OPS_LOG_I(context->GetNodeName(),
              "Offload decode: rows=%ld req=%ld q=%ld blk=%ld ctrl=%ld stride=%ld "
              "hostTblCols=%ld hostAddr=%ld hostBlocks=%ld wsSlot=%lu wsReq=%lu",
              static_cast<long>(token_row_count), static_cast<long>(request_count),
              static_cast<long>(query_count), static_cast<long>(block_size),
              static_cast<long>(control_offset), static_cast<long>(member_row_stride),
              static_cast<long>(host_table_storage.GetDim(1)),
              static_cast<long>(host_kv_addr), static_cast<long>(host_blocks),
              wsOffSlot, wsRequest);

    size_t* fused_workspaces = context->GetWorkspaceSizes(1);
    OPS_LOG_E_IF_NULL(context, fused_workspaces, return ge::GRAPH_FAILED);
    fused_workspaces[0] = static_cast<size_t>(wsRequest);

    auto* raw_tiling = context->GetRawTilingData();
    OPS_LOG_E_IF_NULL(context, raw_tiling, return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(raw_tiling->GetData(), raw_tiling->GetCapacity());
    raw_tiling->SetDataSize(tiling.GetDataSize());
    OPS_LOG_I(context->GetNodeName(),
              "Fused tiling: master=%zu capacity=%zu wsRequest=%lu",
              tiling.GetDataSize(), raw_tiling->GetCapacity(), wsRequest);
    return ge::GRAPH_SUCCESS;
}

struct SfaOffloadOptCompileInfo {};

static ge::graphStatus TilingParseForSfaOffloadOpt(
    gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SfaOffloadOpt)
    .Tiling(SfaOffloadOptTilingFunc)
    .TilingParse<SfaOffloadOptCompileInfo>(TilingParseForSfaOffloadOpt);
}
