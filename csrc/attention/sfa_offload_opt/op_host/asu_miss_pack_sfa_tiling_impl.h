#ifndef ASU_KVQ_ENABLE
#define ASU_KVQ_ENABLE 1
#endif

#include <map>
#include <vector>
#include <numeric>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "op_err_compat.h"
#include "register/op_def_registry.h"
#include "../op_kernel/asu_miss_pack_sfa_template_tiling_key.h"
#include "asu_miss_pack_sfa_tiling.h"
#include "../asu_kv_core/asu_mtp_geometry.h"

using std::map;
using std::string;
using std::pair;

using namespace ge;
using namespace AscendC;
namespace optiling {
namespace mps_b1_fused {

constexpr uint32_t PRE_LOAD_NUM = 2;
constexpr uint32_t BLOCK_TABLE_ELEM_BYTE = 4;
constexpr int32_t SPARSE_MODE_BAND = 4;

static const std::string QUERY_NAME = "query";
static const std::string KEY_NAME = "key";
static const std::string VALUE_NAME = "value";
static const std::string BLOCK_TABLE_NAME = "block_table";
static const std::string SLOT_OUT_NAME = "query_index";
static const std::string QUERY_ROPE_NAME = "query_rope";
static const std::string KEY_ROPE_NAME = "key_rope";
static const std::string ATTEN_OUT_NAME = "attention_out";
static const std::string SOFTMAX_MAX_NAME = "softmax_max";
static const std::string SOFTMAX_SUM_NAME = "softmax_sum";

const std::map<std::string, std::vector<ge::DataType>> DTYPE_SUPPORT_MAP = {
    {QUERY_NAME,                  {ge::DT_FLOAT16, ge::DT_BF16}},
#if ASU_KVQ_ENABLE
    {KEY_NAME,                    {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN, ge::DT_INT8}},
    {VALUE_NAME,                  {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN, ge::DT_INT8}},
#else
    {KEY_NAME,                    {ge::DT_FLOAT16, ge::DT_BF16}},
    {VALUE_NAME,                  {ge::DT_FLOAT16, ge::DT_BF16}},
#endif
    {QUERY_ROPE_NAME,             {ge::DT_FLOAT16, ge::DT_BF16}},
    {KEY_ROPE_NAME,               {ge::DT_FLOAT16, ge::DT_BF16}},
    {ATTEN_OUT_NAME,              {ge::DT_FLOAT16, ge::DT_BF16}},
    {SOFTMAX_MAX_NAME,            {ge::DT_FLOAT}},
    {SOFTMAX_SUM_NAME,            {ge::DT_FLOAT}},
{SLOT_OUT_NAME,               {ge::DT_INT32}},
    {BLOCK_TABLE_NAME,            {ge::DT_INT32}},
};

const std::map<std::string, std::vector<MPSLayout>> LAYOUT_SUPPORT_MAP = {
    {QUERY_NAME,             {MPSLayout::BSND, MPSLayout::TND}},
    {KEY_NAME,               {MPSLayout::BSND, MPSLayout::TND, MPSLayout::PA_BSND}},
    {VALUE_NAME,             {MPSLayout::BSND, MPSLayout::TND, MPSLayout::PA_BSND}},
    {ATTEN_OUT_NAME,         {MPSLayout::BSND, MPSLayout::TND}},
    {SOFTMAX_MAX_NAME,       {MPSLayout::BNSG, MPSLayout::NTG}},
    {SOFTMAX_SUM_NAME,       {MPSLayout::BNSG, MPSLayout::NTG}},
};

const std::map<ge::DataType, std::string> DATATYPE_TO_STRING_MAP = {
    {ge::DT_UNDEFINED, "DT_UNDEFINED"},
    {ge::DT_FLOAT, "DT_FLOAT"},
    {ge::DT_FLOAT16, "DT_FLOAT16"},
#if ASU_KVQ_ENABLE
    {ge::DT_FLOAT8_E4M3FN, "DT_FLOAT8_E4M3FN"},
#endif
    {ge::DT_INT8, "DT_INT8"},
    {ge::DT_INT16, "DT_INT16"},
    {ge::DT_UINT16, "DT_UINT16"},
    {ge::DT_UINT8, "DT_UINT8"},
    {ge::DT_INT32, "DT_INT32"},
    {ge::DT_INT64, "DT_INT64"},
    {ge::DT_UINT32, "DT_UINT32"},
    {ge::DT_UINT64, "DT_UINT64"},
    {ge::DT_BOOL, "DT_BOOL"},
    {ge::DT_DOUBLE, "DT_DOUBLE"},
    {ge::DT_DUAL, "DT_DUAL"},
    {ge::DT_DUAL_SUB_INT8, "DT_DUAL_SUB_INT8"},
    {ge::DT_DUAL_SUB_UINT8, "DT_DUAL_SUB_UINT8"},
    {ge::DT_COMPLEX32, "DT_COMPLEX32"},
    {ge::DT_COMPLEX64, "DT_COMPLEX64"},
    {ge::DT_COMPLEX128, "DT_COMPLEX128"},
    {ge::DT_QINT8, "DT_QINT8"},
    {ge::DT_QINT16, "DT_QINT16"},
    {ge::DT_QINT32, "DT_QINT32"},
    {ge::DT_QUINT8, "DT_QUINT8"},
    {ge::DT_QUINT16, "DT_QUINT16"},
    {ge::DT_RESOURCE, "DT_RESOURCE"},
    {ge::DT_STRING_REF, "DT_STRING_REF"},
    {ge::DT_STRING, "DT_STRING"},
    {ge::DT_VARIANT, "DT_VARIANT"},
    {ge::DT_BF16, "DT_BFLOAT16"},
    {ge::DT_INT4, "DT_INT4"},
    {ge::DT_UINT1, "DT_UINT1"},
    {ge::DT_INT2, "DT_INT2"},
    {ge::DT_UINT2, "DT_UINT2"}
};

struct AsuMissPackMPSCompileInfo {
    int64_t core_num;
};

static const std::map<MPSLayout, std::vector<MPSAxis>> SFA_LAYOUT_AXIS_MAP = {
    {MPSLayout::BSND, {MPSAxis::B, MPSAxis::S, MPSAxis::N, MPSAxis::D}},
    {MPSLayout::TND, {MPSAxis::T, MPSAxis::N, MPSAxis::D}},
    {MPSLayout::PA_BSND, {MPSAxis::Bn, MPSAxis::Bs, MPSAxis::N, MPSAxis::D}},
    {MPSLayout::BNSG, {MPSAxis::B, MPSAxis::N, MPSAxis::S, MPSAxis::G}},
    {MPSLayout::NTG, {MPSAxis::N, MPSAxis::T, MPSAxis::G}},
};

static const std::map<MPSLayout, size_t> SFA_LAYOUT_DIM_MAP = {
    {MPSLayout::BSND, DIM_NUM_FOUR},
    {MPSLayout::TND, DIM_NUM_THREE},
    {MPSLayout::PA_BSND, DIM_NUM_FOUR},
    {MPSLayout::BNSG, DIM_NUM_FOUR},
    {MPSLayout::NTG, DIM_NUM_THREE},
};

static std::string GetShapeStr(gert::Shape shape)
{
    std::ostringstream oss;
    oss << "[";
    if (shape.GetDimNum() > 0) {
        for (size_t i = 0; i < shape.GetDimNum() - 1; ++i) {
            oss << shape.GetDim(i) << ", ";
        }
        oss << shape.GetDim(shape.GetDimNum() - 1);
    }
    oss << "]";
    return oss.str();
}

static std::string MPSDataTypeToSerialString(ge::DataType type)
{
    const auto it = DATATYPE_TO_STRING_MAP.find(type);
    if (it != DATATYPE_TO_STRING_MAP.end()) {
        return it->second;
    } else {
        OP_LOGE("AsuMissPackSfa", "datatype %d not support", type);
        return "UNDEFINED";
    }
}

string MPSTensorDesc2String(const gert::StorageShape *shape, const gert::CompileTimeTensorDesc *tensor)
{
    if (shape == nullptr || tensor == nullptr) {
        return "nil ";
    }

    std::ostringstream oss;
    oss << "(dtype: " << ge::TypeUtils::DataTypeToAscendString(tensor->GetDataType()).GetString() << "),";
    oss << "(shape:" << MPSShape2String(shape->GetStorageShape()) << "),";
    oss << "(ori_shape:" << MPSShape2String(shape->GetOriginShape()) << "),";
    oss << "(format: "
        << ge::TypeUtils::FormatToAscendString(
               static_cast<ge::Format>(ge::GetPrimaryFormat(tensor->GetStorageFormat())))
               .GetString()
        << "),";
    oss << "(ori_format: " << ge::TypeUtils::FormatToAscendString(tensor->GetOriginFormat()).GetString() << ") ";

    return oss.str();
}

string MPSDebugTilingContext(const gert::TilingContext *context)
{
    std::ostringstream oss;
    for (size_t i = 0; i < context->GetComputeNodeInfo()->GetInputsNum(); ++i) {
        oss << "input" << i << ": ";
        oss << MPSTensorDesc2String(context->GetInputShape(i), context->GetInputDesc(i));
    }

    for (size_t i = 0; i < context->GetComputeNodeInfo()->GetOutputsNum(); ++i) {
        oss << "output" << i << ": ";
        oss << MPSTensorDesc2String(context->GetOutputShape(i), context->GetOutputDesc(i));
    }
    return oss.str();
}

std::string MPSLayoutToSerialString(MPSLayout layout)
{
    switch (layout) {
        case MPSLayout::BSND: return "BSND";
        case MPSLayout::TND: return "TND";
        case MPSLayout::PA_BSND: return "PA_BSND";
        case MPSLayout::BNSG: return "BNSG";
        case MPSLayout::NTG: return "NTG";
        default: return "UNKNOWN";
    }
}

ge::graphStatus MPSMlaTiling::SetBlockDim(uint32_t blockDim) const
{
    context_->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSMlaTiling::SetTilingKey(uint64_t tilingKey) const
{
    context_->SetTilingKey(tilingKey);
    context_->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSMlaTiling::SetWorkspaceSize(uint64_t workspaceSize) const
{
    OP_CHECK_IF(context_->GetWorkspaceSizes(1) == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "workSpaceSize got from ge is nullptr"),
        return ge::GRAPH_FAILED);
    size_t *workSpaces = context_->GetWorkspaceSizes(1);
    workSpaces[0] = workspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSMlaTiling::SetTilingData(TilingDef &tilingData) const
{
    OP_CHECK_IF(context_->GetRawTilingData() == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "RawTilingData got from GE context is nullptr."),
        return ge::GRAPH_FAILED);

    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSMlaTiling::GetPlatformInfo()
{
    OP_CHECK_IF(sfaInfo_->platformInfo == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(sfaInfo_->opName, "GetPlatformInfo is nullptr."), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(sfaInfo_->platformInfo);
    libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();
    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    aicNum_ = ascendcPlatform.GetCoreNumAic();

    OP_CHECK_IF(aicNum_ == 0 || aivNum_ == 0,
        OPS_REPORT_VECTOR_INNER_ERR(sfaInfo_->opName, "num of core obtained is 0."), return GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

void MPSMlaTiling::GenTilingKey()
{
    uint32_t inputQType = static_cast<uint32_t>(sfaInfo_->inputQType);
    uint32_t inputKvType = static_cast<uint32_t>(sfaInfo_->inputKvType);
    uint32_t outputType = static_cast<uint32_t>(sfaInfo_->outputType);
    uint32_t layoutQuery = static_cast<uint32_t>(sfaInfo_->qLayout);
    uint32_t layoutKV = static_cast<uint32_t>(sfaInfo_->kvLayout);
    uint32_t pageAttention = 0U;
    if (sfaInfo_->kvLayout == MPSLayout::PA_BSND) {
        pageAttention = 1U;
    }

    tilingKey_ = GET_TPL_TILING_KEY(0U, pageAttention, layoutQuery, layoutKV,
        perfMode_ == MPSPerfMode::V_TEMPLATE_MODE, static_cast<uint32_t>(sfaInfo_->gSize > 64));

    OP_LOGI(sfaInfo_->opName, "SFA tilingKey_: %lu.", tilingKey_);
}

void MPSMlaTiling::ZeroTensorProcess()  const
{
    if (sfaInfo_->s2Size == 0) {

        sfaInfo_->s2Size = 1024;
    }
}

void MPSMlaTiling::InitParams()
{
    if (sfaInfo_->s2Size != 0 && sfaInfo_->sparseBlockSize <= 4) {
        perfMode_ = MPSPerfMode::V_TEMPLATE_MODE;
    } else {
        perfMode_ = MPSPerfMode::C_TEMPLATE_MODE;
    }

    coreNum_ = (maxCoreNum_ != 0U && maxCoreNum_ < aicNum_) ? maxCoreNum_ : aicNum_;

    headDimAlign_ = Align(sfaInfo_->qkHeadDim, BYTE_BLOCK);
    ZeroTensorProcess();
}

void MPSMlaTiling::CalcUbBmm()
{
    uint32_t cubeMSize = sfaInfo_->gSize * sfaInfo_->s1Size;
    uint32_t maxMSize = mBaseSize_;
    if (cubeMSize > maxMSize) {
        cubeMSize = maxMSize;
    }
    mmResUbSize_ = sInnerSizeAlign_ * Align(cubeMSize, 16U);
    bmm2ResUbSize_ = headDimAlign_ * Align(cubeMSize, 16U);

    qPreSizeMla_ = sfaInfo_->gSize * (headDimAlign_ + 64U) * sfaInfo_->s1Size;
}

void MPSMlaTiling::CheckUbSpace()
{
    CalcUbBmm();
}

void MPSMlaTiling::CalcInnerSize(uint32_t s2Size)
{
    sInnerSize_ = 512;
    if (splitKVFlag_ && sfaInfo_->qLayout != MPSLayout::TND) {
        if (s2Size == 256) {
            sInnerSize_ = 128;
        } else if (s2Size > 256 && s2Size <= sInnerSize_) {
            sInnerSize_ = (sInnerSize_ + 1) / 2;
        }
    }

    sInnerLoopTimes_ = (s2Size + sInnerSize_ - 1) / sInnerSize_;
    sInnerSizeTail_ = s2Size - (sInnerLoopTimes_ - 1) * sInnerSize_;
    if (sInnerSize_ > s2Size) {
        sInnerSize_ = s2Size;
    }
    sInnerSizeAlign_ = Align(sInnerSize_, BYTE_BLOCK);

    CheckUbSpace();
}

void MPSMlaTiling::SplitBalanced()
{
    CalcInnerSize(sfaInfo_->s2Size);

    InnerSplitParams innerSplitParams;
    innerSplitParams.s1GBaseSize = sfaInfo_->gSize;
    innerSplitParams.s2BaseSize = sInnerSize_;
    tilingData_.innerSplitParams.set_mBaseSize(innerSplitParams.s1GBaseSize);
    tilingData_.innerSplitParams.set_s2BaseSize(innerSplitParams.s2BaseSize);

    usedCoreNum_ = coreNum_;
}

void MPSMlaTiling::Split()
{
    SplitBalanced();
}

void MPSMlaTiling::FillTilingBaseParamsMla()
{
    tilingData_.baseParams.set_batchSize(sfaInfo_->bSize);
    tilingData_.baseParams.set_seqSize(sfaInfo_->s2Size);
    tilingData_.baseParams.set_qSeqSize(sfaInfo_->s1Size);
    tilingData_.baseParams.set_blockSize(sfaInfo_->blockSize);
    tilingData_.baseParams.set_maxBlockNumPerBatch(sfaInfo_->maxBlockNumPerBatch);
    tilingData_.baseParams.set_scaleValue(sfaInfo_->scaleValue);
    tilingData_.baseParams.set_nNumOfQInOneGroup(sfaInfo_->n1Size / sfaInfo_->n2Size);
    tilingData_.baseParams.set_actualLenDimsQ(sfaInfo_->actualLenDimsQ);
    tilingData_.baseParams.set_actualLenDimsKV(sfaInfo_->actualLenDimsKV);
    tilingData_.baseParams.set_outputLayout(static_cast<uint32_t>(sfaInfo_->outLayout));
    tilingData_.baseParams.set_sparseMode(sfaInfo_->sparseMode);
    tilingData_.baseParams.set_preTokens(sfaInfo_->preTokens);
    tilingData_.baseParams.set_nextTokens(sfaInfo_->nextTokens);
    tilingData_.baseParams.set_sparseBlockSize(sfaInfo_->sparseBlockSize);
    tilingData_.baseParams.set_sparseBlockCount(sfaInfo_->sparseBlockCount);
    tilingData_.baseParams.set_attentionMode(sfaInfo_->attentionMode);
    tilingData_.baseParams.set_returnSoftmaxLse(sfaInfo_->returnSoftmaxLse);
    tilingData_.baseParams.set_isActualLenDimsNull(sfaInfo_->actualQSeqLenFlag ? 0U : 1U);
    tilingData_.baseParams.set_isActualLenDimsKVNull(sfaInfo_->actualSeqLenFlag ? 0U : 1U);
}

static inline uint32_t CalcS2SplitNum(uint32_t aicNum, uint32_t bSize, uint32_t gSize)
{

    if (gSize > 64U) {
        return 1U;
    }
    const uint32_t gNum = (gSize > 64U) ? 2U : 1U;
    const uint32_t tasks = (bSize == 0U) ? 1U : bSize;
    const uint32_t denom = tasks * gNum;
    uint32_t n = (denom == 0U) ? 4U : (aicNum / denom);
    if (n == 0U) {
        n = 1U;
    }
    if (n > 4U) {
        n = 4U;
    }
    // ★ nSeg 只允许 {1,2,4} —— 这是下游 merge 的**定义域**，不是性能偏好：
    //   arch35 的 merge 是编译期模板分发（sparse_flash_attention_service_vector_mla.h
    //   只有 PhaseCMerge<4>/<2>/<1> 三个桶，else 落进 <1>），而 sparse_flash_attention_phase_c.h
    //   的 static_assert 只挡编译期实参。nSeg==3 会编译通过、运行期落进 <1> 桶 ⇒
    //   写侧按 3 段写 FD、merge 只读第 0 段 ⇒ 静默丢掉 2/3 的 KV 贡献，不 Trap。
    //   处理：向下取 2 的幂（3→2），保 n <= C/T 不超订，只白扔 1/3 的核。
    //   ★ 必须放在最后一个 clamp 之后、return 之前：上面所有早退分支只返回 1（合法），
    //     把归一做成出口前最后一步，将来新增分支也漏不出 3。
    n = (n >= 4U) ? 4U : ((n >= 2U) ? 2U : 1U);
    return n;
}

void MPSMlaTiling::FillTilingSplitKVMla()
{
    tilingData_.splitKVParams.set_s2(kvSplitPart_);

    tilingData_.splitKVParams.set_accumOutSize(usedCoreNum_ * 2 * sfaInfo_->n2Size * mBaseSize_ * headDimAlign_);
    tilingData_.splitKVParams.set_logSumExpSize(2 * usedCoreNum_ * 2 * sfaInfo_->n2Size * mBaseSize_ *
                                                (BYTE_BLOCK / BLOCK_TABLE_ELEM_BYTE));

    if (!splitKVFlag_) {
        tilingData_.splitKVParams.set_s2(0);
    }

    const uint32_t s2Split = CalcS2SplitNum(aicNum_, sfaInfo_->bSize,
                                            static_cast<uint32_t>(sfaInfo_->gSize));
    tilingData_.splitKVParams.set_s2(s2Split);
    OP_LOGI(sfaInfo_->opName, "SFA s2SplitNum=%u (bSize(B')=%u gSize=%u aicNum=%u).",
            s2Split, sfaInfo_->bSize, static_cast<uint32_t>(sfaInfo_->gSize), aicNum_);
}

void MPSMlaTiling::FillTilingSingleCoreParamsMla()
{
    tilingData_.singleCoreParams.set_usedCoreNum(usedCoreNum_);
}

void MPSMlaTiling::FillTilingSingleCoreTensorSizeMla()
{
    tilingData_.singleCoreTensorSize.set_mmResUbSize(mmResUbSize_);
    tilingData_.singleCoreTensorSize.set_bmm2ResUbSize(bmm2ResUbSize_);
}

void MPSMlaTiling::FillTiling()
{
    FillTilingBaseParamsMla();
    FillTilingSplitKVMla();
    FillTilingSingleCoreParamsMla();
    FillTilingSingleCoreTensorSizeMla();
}

uint32_t MPSMlaTiling::CalcBalanceFDParamNums(const uint32_t actCoreNum)  const
{
    return actCoreNum * 2 * sfaInfo_->n2Size * mBaseSize_;
}

void MPSMlaTiling::NormalCalcFDWorkSpace(const uint32_t actCoreNum)
{
    if (splitKVFlag_) {
        uint32_t accumOutSize = 0;
        uint32_t logSumExpSize = 0;
        uint32_t FDParamNums = CalcBalanceFDParamNums(actCoreNum);
        accumOutSize = FDParamNums * headDimAlign_;
        logSumExpSize = 2 * FDParamNums * (BYTE_BLOCK / sfaInfo_->blockTypeSize);
        workspaceSize_ += (accumOutSize + logSumExpSize) * sfaInfo_->blockTypeSize;
    }
}

void MPSMlaTiling::CalcFDWorkSpace(const uint32_t actCoreNum)
{
    NormalCalcFDWorkSpace(actCoreNum);
}

void MPSMlaTiling::GetWorkspaceSize()
{
    uint32_t actCoreNum = coreNum_;
    if (sfaInfo_->isA5) {
        workspaceSize_ = libapiSize_;
        constexpr uint32_t TRIPLE_BUFFER_NUM = 3;
        constexpr uint32_t S2_BASE_SIZE = 128;
        constexpr uint32_t D_SIZE = 576;
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(sfaInfo_->platformInfo);
        const uint32_t aicNumRaw = ascendcPlatform.GetCoreNumAic();
        uint32_t aicNum = aicNumRaw;
        if (sfaInfo_->gSize > 64) {
            aicNum = aicNum >> 1;
        }

        const uint32_t S2_SPLIT_HOST = CalcS2SplitNum(aicNumRaw, sfaInfo_->bSize,
                                                      static_cast<uint32_t>(sfaInfo_->gSize));

        if (S2_SPLIT_HOST > 1) {

            const bool isTndOut = (sfaInfo_->outLayout == MPSLayout::TND);
            const uint64_t lseElems = isTndOut
                ? static_cast<uint64_t>(sfaInfo_->s1Size) * static_cast<uint64_t>(sfaInfo_->gSize)
                : static_cast<uint64_t>(sfaInfo_->bSize) * static_cast<uint64_t>(sfaInfo_->s1Size) *
                  static_cast<uint64_t>(sfaInfo_->gSize);
            const uint64_t outElems = lseElems * 512ULL;
            const uint64_t partialBytes = static_cast<uint64_t>(S2_SPLIT_HOST) *
                                          (outElems + 2ULL * lseElems) * sizeof(float);
            workspaceSize_ += (partialBytes + 511ULL) / 512ULL * 512ULL;
        }

        const uint64_t v0ResSlotBytes = 128ULL * 576ULL *
                                        static_cast<uint64_t>(GetTypeSize(sfaInfo_->inputQType));
        const uint64_t wsSplitG = libapiSize_ +
                                  v0ResSlotBytes * 3ULL * static_cast<uint64_t>(aicNumRaw >> 1);
        const uint64_t wsDirect = workspaceSize_;
        workspaceSize_ = std::max(wsSplitG, wsDirect);
        (void)TRIPLE_BUFFER_NUM; (void)S2_BASE_SIZE; (void)D_SIZE; (void)aicNum;
        OP_LOGI(sfaInfo_->opName, "SFA ws: N=%u splitG=%llu direct=%llu total=%llu", S2_SPLIT_HOST,
                static_cast<unsigned long long>(wsSplitG), static_cast<unsigned long long>(wsDirect),
                static_cast<unsigned long long>(workspaceSize_));
    } else {
        uint32_t mmResElemSize = 4;
        uint32_t vec1ResElemSize = 2;
        uint32_t bmm2ResElemSize = 4;
        uint32_t qPreProcResElemSize = 0;
        uint32_t nUpdateElemSize = 4;
        uint32_t softmaxSumElemSize = 4;
        float kvDtypeRatio = 1.0;

        workspaceSize_ = libapiSize_;
        uint32_t preLoadNum = 1;
        preLoadNum = PRE_LOAD_NUM;

        workspaceSize_ += preLoadNum * (mmResUbSize_ * actCoreNum * mmResElemSize);
        workspaceSize_ += preLoadNum * static_cast<size_t>(static_cast<float>(mmResUbSize_ *             actCoreNum * vec1ResElemSize) * kvDtypeRatio);
        workspaceSize_ += preLoadNum * bmm2ResUbSize_ * actCoreNum * bmm2ResElemSize;
        workspaceSize_ += preLoadNum * static_cast<size_t>(static_cast<float>(qPreSizeMla_ *             actCoreNum * qPreProcResElemSize) * kvDtypeRatio);
        workspaceSize_ += preLoadNum * mBaseSize_ * actCoreNum * nUpdateElemSize;
        workspaceSize_ += preLoadNum * mBaseSize_ * actCoreNum * softmaxSumElemSize;
        workspaceSize_ += 4 * 512 * (512 + 64) * 2 * actCoreNum;
        workspaceSize_ += 4 * 128 * 4 * (2 * actCoreNum);
    }

    CalcFDWorkSpace(actCoreNum);
}

void MPSMlaTiling::CalcBlockDim()
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(sfaInfo_->platformInfo);
    auto aicNum = usedCoreNum_;
    auto aivNum = 2 * usedCoreNum_;

    blockDim_ = ascendcPlatform.CalcTschBlockDim(aivNum, aicNum, aivNum);
    OP_LOGI(sfaInfo_->opName, "SFA block dim: %u aiv Num: %u aic Num: %u.", blockDim_, aivNum, aicNum);
}

ge::graphStatus MPSMlaTiling::DoOpTiling(MPSTilingInfo *sfaInfo)
{
    sfaInfo_ = sfaInfo;
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    InitParams();
    Split();
    FillTiling();
    CalcBlockDim();
    GetWorkspaceSize();
    GenTilingKey();

    if ((SetBlockDim(blockDim_) != ge::GRAPH_SUCCESS) ||
        (SetTilingKey(tilingKey_) != ge::GRAPH_SUCCESS) ||
        (SetWorkspaceSize(workspaceSize_) != ge::GRAPH_SUCCESS) ||
        (SetTilingData(tilingData_) != ge::GRAPH_SUCCESS)) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingAsuMissPackSfa(gert::TilingContext *context)
{
    MPSTilingInfo sfaInfo;
    MPSInfoParser MPSInfoParser(context);
    if (MPSInfoParser.Parse(sfaInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    MPSTilingCheck tilingChecker(sfaInfo);
    if (tilingChecker.Process() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    MPSMlaTiling tiling(context);
    ge::graphStatus rc = tiling.DoOpTiling(&sfaInfo);
    return rc;
}

ge::graphStatus TilingPrepareForAsuMissPackSfa(gert::TilingParseContext* const context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSMlaTiling::CalcOnlyTiling(MPSTilingInfo *sfaInfo)
{
    sfaInfo_ = sfaInfo;
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    InitParams();
    Split();
    FillTiling();
    CalcBlockDim();
    GetWorkspaceSize();
    GenTilingKey();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingAsuMissPackSfaFusedCalc(gert::TilingContext *context,
                                              uint32_t maxCoreNum,
                                              MPSTilingInfo *sfaInfoInOut,
                                              SfaOffloadOptAux *auxOut,
                                              uint32_t &outUsedCoreNum,
                                              uint64_t &outWorkspaceSize,
                                              uint64_t &outLibApiSize)
{
    OP_CHECK_IF(context == nullptr,
                OPS_REPORT_VECTOR_INNER_ERR("SfaOffloadOpt", "B1 tiling context is nullptr."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(sfaInfoInOut == nullptr || auxOut == nullptr,
                OPS_REPORT_VECTOR_INNER_ERR("SfaOffloadOpt", "B1 sfaInfo/aux is nullptr."),
                return ge::GRAPH_FAILED);

    MPSInfoParser parser(context, true);
    if (parser.Parse(*sfaInfoInOut) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    MPSTilingCheck checker(*sfaInfoInOut);
    if (checker.Process() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    MPSMlaTiling tiling(context);
    tiling.SetMaxCoreNum(maxCoreNum);
    if (tiling.CalcOnlyTiling(sfaInfoInOut) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    SfaOffloadOptB1Tiling &td = tiling.GetTilingData();
    auxOut->b1BatchSize = td.baseParams.get_batchSize();
    auxOut->b1SeqSize = td.baseParams.get_seqSize();
    auxOut->b1QSeqSize = td.baseParams.get_qSeqSize();
    auxOut->b1BlockSize = td.baseParams.get_blockSize();
    auxOut->b1MaxBlockNumPerBatch = td.baseParams.get_maxBlockNumPerBatch();
    auxOut->b1ScaleValue = td.baseParams.get_scaleValue();
    auxOut->b1NNumOfQInOneGroup = td.baseParams.get_nNumOfQInOneGroup();
    auxOut->b1ActualLenDimsQ = td.baseParams.get_actualLenDimsQ();
    auxOut->b1ActualLenDimsKV = td.baseParams.get_actualLenDimsKV();
    auxOut->b1OutputLayout = td.baseParams.get_outputLayout();
    auxOut->b1SparseMode = td.baseParams.get_sparseMode();
    auxOut->b1PreTokens = td.baseParams.get_preTokens();
    auxOut->b1NextTokens = td.baseParams.get_nextTokens();
    auxOut->b1AttentionMode = td.baseParams.get_attentionMode();
    auxOut->b1ReturnSoftmaxLse = td.baseParams.get_returnSoftmaxLse();
    auxOut->b1SparseBlockSize = td.baseParams.get_sparseBlockSize();
    auxOut->b1SparseBlockCount = td.baseParams.get_sparseBlockCount();
    auxOut->b1IsActualLenDimsNull = td.baseParams.get_isActualLenDimsNull();
    auxOut->b1IsActualLenDimsKVNull = td.baseParams.get_isActualLenDimsKVNull();
    auxOut->b1SplitS2 = td.splitKVParams.get_s2();
    auxOut->b1AccumOutSize = td.splitKVParams.get_accumOutSize();
    auxOut->b1LogSumExpSize = td.splitKVParams.get_logSumExpSize();
    auxOut->b1UsedCoreNum = td.singleCoreParams.get_usedCoreNum();
    auxOut->b1MmResUbSize = td.singleCoreTensorSize.get_mmResUbSize();
    auxOut->b1Bmm2ResUbSize = td.singleCoreTensorSize.get_bmm2ResUbSize();
    auxOut->b1MBaseSize = td.innerSplitParams.get_mBaseSize();
    auxOut->b1S2BaseSize = td.innerSplitParams.get_s2BaseSize();
    // FD accum 行距：kernel 用 constexpr headDim（arch22 = 512）写 accum，host 必须同值。
    auxOut->b1HeadDim = sfaInfoInOut->qkHeadDim;

    outUsedCoreNum = tiling.GetUsedCoreNum();
    outWorkspaceSize = tiling.GetWorkspaceSizeValue();
    outLibApiSize = tiling.GetLibApiSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::GetExpectedShape(gert::Shape &shapeExpected,
    const MPSTilingShapeCompareParam &param, const MPSLayout &layout) const
{
    if (layout == MPSLayout::BSND) {
        shapeExpected = gert::Shape({param.B, param.S, param.N, param.D});
    } else if (layout == MPSLayout::TND) {
        shapeExpected = gert::Shape({param.T, param.N, param.D});
    } else if (layout == MPSLayout::PA_BSND) {
        shapeExpected = gert::Shape({param.Bn, param.Bs, param.N, param.D});
    } else if (layout == MPSLayout::BNSG) {
        shapeExpected = gert::Shape({param.B, param.N, param.S, param.G});
    } else if (layout == MPSLayout::NTG) {
        shapeExpected = gert::Shape({param.N, param.T, param.G});
    } else {
        OP_LOGE(opName_, "layout %s is unsupported", MPSLayoutToSerialString(layout).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CompareShape(MPSTilingShapeCompareParam &param,
    const gert::Shape &shape, const MPSLayout &layout, const std::string &name) const
{
    gert::Shape shapeExpected;
    if (GetExpectedShape(shapeExpected, param, layout) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (shape.GetDimNum() != shapeExpected.GetDimNum()) {
        OP_LOGE(opName_,
            "%s dimension is %zu, expected dimension is %zu.",
            name.c_str(), shape.GetDimNum(), shapeExpected.GetDimNum());
        return ge::GRAPH_FAILED;
    }

    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        if (shape.GetDim(i) != shapeExpected.GetDim(i)) {
            OP_LOGE(opName_, "%s layout is %s, shape is %s, expected shape is %s.",
                name.c_str(), MPSLayoutToSerialString(layout).c_str(),
                GetShapeStr(shape).c_str(), GetShapeStr(shapeExpected).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

void MPSTilingCheck::LogErrorDtypeSupport(const std::vector<ge::DataType> &expectDtypeList,
    const ge::DataType &actualDtype, const std::string &name) const
{
    std::ostringstream oss;
    for (size_t i = 0; i < expectDtypeList.size(); ++i) {
        oss << MPSDataTypeToSerialString(expectDtypeList[i]);
        if (i < expectDtypeList.size() - 1) {
            oss << ", ";
        }
    }
    OP_LOGE(opName_, "Tensor %s only supports dtype %s, but got %s",
        name.c_str(), oss.str().c_str(), MPSDataTypeToSerialString(actualDtype).c_str());
}

ge::graphStatus MPSTilingCheck::CheckDtypeSupport(const gert::CompileTimeTensorDesc *desc,
    const std::string &name) const
{
    if (desc != nullptr) {
        const auto& it = DTYPE_SUPPORT_MAP.find(name);
        OP_CHECK_IF(it == DTYPE_SUPPORT_MAP.end(),
            OP_LOGE(opName_, "%s datatype support list should be specify in DTYPE_SUPPORT_MAP", name.c_str()),
            return ge::GRAPH_FAILED);
        auto &expectDtypeList = it->second;
        OP_CHECK_IF(std::find(
            expectDtypeList.begin(), expectDtypeList.end(), desc->GetDataType()) == expectDtypeList.end(),
            LogErrorDtypeSupport(expectDtypeList, desc->GetDataType(), name),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

template <typename T>
void MPSTilingCheck::LogErrorNumberSupport(const std::vector<T> &expectNumberList,
    const T &actualValue, const std::string &name, const std::string subName) const
{
    std::ostringstream oss;
    for (size_t i = 0; i < expectNumberList.size(); ++i) {
        oss << std::to_string(expectNumberList[i]);
        if (i < expectNumberList.size() - 1) {
            oss << ", ";
        }
    }

    OP_LOGE(opName_, "%s %s only supports %s, but got %s",
              name.c_str(), subName.c_str(), oss.str().c_str(), std::to_string(actualValue).c_str());
}

template <typename T>
void MPSTilingCheck::LogErrorDimNumSupport(const std::vector<T> &expectNumberList,
    const T &actualValue, const std::string &name) const
{
    LogErrorNumberSupport(expectNumberList, actualValue, name, "dimension");
}

ge::graphStatus MPSTilingCheck::CheckDimNumInLayoutSupport(const MPSLayout &layout,
    const gert::StorageShape *shape, const std::string &name) const
{
    const auto& dimIt = SFA_LAYOUT_DIM_MAP.find(layout);
    OP_CHECK_IF(shape->GetStorageShape().GetDimNum() != dimIt->second,
        OP_LOGE(opName_, "When layout is %s, %s dimension should be %zu, but it's %zu",
            MPSLayoutToSerialString(layout).c_str(), name.c_str(), dimIt->second,
            shape->GetStorageShape().GetDimNum()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckDimNumSupport(const gert::StorageShape *shape,
    const std::vector<size_t> &expectDimNumList, const std::string &name) const
{
    if (shape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }

    if (std::find(expectDimNumList.begin(), expectDimNumList.end(),
        shape->GetStorageShape().GetDimNum()) == expectDimNumList.end()) {
        LogErrorDimNumSupport(expectDimNumList, shape->GetStorageShape().GetDimNum(), name);
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

void MPSTilingCheck::LogErrorLayoutSupport(const std::vector<MPSLayout> &expectLayoutList,
    const MPSLayout &actualLayout, const std::string &name) const
{
    std::ostringstream oss;
    for (size_t i = 0; i < expectLayoutList.size(); ++i) {
        oss << MPSLayoutToSerialString(expectLayoutList[i]);
        if (i < expectLayoutList.size() - 1) {
            oss << ", ";
        }
    }
    OP_LOGE(opName_, "Tensor %s only supports layout %s, but got %s",
        name.c_str(), oss.str().c_str(), MPSLayoutToSerialString(actualLayout).c_str());
}

ge::graphStatus MPSTilingCheck::CheckLayoutSupport(const MPSLayout &actualLayout, const std::string &name) const
{
    const auto& it = LAYOUT_SUPPORT_MAP.find(name);
    OP_CHECK_IF(it == LAYOUT_SUPPORT_MAP.end(),
        OP_LOGE(opName_, "%s layout support list should be specify in LAYOUT_SUPPORT_MAP", name.c_str()),
        return ge::GRAPH_FAILED);
    auto &expectLayoutList = it->second;
    OP_CHECK_IF(std::find(
        expectLayoutList.begin(), expectLayoutList.end(), actualLayout) == expectLayoutList.end(),
        LogErrorLayoutSupport(expectLayoutList, actualLayout, name),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSingleParaQuery() const
{
    const std::vector<size_t> queryDimNumList = {DIM_NUM_THREE, DIM_NUM_FOUR};
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(opParamInfo_.query.desc, QUERY_NAME) ||
        ge::GRAPH_SUCCESS != CheckLayoutSupport(qLayout_, QUERY_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(opParamInfo_.query.shape, queryDimNumList, QUERY_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumInLayoutSupport(qLayout_, opParamInfo_.query.shape, QUERY_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSingleParaKey() const
{
    const std::vector<size_t> keyDimNumList = {DIM_NUM_FOUR, DIM_NUM_THREE};
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(opParamInfo_.key.desc, KEY_NAME) ||
        ge::GRAPH_SUCCESS != CheckLayoutSupport(kvLayout_, KEY_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumSupport(opParamInfo_.key.shape, keyDimNumList, KEY_NAME) ||
        ge::GRAPH_SUCCESS != CheckDimNumInLayoutSupport(kvLayout_, opParamInfo_.key.shape, KEY_NAME)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSingleParaNumHeads() const
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSingleParaKvHeadNums() const
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSingleParaSparseMode() const
{
    OP_CHECK_IF((*opParamInfo_.sparseMode != 3 && *opParamInfo_.sparseMode != 0),
        OP_LOGE(opName_, "sparseMode must == 0/3, but got: %ld.", *opParamInfo_.sparseMode),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSingleParaSparseBlockSize() const
{
    OP_CHECK_IF((*opParamInfo_.sparseBlockSize <= 0 || *opParamInfo_.sparseBlockSize > 128 ||
        (static_cast<uint64_t>(*opParamInfo_.sparseBlockSize) & static_cast<uint64_t>(*opParamInfo_.sparseBlockSize - 1L)) != 0UL),
        OP_LOGE(opName_, "sparseBlockSize should be be in range [1, 128] and be a power of 2, but got: %ld.",
            *opParamInfo_.sparseBlockSize),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF((npuArch_ == NpuArch::DAV_3510 && *opParamInfo_.sparseBlockSize != 1),
        OP_LOGE(opName_, "when soc version is Ascend950, sparse_block_size only support 1, but now is %d.",
        *opParamInfo_.sparseBlockSize), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSingleParaSlotOut() const
{
    if (ge::GRAPH_SUCCESS != CheckDtypeSupport(opParamInfo_.slotOut.desc, SLOT_OUT_NAME)) {
        return ge::GRAPH_FAILED;
    }
    if (opParamInfo_.slotOut.shape == nullptr) {
        OP_LOGE(opName_, "Shape of tensor slot_out is nullptr");
        return ge::GRAPH_FAILED;
    }
    const size_t dimNum = opParamInfo_.slotOut.shape->GetStorageShape().GetDimNum();
    if (dimNum != DIM_NUM_TWO) {
        OP_LOGE(opName_, "slot_out should be 2-D {B, TOPK}, but got dimNum: %zu.", dimNum);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSingleParaPreTokens() const
{
    OP_CHECK_IF((*opParamInfo_.preTokens != INT64_MAX),
        OP_LOGE(opName_, "preTokens should be 9223372036854775807, but got: %ld.", *opParamInfo_.preTokens),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSingleParaNextTokens() const
{
    OP_CHECK_IF((*opParamInfo_.nextTokens != INT64_MAX),
        OP_LOGE(opName_, "nextTokens should be 9223372036854775807, but got: %ld.", *opParamInfo_.nextTokens),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSinglePara() const
{
    if (ge::GRAPH_SUCCESS != CheckSingleParaQuery() ||
        ge::GRAPH_SUCCESS != CheckSingleParaKey() ||
        ge::GRAPH_SUCCESS != CheckSingleParaSlotOut() ||
        ge::GRAPH_SUCCESS != CheckSingleParaNumHeads() ||
        ge::GRAPH_SUCCESS != CheckSingleParaKvHeadNums() ||
        ge::GRAPH_SUCCESS != CheckSingleParaSparseMode() ||
        ge::GRAPH_SUCCESS != CheckSingleParaSparseBlockSize() ||
        ge::GRAPH_SUCCESS != CheckSingleParaPreTokens() ||
        ge::GRAPH_SUCCESS != CheckSingleParaNextTokens()) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckRopeExistence()
{

    OP_CHECK_IF(*opParamInfo_.attentionMode != 2,
        OP_LOGE(opName_, "attentionMode only support 2."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.queryRope.desc == nullptr || opParamInfo_.queryRope.tensor == nullptr,
        OP_LOGE(opName_, "In Mla situation, queryRope should not be null"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckExists(const void *pointer, const std::string &name) const
{
    OP_CHECK_IF(pointer == nullptr,
        OP_LOGE(opName_, "%s should not be null", name.c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckNotExists(const void *pointer, const std::string &name) const
{
    OP_CHECK_IF(pointer != nullptr,
        OP_LOGE(opName_, "%s should be null", name.c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckExistsByMap(const std::map<std::string, const void *> &paramMap) const
{
    for (const auto& kv : paramMap) {
        if (CheckExists(kv.second, kv.first) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckNotExistsByMap(const std::map<std::string, const void *> &paramMap) const
{
    for (const auto& kv : paramMap) {
        if (CheckNotExists(kv.second, kv.first) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckExistenceByMap(std::map<std::string, const void *> &existMap,
    std::map<std::string, const void *> &notExistMap) const
{
    if (CheckExistsByMap(existMap) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckNotExistsByMap(notExistMap) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

template <typename T>
ge::graphStatus MPSTilingCheck::CheckAttrValueByMap(std::map<std::string, std::pair<const T *, T>> &attrMap) const
{
    for (auto const &kv : attrMap) {
        const std::string &name = kv.first;
        const std::pair<const T *, T> &pointerValuePair = kv.second;
        if (pointerValuePair.first == nullptr) {
            OP_LOGE(opName_, "Attr %s should not be nullptr", name.c_str());
            return ge::GRAPH_FAILED;
        }

        if (*(pointerValuePair.first) != pointerValuePair.second) {
            std::ostringstream ossExpect;
            ossExpect << std::to_string(pointerValuePair.second);
            std::ostringstream ossActual;
            ossActual << std::to_string(*(pointerValuePair.first));
            OP_LOGE(opName_,
                "%s value should be %s, but got %s",
                name.c_str(),
                ossExpect.str().c_str(),
                ossActual.str().c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckParaExistenceMlaNoquant() const
{
    if (kvStorageMode_ != KvStorageMode::PAGE_ATTENTION) {
        return ge::GRAPH_SUCCESS;
    }
    std::map<std::string, const void *> mlaNoquantParamExistMap = {
        {"actualSeqLengths", opParamInfo_.actualSeqLengths.tensor},
    };
    std::map<std::string, const void *> mlaNoquantParamNotExistMap = {};
    if (CheckExistenceByMap(mlaNoquantParamExistMap, mlaNoquantParamNotExistMap) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckParaExistenceMla() const
{
    return CheckParaExistenceMlaNoquant();
}

ge::graphStatus MPSTilingCheck::CheckParaExistence()
{
    if (ge::GRAPH_SUCCESS != CheckRopeExistence()) {
        return ge::GRAPH_FAILED;
    }

    return CheckParaExistenceMla();
}

ge::graphStatus MPSTilingCheck::GetActualSeqLenSize(uint32_t &size, const gert::Tensor *tensor,
    const MPSLayout &layout, const std::string &name) const
{
    if (tensor == nullptr) {
        OP_LOGE(opName_, "when layout of query is %s, %s must be provided.",
            MPSLayoutToSerialString(layout).c_str(), name.c_str());
        return ge::GRAPH_FAILED;
    }
    int64_t shapeSize = tensor->GetShapeSize();
    if (shapeSize <= 0) {
        OP_LOGE(opName_, "the shape size of %s is %ld, it should be greater than 0.",
            name.c_str(), shapeSize);
        return ge::GRAPH_FAILED;
    }
    size = static_cast<uint32_t>(shapeSize);
    return ge::GRAPH_SUCCESS;
}

void MPSTilingCheck::SetMPSShapeCompare()
{
    queryShapeCmp_ = opParamInfo_.query.shape->GetStorageShape();
    topkShapeCmp_ = opParamInfo_.slotOut.shape->GetStorageShape();
    keyShapeCmp_ = opParamInfo_.key.shape->GetStorageShape();
    valueShapeCmp_ = opParamInfo_.value.shape->GetStorageShape();
    attenOutShapeCmp_ = opParamInfo_.attenOut.shape->GetStorageShape();
    queryRopeShapeCmp_ = opParamInfo_.queryRope.tensor->GetStorageShape();
    keyRopeShapeCmp_ = opParamInfo_.keyRope.tensor->GetStorageShape();
    softmaxMaxShapeCmp_ = opParamInfo_.softmaxMax.shape->GetStorageShape();
    softmaxSumShapeCmp_ = opParamInfo_.softmaxSum.shape->GetStorageShape();
}

ge::graphStatus MPSTilingCheck::CheckBlockTable() const
{

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckDTypeConsistency(const ge::DataType &actualDtype,
    const ge::DataType &expectDtype, const std::string &name) const
{
    if (actualDtype != expectDtype) {
        OP_LOGE(opName_, "%s dtype should be %s, but it's %s.", name.c_str(),
            MPSDataTypeToSerialString(expectDtype).c_str(),
            MPSDataTypeToSerialString(actualDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckQRopeShape()
{

    if (qRopePacked_) {
        return ge::GRAPH_SUCCESS;
    }
    MPSTilingShapeCompareParam shapeParams;
    shapeParams.B = bSize_;
    shapeParams.N = n1Size_;
    shapeParams.S = s1Size_;
    shapeParams.D = ropeHeadDim_;
    shapeParams.T = qTSize_;
    return CompareShape(shapeParams, queryRopeShapeCmp_, qLayout_, QUERY_ROPE_NAME);
}

ge::graphStatus MPSTilingCheck::CheckTopkShape()
{
    const size_t dimNum = topkShapeCmp_.GetDimNum();
    OP_CHECK_IF(dimNum != DIM_NUM_TWO,
        OP_LOGE(opName_, "slot_out should be 2-D {B, TOPK}, but got dimNum: %zu.", dimNum),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(static_cast<uint32_t>(topkShapeCmp_.GetDim(1)) !=
                    sparseBlockCount_ * asu_kv_core::MTP_FACTOR,
        OP_LOGE(opName_, "slot_out last dim(%ld) should equal sparseBlockCount(%u) * mtp_factor(%u).",
                topkShapeCmp_.GetDim(1), sparseBlockCount_, asu_kv_core::MTP_FACTOR),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckAttenOutShape()
{
    MPSTilingShapeCompareParam shapeParams;
    shapeParams.B = bSize_;
    shapeParams.N = n1Size_;
    shapeParams.S = s1Size_;
    shapeParams.D = vHeadDim_;
    shapeParams.T = qTSize_;
    if (CompareShape(shapeParams, attenOutShapeCmp_, outLayout_, ATTEN_OUT_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSoftmaxMaxShape()
{
    if (sfaInfo_.fusedMode) {
        return ge::GRAPH_SUCCESS;
    }
    if (*opParamInfo_.returnSoftmaxLse) {
        MPSTilingShapeCompareParam shapeParams;
        shapeParams.B = bSize_;
        shapeParams.N = n2Size_;
        shapeParams.S = s1Size_;
        shapeParams.T = qTSize_;
        shapeParams.G = n1Size_/n2Size_;
        if (CompareShape(shapeParams, softmaxMaxShapeCmp_, softmaxMaxLayout_, SOFTMAX_MAX_NAME) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
    }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSoftmaxSumShape()
{
    if (sfaInfo_.fusedMode) {
        return ge::GRAPH_SUCCESS;
    }
    if (*opParamInfo_.returnSoftmaxLse) {
        MPSTilingShapeCompareParam shapeParams;
        shapeParams.B = bSize_;
        shapeParams.N = n2Size_;
        shapeParams.S = s1Size_;
        shapeParams.D = vHeadDim_;
        shapeParams.T = qTSize_;
        shapeParams.G = n1Size_/n2Size_;
        if (CompareShape(shapeParams, softmaxSumShapeCmp_, softmaxSumLayout_, SOFTMAX_SUM_NAME) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckAttenOut()
{
    if (ge::GRAPH_SUCCESS != CheckDTypeConsistency(opParamInfo_.attenOut.desc->GetDataType(),
        inputQType_, ATTEN_OUT_NAME) ||
        ge::GRAPH_SUCCESS != CheckAttenOutShape() ||
        ge::GRAPH_SUCCESS != CheckSoftmaxMaxShape() ||
        ge::GRAPH_SUCCESS != CheckSoftmaxSumShape()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus MPSTilingCheck::CheckSoftmaxMax()
{
    if (*opParamInfo_.returnSoftmaxLse) {
        OP_CHECK_IF(opParamInfo_.softmaxMax.shape->GetStorageShape().GetShapeSize() == 0,
            OP_LOGE(opName_, "When return_softmax_lse is true, SoftmaxMax tensor cannot be empty tensor."),
                return ge::GRAPH_FAILED);
        OP_CHECK_IF(opParamInfo_.softmaxMax.desc->GetDataType() != ge::DT_FLOAT,
            OP_LOGE(opName_, "SoftmaxMax's dtype must be FLOAT."),
                return ge::GRAPH_FAILED);
        if (ge::GRAPH_SUCCESS != CheckAttenOutShape()) {
                return ge::GRAPH_FAILED;
        }
    } else {
        if (opParamInfo_.softmaxMax.shape->GetStorageShape().GetShapeSize() != 0) {
            OP_LOGW(opName_, "When return_softmax_lse is false, SoftmaxMax tensor must be empty tensor.");
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckSoftmaxSum()
{
    if (*opParamInfo_.returnSoftmaxLse) {
        OP_CHECK_IF(opParamInfo_.softmaxSum.shape->GetStorageShape().GetShapeSize() == 0,
            OP_LOGE(opName_, "When return_softmax_lse is true, softmaxSum tensor cannot be empty tensor."),
                return ge::GRAPH_FAILED);
        OP_CHECK_IF(opParamInfo_.softmaxSum.desc->GetDataType() != ge::DT_FLOAT,
            OP_LOGE(opName_, "softmaxSum's dtype must be FLOAT."),
                return ge::GRAPH_FAILED);
    } else {
        if (opParamInfo_.softmaxSum.shape->GetStorageShape().GetShapeSize() != 0) {
            OP_LOGW(opName_, "When return_softmax_lse is false, softmaxSum tensor must be empty tensor.");
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckQRope()
{
    if (ge::GRAPH_SUCCESS != CheckDTypeConsistency(opParamInfo_.queryRope.desc->GetDataType(),
        inputQType_, QUERY_ROPE_NAME) ||
        ge::GRAPH_SUCCESS != CheckQRopeShape()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckTopK()
{
    if (ge::GRAPH_SUCCESS != CheckTopkShape()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckVAndKRopeShapeForBatchContinuous()
{
    MPSTilingShapeCompareParam shapeParams;
    shapeParams.B = bSize_;
    shapeParams.N = n2Size_;
    shapeParams.S = s2Size_;
    shapeParams.T = kvTSize_;
    shapeParams.D = qkHeadDim_;
    if (CompareShape(shapeParams, keyShapeCmp_, kvLayout_, KEY_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    shapeParams.D = vHeadDim_;
    if (CompareShape(shapeParams, valueShapeCmp_, kvLayout_, VALUE_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    shapeParams.D = ropeHeadDim_;
    if (CompareShape(shapeParams, keyRopeShapeCmp_, kvLayout_, KEY_ROPE_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

uint32_t MPSMlaTiling::GetTypeSize(ge::DataType dtype) const
{
    uint32_t typeSize = NUM_BYTES_FLOAT16;
    switch (dtype) {
        case ge::DT_FLOAT16:
            typeSize = NUM_BYTES_FLOAT16;
            break;
        case ge::DT_BF16:
            typeSize = NUM_BYTES_BF16;
            break;
#if ASU_KVQ_ENABLE
        case ge::DT_FLOAT8_E4M3FN:
            typeSize = 1U;
            break;
        // int8 与 fp8 同为 1B：外部 packed KV 行宽 656B / 内部 672B 都不变。
        case ge::DT_INT8:
            typeSize = 1U;
            break;
#endif
        default:
            typeSize = NUM_BYTES_FLOAT16;
    }
    return typeSize;
}

ge::graphStatus MPSTilingCheck::CheckVAndKRopeShapeForPageAttention()
{
    int64_t blockNum = keyShapeCmp_.GetDim(0);
    OP_CHECK_IF(blockNum <= 0,
        OP_LOGE(opName_, "The first dim(%ld) of key should be greater than 0", blockNum),
        return ge::GRAPH_FAILED);
    MPSTilingShapeCompareParam shapeParams;
    shapeParams.Bn = blockNum;
    shapeParams.N = n2Size_;
    shapeParams.Bs = blockSize_;
    shapeParams.D = vHeadDim_;
    shapeParams.T = kvTSize_;
    if (CompareShape(shapeParams, valueShapeCmp_, kvLayout_, VALUE_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    shapeParams.D = ropeHeadDim_;
    if (CompareShape(shapeParams, keyRopeShapeCmp_, kvLayout_, KEY_ROPE_NAME) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckVAndKRopeShape()
{
    if (kvStorageMode_ == KvStorageMode::BATCH_CONTINUOUS) {
        return CheckVAndKRopeShapeForBatchContinuous();
    }

    if (kvStorageMode_ == KvStorageMode::PAGE_ATTENTION) {
        return CheckVAndKRopeShapeForPageAttention();
    }

    OP_LOGE(opName_, "storage mode of key and value is %u, it is incorrect.", static_cast<uint32_t>(kvStorageMode_));
    return ge::GRAPH_FAILED;
}

ge::graphStatus MPSTilingCheck::CheckVAndKRope()
{

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckActualSeqLensQ()
{
    if (ge::GRAPH_SUCCESS != CheckActualSeqLensQDType() ||
        ge::GRAPH_SUCCESS != CheckActualSeqLensQShape()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckActualSeqLensQDType()
{
    if (opParamInfo_.actualSeqLengthsQ.tensor == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (opParamInfo_.actualSeqLengthsQ.desc == nullptr) {
        OP_LOGE(opName_, "actualSeqLengthsQ is not empty,"
            "but actualSeqLengthsQ's dtype is nullptr.");
            return ge::GRAPH_FAILED;
    }
    if (opParamInfo_.actualSeqLengthsQ.desc->GetDataType() != ge::DT_INT32) {
        OP_LOGE(opName_, "actualSeqLengthsQ's dtype is %s, it should be DT_INT32.",
            MPSDataTypeToSerialString(opParamInfo_.actualSeqLengthsQ.desc->GetDataType()).c_str());
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckActualSeqLensQShape()
{
    if (opParamInfo_.actualSeqLengthsQ.tensor == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    uint32_t shapeSize = 0;
    if (GetActualSeqLenSize(shapeSize, opParamInfo_.actualSeqLengthsQ.tensor, qLayout_, "actualSeqLengthsQ") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (shapeSize != bSize_) {
        OP_LOGE(opName_, "actualSeqLengthsQ shape size is %u, it should be equal to batch size[%u]",
            shapeSize, bSize_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckActualSeqLens()
{
    if (std::string(opParamInfo_.layoutKV) == "TND" && opParamInfo_.actualSeqLengths.tensor == nullptr) {
        OP_LOGE(opName_,
                  "when the layout of key and value is TND, "
                  "the actualSeqLengths of key and value should not be empty.");
        return ge::GRAPH_PARAM_INVALID;
    }
    if (ge::GRAPH_SUCCESS != CheckActualSeqLensDType() ||
        ge::GRAPH_SUCCESS != CheckActualSeqLensShape()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckActualSeqLensDType()
{
    if (opParamInfo_.actualSeqLengths.tensor == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    if (opParamInfo_.actualSeqLengths.desc == nullptr) {
        OP_LOGE(opName_, "actualSeqLengths is not empty,"
            "but actualSeqLengths's dtype is nullptr.");
            return ge::GRAPH_FAILED;
    }
    if (opParamInfo_.actualSeqLengths.desc->GetDataType() != ge::DT_INT32) {
        OP_LOGE(opName_, "actualSeqLengths's dtype is %s, it should be DT_INT32.",
            MPSDataTypeToSerialString(opParamInfo_.actualSeqLengths.desc->GetDataType()).c_str());
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckActualSeqLensShape()
{
    if (opParamInfo_.actualSeqLengths.tensor == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    uint32_t shapeSize = 0;
    if(GetActualSeqLenSize(shapeSize, opParamInfo_.actualSeqLengths.tensor, kvLayout_, "actualSeqLengths") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (shapeSize != bSize_) {
        OP_LOGE(opName_, "actualSeqLengths shape size is %u, it should be equal to batch size[%u].",
            shapeSize, bSize_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckMultiParaConsistency()
{
    SetMPSShapeCompare();
    if (ge::GRAPH_SUCCESS != CheckVAndKRope()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckQRope()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckTopK()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckAttenOut()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckSoftmaxMax()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckSoftmaxSum()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckActualSeqLensQ()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckActualSeqLens()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckBlockTable()) { return ge::GRAPH_FAILED; }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckFeatureMlaNoQuantShape() const
{
    OP_CHECK_IF(bSize_ <= 0,
        OP_LOGE(opName_, "batch_size should be greater than 0, but got %u", bSize_),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(qTSize_ <= 0 && (qLayout_ == MPSLayout::TND),
        OP_LOGE(opName_, "T_size of query should be greater than 0, but got %u", qTSize_),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(n1Size_ <= 0,
        OP_LOGE(opName_, "q_head_num should be greater than 0, but got %u", n1Size_),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(n2Size_ != 1,
        OP_LOGE(opName_, "kv_head_num should be 1, but got %u", n2Size_),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(n1Size_ % n2Size_ != 0,
        OP_LOGE(opName_, "q_head_num(%u) must be divisible by kv_head_num(%u)", n1Size_, n2Size_),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(gSize_ < 1 || (gSize_ > 64 && gSize_ != 128),
        OP_LOGE(opName_, "group num should be in 1 ~ 64, 128, but got %u", gSize_),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(qkHeadDim_ != 512,
        OP_LOGE(opName_, "qk_head_dim only support 512, but got %u", qkHeadDim_),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(qkHeadDim_ != vHeadDim_,
        OP_LOGE(opName_, "qk_head_dim[%u] should be equal to v_head_dim[%u]", qkHeadDim_, vHeadDim_),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(ropeHeadDim_ != 64,
        OP_LOGE(opName_, "rope_head_dim should be 64, but got %u", ropeHeadDim_),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckFeatureMlaNoQuantLayout() const
{
    const std::vector<std::string> layoutSupportList = {
        "BSND",
        "TND"
    };
    std::string layoutQuery = opParamInfo_.layoutQuery;
    OP_CHECK_IF(std::find(layoutSupportList.begin(), layoutSupportList.end(), layoutQuery) == layoutSupportList.end(),
        OP_LOGE(opName_, "layoutQuery only supports BSND/TND, but got %s", layoutQuery.c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckFeatureMlaNoQuantDtype() const
{
    OP_CHECK_IF(inputQType_ != ge::DT_BF16 && inputQType_ != ge::DT_FLOAT16,
        OP_LOGE(opName_, "query dtype only support %s and %s, but got %s",
            MPSDataTypeToSerialString(ge::DT_BF16).c_str(), MPSDataTypeToSerialString(ge::DT_FLOAT16).c_str(),
            MPSDataTypeToSerialString(inputQType_).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckFeatureMlaNoquantPa() const
{
    if (kvStorageMode_ != KvStorageMode::PAGE_ATTENTION) {
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(blockSize_ <= 0 || blockSize_ > static_cast<int32_t>(MAX_BLOCK_SIZE),
        OP_LOGE(opName_, "when page attention is enabled, block_size(%d) should be in range (0, %u].",
        blockSize_, MAX_BLOCK_SIZE), return ge::GRAPH_FAILED);

    OP_CHECK_IF(blockSize_ % 16 > 0,
        OP_LOGE(opName_, "when page attention is enabled, block_size(%d) should be 16-aligned.",
        blockSize_), return ge::GRAPH_FAILED);

    OP_CHECK_IF(blockSize_ % sparseBlockSize_ > 0,
        OP_LOGE(opName_, "when page attention is enabled, block_size(%d) must be divided by sparse_block_size(%d), but now the remainder is %d.",
        blockSize_, sparseBlockSize_, blockSize_ % sparseBlockSize_), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckFeatureMlaNoquant() const
{
    if (ge::GRAPH_SUCCESS != CheckFeatureMlaNoQuantShape()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckFeatureMlaNoQuantLayout()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckFeatureMlaNoQuantDtype()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckFeatureMlaNoquantPa()) { return ge::GRAPH_FAILED; }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSTilingCheck::CheckFeatureMla() const
{
    return CheckFeatureMlaNoquant();
}

ge::graphStatus MPSTilingCheck::CheckFeature() const
{
    if (ge::GRAPH_SUCCESS != CheckFeatureMla()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

void MPSTilingCheck::Init()
{
    opName_ = sfaInfo_.opName;
    platformInfo_ = sfaInfo_.platformInfo;
    opParamInfo_ = sfaInfo_.opParamInfo;
    npuArch_ = sfaInfo_.npuArch;
    isA5_ = sfaInfo_.isA5;

    bSize_ = sfaInfo_.bSize;
    n1Size_ = sfaInfo_.n1Size;
    n2Size_ = sfaInfo_.n2Size;
    s1Size_ = sfaInfo_.s1Size;
    s2Size_ = sfaInfo_.s2Size;
    gSize_ = sfaInfo_.gSize;
    qkHeadDim_ = sfaInfo_.qkHeadDim;
    vHeadDim_ = sfaInfo_.vHeadDim;
    ropeHeadDim_ = sfaInfo_.ropeHeadDim;
    qRopePacked_ = sfaInfo_.qRopePacked;
    maxBlockNumPerBatch_ = sfaInfo_.maxBlockNumPerBatch;
    qTSize_ = sfaInfo_.qTSize;
    kvTSize_ = sfaInfo_.kvTSize;
    blockSize_ = sfaInfo_.blockSize;
    sparseBlockCount_ = sfaInfo_.sparseBlockCount;
    sparseBlockSize_ = sfaInfo_.sparseBlockSize;

    inputQType_ = sfaInfo_.inputQType;
    inputKvType_ = sfaInfo_.inputKvType;
    inputQRopeType_ = sfaInfo_.inputQRopeType;
    inputKRopeType_ = sfaInfo_.inputKRopeType;
    outputType_ = sfaInfo_.outputType;

    qLayout_ = sfaInfo_.qLayout;
    topkLayout_ = sfaInfo_.topkLayout;
    kvLayout_ = sfaInfo_.kvLayout;
    outLayout_ = sfaInfo_.outLayout;
    softmaxMaxLayout_ = sfaInfo_.softmaxMaxLayout;
    softmaxSumLayout_ = sfaInfo_.softmaxSumLayout;

    kvStorageMode_ = sfaInfo_.kvStorageMode;
    l2CacheSize_ = sfaInfo_.l2CacheSize;
}

ge::graphStatus MPSTilingCheck::Process()
{
    Init();
    if (CheckSinglePara() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckParaExistence() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckFeature() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckMultiParaConsistency() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool MPSInfoParser::HasAxis(const MPSAxis &axis, const MPSLayout &layout, const gert::Shape &shape) const
{
    const auto& layoutIt = SFA_LAYOUT_AXIS_MAP.find(layout);
    if (layoutIt == SFA_LAYOUT_AXIS_MAP.end()) {
        return false;
    }

    const std::vector<MPSAxis>& axes = layoutIt->second;
    const auto& axisIt = std::find(axes.begin(), axes.end(), axis);
    if (axisIt == axes.end()) {
        return false;
    }
    const auto& dimIt = SFA_LAYOUT_DIM_MAP.find(layout);
    if (dimIt == SFA_LAYOUT_DIM_MAP.end() || dimIt->second != shape.GetDimNum()) {
        return false;
    }
    return true;
}

size_t MPSInfoParser::GetAxisIdx(const MPSAxis &axis, const MPSLayout &layout) const
{
    const std::vector<MPSAxis>& axes = SFA_LAYOUT_AXIS_MAP.find(layout)->second;
    const auto& axisIt = std::find(axes.begin(), axes.end(), axis);
    return std::distance(axes.begin(), axisIt);
}

uint32_t MPSInfoParser::GetAxisNum(const gert::Shape &shape, const MPSAxis &axis,const MPSLayout &layout) const
{
    return HasAxis(axis, layout, shape) ? shape.GetDim(GetAxisIdx(axis, layout)) : invalidDimValue_;
}

ge::graphStatus MPSInfoParser::CheckRequiredInOutExistence() const
{
    OP_CHECK_IF(opParamInfo_.query.shape == nullptr, OP_LOGE(opName_, "Shape of tensor query is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.query.desc == nullptr, OP_LOGE(opName_, "Desc of tensor query is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.key.shape == nullptr, OP_LOGE(opName_, "Shape of tensor k is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.key.desc == nullptr, OP_LOGE(opName_, "Desc of tensor k is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.value.shape == nullptr, OP_LOGE(opName_, "Shape of tensor value is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.value.desc == nullptr, OP_LOGE(opName_, "Desc of tensor value is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.slotOut.shape == nullptr, OP_LOGE(opName_, "Shape of tensor slot_out is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.slotOut.desc == nullptr, OP_LOGE(opName_, "Desc of tensor slot_out is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.attenOut.shape == nullptr, OP_LOGE(opName_, "Shape of tensor output is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.attenOut.desc == nullptr, OP_LOGE(opName_, "Desc of tensor output is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.softmaxMax.shape == nullptr, OP_LOGE(opName_, "Shape of tensor softmaxMax is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.softmaxMax.desc == nullptr, OP_LOGE(opName_, "Desc of tensor softmaxMax is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.softmaxSum.shape == nullptr, OP_LOGE(opName_, "Shape of tensor softmaxSum is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.softmaxSum.desc == nullptr, OP_LOGE(opName_, "Desc of tensor softmaxSum is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.queryRope.tensor == nullptr, OP_LOGE(opName_, "Shape of queryRope is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.queryRope.desc == nullptr, OP_LOGE(opName_, "Desc of queryRope is nullptr"),
               return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::CheckRequiredAttrExistence() const
{
    OP_CHECK_IF(opParamInfo_.layoutQuery == nullptr, OP_LOGE(opName_, "attr layoutQuery is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.layoutKV == nullptr, OP_LOGE(opName_, "attr layoutKV is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.sparseBlockSize == nullptr, OP_LOGE(opName_, "attr sparseBlockSize is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.scaleValue == nullptr, OP_LOGE(opName_, "attr scaleValue is nullptr"),
               return ge::GRAPH_FAILED);
    OP_CHECK_IF(opParamInfo_.sparseMode == nullptr, OP_LOGE(opName_, "attr sparseMode is nullptr"),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::CheckRequiredParaExistence() const
{
    if (CheckRequiredInOutExistence() != ge::GRAPH_SUCCESS ||
        CheckRequiredAttrExistence() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetActualSeqLenSize(uint32_t &size, const gert::Tensor *tensor,
    MPSLayout &layout, const std::string &name) const
{
    if ((tensor == nullptr)) {
        OP_LOGE(opName_, "when layout of query is %s, %s must be provided.",
            MPSLayoutToSerialString(layout).c_str(), name.c_str());
        return ge::GRAPH_FAILED;
    }
    int64_t shapeSize = tensor->GetShapeSize();
    if (shapeSize <= 0) {
        OP_LOGE(opName_, "the shape size of %s is %ld, it should be greater than 0.",
            name.c_str(), shapeSize);
        return ge::GRAPH_FAILED;
    }
    size = static_cast<uint32_t>(shapeSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetActualSeqLenQSize(uint32_t &size)
{
    return GetActualSeqLenSize(size, opParamInfo_.actualSeqLengthsQ.tensor, qLayout_, "actualSeqLengthsQ");
}

ge::graphStatus MPSInfoParser::GetOpName()
{
    if (context_->GetNodeName() == nullptr) {
        OP_LOGE("AsuMissPackSfa", "opName got from TilingContext is nullptr");
        return ge::GRAPH_FAILED;
    }
    opName_ = context_->GetNodeName();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetNpuInfo()
{
    platformInfo_ = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo_ == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(opName_, "GetPlatformInfo is nullptr."), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo_);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(aicNum == 0 || aivNum == 0,
        OPS_REPORT_VECTOR_INNER_ERR(opName_, "num of core obtained is 0."), return GRAPH_FAILED);

    npuArch_ = ascendcPlatform.GetCurNpuArch();
    isA5_ = (npuArch_ == NpuArch::DAV_3510);
    if (npuArch_ != NpuArch::DAV_2201 && npuArch_ != NpuArch::DAV_3510) {
        OPS_REPORT_VECTOR_INNER_ERR(opName_, "Npu Arch Version[%d] is not support.", static_cast<int32_t>(npuArch_));
        return GRAPH_FAILED;
    }

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2CacheSize_);

    return ge::GRAPH_SUCCESS;
}

void MPSInfoParser::GetOptionalInputParaInfo()
{

    opParamInfo_.actualSeqLengthsQ.tensor = context_->GetOptionalInputTensor(ACT_SEQ_LEN_Q_INPUT_INDEX);
    opParamInfo_.actualSeqLengthsQ.desc = context_->GetOptionalInputDesc(ACT_SEQ_LEN_Q_INPUT_INDEX);
    opParamInfo_.actualSeqLengths.tensor = context_->GetOptionalInputTensor(ACT_SEQ_LEN_KV_INPUT_INDEX);
    opParamInfo_.actualSeqLengths.desc = context_->GetOptionalInputDesc(ACT_SEQ_LEN_KV_INPUT_INDEX);
    opParamInfo_.queryRope.tensor = context_->GetOptionalInputTensor(QUERY_ROPE_INPUT_INDEX);
    opParamInfo_.queryRope.desc = context_->GetOptionalInputDesc(QUERY_ROPE_INPUT_INDEX);
    opParamInfo_.keyRope.tensor = context_->GetOptionalInputTensor(KEY_ROPE_INPUT_INDEX);
    opParamInfo_.keyRope.desc = context_->GetOptionalInputDesc(KEY_ROPE_INPUT_INDEX);
}

void MPSInfoParser::GetInputParaInfo()
{
    opParamInfo_.query.desc = context_->GetInputDesc(QUERY_INPUT_INDEX);
    opParamInfo_.query.shape = context_->GetInputShape(QUERY_INPUT_INDEX);
    opParamInfo_.key.desc = context_->GetInputDesc(KEY_INPUT_INDEX);
    opParamInfo_.key.shape = context_->GetInputShape(KEY_INPUT_INDEX);
    opParamInfo_.value.desc = context_->GetInputDesc(VALUE_INPUT_INDEX);
    opParamInfo_.value.shape = context_->GetInputShape(VALUE_INPUT_INDEX);
    if (fusedMode_) {
        opParamInfo_.slotOut.desc = context_->GetInputDesc(FUSED_QUERY_INDEX_INPUT_INDEX);
        opParamInfo_.slotOut.shape = context_->GetInputShape(FUSED_QUERY_INDEX_INPUT_INDEX);
    } else {
        opParamInfo_.slotOut.desc = context_->GetInputDesc(SLOT_OUT_INPUT_INDEX);
        opParamInfo_.slotOut.shape = context_->GetInputShape(SLOT_OUT_INPUT_INDEX);
    }
    GetOptionalInputParaInfo();
}

void MPSInfoParser::GetOutputParaInfo()
{
    opParamInfo_.attenOut.desc = context_->GetOutputDesc(OUTPUT_INDEX);
    opParamInfo_.attenOut.shape = context_->GetOutputShape(OUTPUT_INDEX);
    if (fusedMode_) {
        vSoftmaxShape_ = gert::StorageShape({}, {});
        vSoftmaxDesc_.SetDataType(ge::DT_FLOAT);
        vSoftmaxDesc_.SetOriginFormat(ge::FORMAT_ND);
        vSoftmaxDesc_.SetStorageFormat(ge::FORMAT_ND);
        opParamInfo_.softmaxMax.desc = &vSoftmaxDesc_;
        opParamInfo_.softmaxMax.shape = &vSoftmaxShape_;
        opParamInfo_.softmaxSum.desc = &vSoftmaxDesc_;
        opParamInfo_.softmaxSum.shape = &vSoftmaxShape_;
        return;
    }
    opParamInfo_.softmaxMax.desc = context_->GetOutputDesc(SOFTMAXMAX_INDEX);
    opParamInfo_.softmaxMax.shape = context_->GetOutputShape(SOFTMAXMAX_INDEX);
    opParamInfo_.softmaxSum.desc = context_->GetOutputDesc(SOFTMAXSUM_INDEX);
    opParamInfo_.softmaxSum.shape = context_->GetOutputShape(SOFTMAXSUM_INDEX);
}

ge::graphStatus MPSInfoParser::GetAttrParaInfo()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "attrs got from ge is nullptr"),
               return ge::GRAPH_FAILED);

    opParamInfo_.layoutQuery = attrs->GetStr(LAYOUT_QUERY_ATTR_INDEX);
    opParamInfo_.layoutKV = attrs->GetStr(LAYOUT_KV_ATTR_INDEX);
    opParamInfo_.sparseBlockSize = attrs->GetAttrPointer<int64_t>(SPARSE_BLOCK_SIZE_ATTR_INDEX);
    opParamInfo_.scaleValue = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    opParamInfo_.sparseMode = attrs->GetAttrPointer<int64_t>(SPARSE_MODE_ATTR_INDEX);
    opParamInfo_.preTokens = attrs->GetAttrPointer<int64_t>(PRE_TOKENS_ATTR_INDEX);
    opParamInfo_.nextTokens = attrs->GetAttrPointer<int64_t>(NEXT_TOKENS_ATTR_INDEX);
    opParamInfo_.attentionMode = attrs->GetAttrPointer<int64_t>(ATTENTION_MODE_ATTR_INDEX);
    opParamInfo_.returnSoftmaxLse = attrs->GetAttrPointer<bool>(RETURN_SOFTMAX_LSE_ATTR_INDEX);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetOpParaInfo()
{
    GetInputParaInfo();
    GetOutputParaInfo();
    if (ge::GRAPH_SUCCESS != GetAttrParaInfo()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetInOutDataType()
{
    inputQType_ = opParamInfo_.query.desc->GetDataType();
    inputKvType_ = opParamInfo_.key.desc->GetDataType();
    outputType_ = opParamInfo_.attenOut.desc->GetDataType();
    if (opParamInfo_.queryRope.desc != nullptr) {
        inputQRopeType_ = opParamInfo_.queryRope.desc->GetDataType();
    }
    if (opParamInfo_.keyRope.desc != nullptr) {
        inputKRopeType_ = opParamInfo_.keyRope.desc->GetDataType();
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetBatchSize()
{
    if (qLayout_ == MPSLayout::TND) {
        return GetActualSeqLenQSize(bSize_);
    } else {
        bSize_ = GetAxisNum(queryShape_, MPSAxis::B, qLayout_);
        return ge::GRAPH_SUCCESS;
    }
}

ge::graphStatus MPSInfoParser::GetQTSize()
{
    qTSize_ = (qLayout_ == MPSLayout::TND) ? GetAxisNum(queryShape_, MPSAxis::T, qLayout_) : 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetKVTSize()
{
    kvTSize_ = (kvLayout_ == MPSLayout::TND) ? GetAxisNum(keyShape_, MPSAxis::T, kvLayout_) : 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetQkHeadDim()
{
    qkHeadDim_ = GetAxisNum(queryShape_, MPSAxis::D, qLayout_);

    if (qkHeadDim_ == 576U) {
        qkHeadDim_ = 512U;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetS1Size()
{
    if (qLayout_ == MPSLayout::TND) {
        s1Size_ = GetAxisNum(queryShape_, MPSAxis::T, qLayout_);
        return ge::GRAPH_SUCCESS;
    } else {
        s1Size_ = GetAxisNum(queryShape_, MPSAxis::S, qLayout_);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetKvStorageMode()
{
    if (kvLayout_ == MPSLayout::PA_BSND) {
        kvStorageMode_ = KvStorageMode::PAGE_ATTENTION;
    } else {
        kvStorageMode_ = KvStorageMode::BATCH_CONTINUOUS;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetKvLayout()
{
    const map<string, MPSLayout> layoutKVMap = {
        {"BSND",        MPSLayout::BSND},
        {"PA_BSND",     MPSLayout::PA_BSND},
        {"TND",         MPSLayout::TND}
    };

    std::string layout(opParamInfo_.layoutKV);
    auto it = layoutKVMap.find(layout);
    if (it != layoutKVMap.end()) {
        kvLayout_ = it->second;
    } else {
        OP_LOGE(opName_, "layoutKV is %s, it is unsupported.", layout.c_str());
        return ge::GRAPH_FAILED;
    }
    if (kvLayout_ != MPSLayout::PA_BSND && qLayout_ != kvLayout_) {
        OP_LOGE(opName_, "When layoutKV is not PA_BSND, layoutKV must be the same as layoutQ.");
        return ge::GRAPH_FAILED;
    }
    uint32_t keyDimNum = opParamInfo_.key.shape->GetStorageShape().GetDimNum();
    if (kvLayout_ == MPSLayout::PA_BSND && keyDimNum != 4U) {
        OP_LOGE(opName_, "When layoutKV is PA_BSND, kvDimNum must be 4, but now is %d.", keyDimNum);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetS2SizeForBatchContinuous()
{
    if (kvLayout_ == MPSLayout::BSND) {
        s2Size_ = GetAxisNum(keyShape_, MPSAxis::S, kvLayout_);
    } else if (kvLayout_ == MPSLayout::TND) {
        s2Size_ = GetAxisNum(keyShape_, MPSAxis::T, kvLayout_);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetMaxBlockNumPerBatch()
{
    // 运行期派生：保证 seg_len = maxBlockNumPerBatch * blockSize 恒等于 SLOT_COUNT，
    // dest 线性槽池的段号与 slot 编码（-segLen-2 系列）才能在任意 blockSize 下自洽。
    // 注意：本值 **不是** 热表列数 TBL_W（TBL_W = SLOT_COUNT/128 是 block_table 的页大小口径，
    //       本算子的 block_table 完全不读），别改回常量。
    // 也不能直接用 blockSize_：Parse() 里 GetMaxBlockNumPerBatch() 先于 GetBlockSize() 执行。
    const uint32_t blockSize = GetAxisNum(keyShape_, MPSAxis::Bs, kvLayout_);
    if (blockSize == 0U || (asu_kv_core::SLOT_COUNT % blockSize) != 0U) {
        OP_LOGE(opName_,
                "blockSize %u must divide SLOT_COUNT %u (allowed: 16,32,64,128,256,512,1024).",
                blockSize, asu_kv_core::SLOT_COUNT);
        return ge::GRAPH_FAILED;
    }
    maxBlockNumPerBatch_ = asu_kv_core::SLOT_COUNT / blockSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetBlockSize()
{
    blockSize_ = GetAxisNum(keyShape_, MPSAxis::Bs, kvLayout_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetSparseBlockCount()
{
    const size_t slotDimNum = slotOutShape_.GetDimNum();
    if (slotDimNum == 0U) {
        OP_LOGE(opName_, "slot_out shape is empty.");
        return ge::GRAPH_FAILED;
    }
    const uint32_t lastDim = static_cast<uint32_t>(slotOutShape_.GetDim(slotDimNum - 1U));
    sparseBlockCount_ = fusedMode_ ? (lastDim / asu_kv_core::MTP_FACTOR) : lastDim;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetS2SizeForPageAttention()
{
    if (GetMaxBlockNumPerBatch() != ge::GRAPH_SUCCESS || GetBlockSize() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    s2Size_ = maxBlockNumPerBatch_ * blockSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetS2Size()
{
    if (kvStorageMode_ == KvStorageMode::BATCH_CONTINUOUS) {
        return GetS2SizeForBatchContinuous();
    }
    return GetS2SizeForPageAttention();
}

ge::graphStatus MPSInfoParser::GetValueHeadDim()
{
#if ASU_KVQ_ENABLE
    vHeadDim_ = 512U;
#else
    vHeadDim_ = GetAxisNum(valueShape_, MPSAxis::D, kvLayout_);
#endif

#if !ASU_KVQ_ENABLE
    const uint32_t mergedRopeDim = GetAxisNum(queryRopeShape_, MPSAxis::D, qLayout_);
    if (mergedRopeDim > 0U && mergedRopeDim < vHeadDim_) {
        vHeadDim_ -= mergedRopeDim;
    }
#endif
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetRopeHeadDim()
{
    if (queryShape_.GetDimNum() != queryRopeShape_.GetDimNum()) {
        OP_LOGE(opName_, "The dimensions of query and query_rope should be equal, but query has dimension %zu while query_rope has dimension %zu.",
                queryShape_.GetDimNum(), queryRopeShape_.GetDimNum());
        return ge::GRAPH_PARAM_INVALID;
    }
    ropeHeadDim_ = GetAxisNum(queryRopeShape_, MPSAxis::D, qLayout_);

    if (ropeHeadDim_ == 576U) {
        ropeHeadDim_ = 64U;
        qRopePacked_ = true;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetQueryAndOutLayout()
{
    const map<string, pair<MPSLayout, MPSLayout>> layoutMap = {
        {"BSND",        {MPSLayout::BSND,    MPSLayout::BSND}},
        {"TND",         {MPSLayout::TND,     MPSLayout::TND }},
    };

    std::string layout(opParamInfo_.layoutQuery);
    auto it = layoutMap.find(layout);
    if (it != layoutMap.end()) {
        qLayout_ = it->second.first;
        outLayout_ = it->second.second;
    } else {
        OP_LOGE(opName_, "layoutQuery is %s, it is unsupported.", layout.c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetTopkLayout()
{
    topkLayout_ = qLayout_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetSoftmaxMaxAndSumLayout()
{
    if (qLayout_ == MPSLayout::BSND) {
        softmaxMaxLayout_ = MPSLayout::BNSG;
        softmaxSumLayout_ = MPSLayout::BNSG;
    } else if (qLayout_ == MPSLayout::TND) {
        softmaxMaxLayout_ = MPSLayout::NTG;
        softmaxSumLayout_ = MPSLayout::NTG;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetN1Size()
{
    n1Size_ = GetAxisNum(queryShape_, MPSAxis::N, qLayout_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetN2Size()
{
    n2Size_ = GetAxisNum(keyShape_, MPSAxis::N, kvLayout_);
    return ge::GRAPH_SUCCESS;
}

void MPSInfoParser::SetMPSShape()
{
    queryShape_ = opParamInfo_.query.shape->GetStorageShape();
    keyShape_ = opParamInfo_.key.shape->GetStorageShape();
    valueShape_ = opParamInfo_.value.shape->GetStorageShape();
    slotOutShape_ = opParamInfo_.slotOut.shape->GetStorageShape();
    queryRopeShape_ = opParamInfo_.queryRope.tensor->GetStorageShape();
}

ge::graphStatus MPSInfoParser::GetGSize()
{
    if (n2Size_ != 0) {
        gSize_ = n1Size_ / n2Size_;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MPSInfoParser::GetActualseqInfo()
{
    maxActualseq_ = static_cast<uint32_t>(s2Size_);
    if (opParamInfo_.actualSeqLengths.tensor != nullptr) {
        actualLenDimsKV_ = opParamInfo_.actualSeqLengths.tensor->GetShapeSize();
    }
    if (opParamInfo_.actualSeqLengthsQ.tensor != nullptr) {
        actualLenDimsQ_ = opParamInfo_.actualSeqLengthsQ.tensor->GetShapeSize();
    }
    return ge::GRAPH_SUCCESS;
}

void MPSInfoParser::GenerateInfo(MPSTilingInfo &sfaInfo)
{
    sfaInfo.opName = opName_;
    sfaInfo.platformInfo = platformInfo_;
    sfaInfo.fusedMode = fusedMode_;
    sfaInfo.opParamInfo = opParamInfo_;
    sfaInfo.npuArch = npuArch_;
    sfaInfo.isA5 = isA5_;

    sfaInfo.bSize = bSize_;
    sfaInfo.n1Size = n1Size_;
    sfaInfo.n2Size = n2Size_;
    sfaInfo.s1Size = s1Size_;
    sfaInfo.s2Size = s2Size_;
    sfaInfo.gSize = gSize_;
    sfaInfo.qkHeadDim = qkHeadDim_;
    sfaInfo.vHeadDim = vHeadDim_;
    sfaInfo.ropeHeadDim = ropeHeadDim_;
    sfaInfo.qRopePacked = qRopePacked_;
    sfaInfo.qTSize = qTSize_;
    sfaInfo.kvTSize = kvTSize_;
    sfaInfo.sparseBlockSize = *opParamInfo_.sparseBlockSize;
    sfaInfo.sparseBlockCount = sparseBlockCount_;

    sfaInfo.inputQType = inputQType_;
    sfaInfo.inputKvType = inputKvType_;
    sfaInfo.inputQRopeType = inputQRopeType_;
    sfaInfo.inputKRopeType = inputKRopeType_;
    sfaInfo.outputType = outputType_;

    sfaInfo.kvStorageMode = kvStorageMode_;
    sfaInfo.l2CacheSize = l2CacheSize_;

    sfaInfo.totalBlockNum = opParamInfo_.key.shape->GetStorageShape().GetDim(0);
    sfaInfo.scaleValue = *opParamInfo_.scaleValue;
    sfaInfo.pageAttentionFlag = (kvStorageMode_ == KvStorageMode::PAGE_ATTENTION);
    sfaInfo.blockSize = blockSize_;
    sfaInfo.blockTypeSize =  sizeof(float);
    sfaInfo.maxBlockNumPerBatch = maxBlockNumPerBatch_;

    sfaInfo.actualLenDimsQ = actualLenDimsQ_;
    sfaInfo.actualLenDimsKV = actualLenDimsKV_;
    sfaInfo.maxActualseq = maxActualseq_;
    sfaInfo.isSameSeqAllKVTensor = isSameSeqAllKVTensor_;
    sfaInfo.isSameActualseq = isSameActualseq_;

    sfaInfo.actualQSeqLenFlag = (opParamInfo_.actualSeqLengthsQ.tensor != nullptr);
    sfaInfo.actualSeqLenFlag = (opParamInfo_.actualSeqLengths.tensor != nullptr);

    sfaInfo.sparseMode = *opParamInfo_.sparseMode;
    sfaInfo.preTokens = *opParamInfo_.preTokens;
    sfaInfo.nextTokens = *opParamInfo_.nextTokens;
    sfaInfo.attentionMode = *opParamInfo_.attentionMode;
    // 对外与友商语义一致：该 attr 取任意值都不改变输出；内部恒走 phaseC partial 行路径
    sfaInfo.returnSoftmaxLse = true;

    sfaInfo.qLayout = qLayout_;
    sfaInfo.topkLayout = topkLayout_;
    sfaInfo.kvLayout = kvLayout_;
    sfaInfo.outLayout = outLayout_;
    sfaInfo.softmaxMaxLayout = softmaxMaxLayout_;
    sfaInfo.softmaxSumLayout = softmaxSumLayout_;
}

ge::graphStatus MPSInfoParser::Parse(MPSTilingInfo &sfaInfo)
{
    if (context_ == nullptr) {
        OP_LOGE("AsuMissPackSfa", "tiling context is nullptr!");
        return ge::GRAPH_FAILED;
    }

    if (ge::GRAPH_SUCCESS != GetOpName()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != GetNpuInfo()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != GetOpParaInfo()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != CheckRequiredParaExistence()) { return ge::GRAPH_FAILED; }

    if (ge::GRAPH_SUCCESS != GetInOutDataType()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != GetQueryAndOutLayout()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != GetTopkLayout()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != GetSoftmaxMaxAndSumLayout()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != GetKvLayout()) { return ge::GRAPH_FAILED; }
    if (ge::GRAPH_SUCCESS != GetKvStorageMode()) { return ge::GRAPH_FAILED; }

    SetMPSShape();
    if (
        ge::GRAPH_SUCCESS != GetN1Size() ||
        ge::GRAPH_SUCCESS != GetN2Size() ||
        ge::GRAPH_SUCCESS != GetGSize() ||
        ge::GRAPH_SUCCESS != GetBatchSize() ||
        ge::GRAPH_SUCCESS != GetQTSize() ||
        ge::GRAPH_SUCCESS != GetKVTSize() ||
        ge::GRAPH_SUCCESS != GetS1Size() ||
        ge::GRAPH_SUCCESS != GetQkHeadDim() ||
        ge::GRAPH_SUCCESS != GetS2Size() ||
        ge::GRAPH_SUCCESS != GetValueHeadDim() ||
        ge::GRAPH_SUCCESS != GetRopeHeadDim() ||
        ge::GRAPH_SUCCESS != GetSparseBlockCount()) {
        return ge::GRAPH_FAILED;
    }

    if (ge::GRAPH_SUCCESS != GetActualseqInfo()) {
        return ge::GRAPH_FAILED;
    }

    GenerateInfo(sfaInfo);
    return ge::GRAPH_SUCCESS;
}

}
}
