#ifndef ASU_MISS_PACK_SFA_TILING_H
#define ASU_MISS_PACK_SFA_TILING_H

#include <sstream>
#include <graph/utils/type_utils.h>
#include <exe_graph/runtime/tiling_context.h>
#include <tiling/platform/platform_ascendc.h>
#include "register/tilingdata_base.h"
#include "exe_graph/runtime/tiling_context.h"
#include "platform/soc_spec.h"
#include "sfa_offload_opt_tiling.h"
#include "sfa_offload_opt_aux.h"

namespace optiling {

constexpr uint32_t QUERY_INPUT_INDEX = 0;

constexpr uint32_t SLOT_OUT_INPUT_INDEX = 3;
constexpr uint32_t MISS_OUT_INPUT_INDEX = 3;
constexpr uint32_t KEY_INPUT_INDEX = 1;
constexpr uint32_t VALUE_INPUT_INDEX = 1;

constexpr uint32_t ACT_SEQ_LEN_Q_INPUT_INDEX = 7;
constexpr uint32_t ACT_SEQ_LEN_KV_INPUT_INDEX = 8;

constexpr uint32_t QUERY_ROPE_INPUT_INDEX = 0;

constexpr uint32_t KEY_ROPE_INPUT_INDEX = KEY_INPUT_INDEX;
constexpr uint32_t OFFLOAD_MEMBERSHIP_INPUT_INDEX = 10;

constexpr uint32_t FUSED_QUERY_INDEX_INPUT_INDEX = 3U;
constexpr uint32_t OFFLOAD_QUERY_INPUT_INDEX = 9;
constexpr uint32_t HOST_BLOCK_TABLE_INPUT_INDEX = 11;
constexpr uint32_t STABLE_PREFIX_INPUT_INDEX = 12;
constexpr uint32_t SPARSE_INDICES_INPUT_INDEX = 3;
constexpr uint32_t OUTPUT_INDEX = 0;
constexpr uint32_t SLOT_OUT_OUTPUT_INDEX = 1;
constexpr uint32_t MISS_OUT_OUTPUT_INDEX = 2;
constexpr uint32_t SOFTMAXMAX_INDEX = 1;
constexpr uint32_t SOFTMAXSUM_INDEX = 2;

constexpr uint32_t SCALE_VALUE_ATTR_INDEX = 0;
constexpr uint32_t KEY_QUANT_MODE_ATTR_INDEX = 1;
constexpr uint32_t VALUE_QUANT_MODE_ATTR_INDEX = 2;
constexpr uint32_t SPARSE_BLOCK_SIZE_ATTR_INDEX = 3;
constexpr uint32_t LAYOUT_QUERY_ATTR_INDEX = 4;
constexpr uint32_t LAYOUT_KV_ATTR_INDEX = 5;
constexpr uint32_t SPARSE_MODE_ATTR_INDEX = 6;
constexpr uint32_t PRE_TOKENS_ATTR_INDEX = 7;
constexpr uint32_t NEXT_TOKENS_ATTR_INDEX = 8;
constexpr uint32_t ATTENTION_MODE_ATTR_INDEX = 9;
constexpr uint32_t QUANT_SCALE_REPO_MODE_ATTR_INDEX = 10;
constexpr uint32_t TILE_SIZE_ATTR_INDEX = 11;
constexpr uint32_t ROPE_HEAD_DIM_ATTR_INDEX = 12;
constexpr uint32_t RETURN_SOFTMAX_LSE_ATTR_INDEX = 13;
constexpr uint32_t HOST_KV_ADDRESS_ATTR_INDEX = 14;
constexpr uint32_t HOST_BLOCK_COUNT_ATTR_INDEX = 15;
constexpr uint32_t MEMBERSHIP_CONTROL_OFFSET_ATTR_INDEX = 16;
constexpr uint32_t OUTPUT_TOKENS_ATTR_INDEX = 17;
constexpr size_t DIM_NUM_TWO = 2;
constexpr size_t DIM_NUM_THREE = 3;
constexpr size_t DIM_NUM_FOUR = 4;
constexpr uint32_t MAX_BLOCK_SIZE = 1024;
constexpr uint32_t COPYND2NZ_SRC_STRIDE_LIMITATION = 65535;
constexpr uint32_t NUM_BYTES_FLOAT = 4;
constexpr uint32_t NUM_BYTES_FLOAT16 = 2;
constexpr uint32_t NUM_BYTES_BF16 = 2;
constexpr uint32_t BYTE_BLOCK = 32;

const uint32_t SFA_MAX_AIC_CORE_NUM = 26;

namespace mps_b1_fused {

enum class MPSLayout : uint32_t {
    BSND = 0,
    TND = 1,
    PA_BSND = 2,
    BNSG = 3,
    NTG = 4
};

struct MPSTilingShapeCompareParam {
    int64_t B = 1;
    int64_t S = 1;
    int64_t N = 1;
    int64_t D = 1;
    int64_t T = 1;
    int64_t G = 1;
    int64_t Bs = 1;
    int64_t Bn = 1;
};

enum class KvStorageMode : uint32_t {
    BATCH_CONTINUOUS = 0,
    PAGE_ATTENTION = 1
};

enum class MPSPerfMode : uint32_t {
    C_TEMPLATE_MODE = 0,
    V_TEMPLATE_MODE
};

enum class MPSAxis : uint32_t {
    B = 0,
    S = 1,
    N = 2,
    D = 3,
    K = 3,
    T = 5,
    Bn = 6,
    Bs = 7,
    G = 8,
};

struct MPSRequiredParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::StorageShape *shape;
};

struct MPSOptionalParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::Tensor *tensor;
};

struct MPSParaInfo {
    MPSRequiredParaInfo query = {nullptr, nullptr};
    MPSRequiredParaInfo key = {nullptr, nullptr};
    MPSRequiredParaInfo value = {nullptr, nullptr};
    MPSRequiredParaInfo slotOut = {nullptr, nullptr};

    MPSOptionalParaInfo actualSeqLengthsQ = {nullptr, nullptr};
    MPSOptionalParaInfo actualSeqLengths = {nullptr, nullptr};
    MPSOptionalParaInfo queryRope = {nullptr, nullptr};
    MPSOptionalParaInfo keyRope = {nullptr, nullptr};
    MPSRequiredParaInfo attenOut = {nullptr, nullptr};
    MPSRequiredParaInfo softmaxMax = {nullptr, nullptr};
    MPSRequiredParaInfo softmaxSum = {nullptr, nullptr};

    const char *layoutQuery = nullptr;
    const char *layoutKV = nullptr;
    const int64_t *sparseBlockSize = nullptr;
    const float *scaleValue = nullptr;
    const int64_t *sparseMode = nullptr;
    const int64_t *preTokens = nullptr;
    const int64_t *nextTokens = nullptr;
    const int64_t *attentionMode = nullptr;
    const bool *returnSoftmaxLse = nullptr;
};

struct InnerSplitParams {
    uint32_t s1GBaseSize = 1;
    uint32_t s2BaseSize = 1;
};

template <typename T> inline T Align(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd) - 1) / (rnd) * (rnd)));
}

template <typename T>
std::string MPSShape2String(const T &shape)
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

static std::string GetShapeStr(gert::Shape shape);
static std::string MPSDataTypeToSerialString(ge::DataType type);
std::string MPSTensorDesc2String(const gert::StorageShape *shape, const gert::CompileTimeTensorDesc *tensor);
std::string MPSDebugTilingContext(const gert::TilingContext *context);
std::string MPSLayoutToSerialString(MPSLayout layout);

struct MPSTilingInfo {
    const char *opName = nullptr;
    fe::PlatFormInfos *platformInfo = nullptr;
    MPSParaInfo opParamInfo;
    bool fusedMode = false;

    NpuArch npuArch = NpuArch::DAV_2201;
    bool isA5 = false;
    uint32_t bSize = 0;
    uint32_t n1Size = 0;
    uint32_t n2Size = 0;
    uint32_t s1Size = 0;
    int64_t s2Size = 0;
    uint32_t qkHeadDim = 0;
    uint32_t vHeadDim = 0;
    uint32_t gSize = 0;
    uint32_t ropeHeadDim = 0;

    bool qRopePacked = false;
    uint32_t qTSize = 0;
    uint32_t kvTSize = 0;
    float scaleValue = 0;
    uint32_t innerPrecise = 0;
    uint32_t l2CacheOffFlag = 0;
    int64_t sparseBlockSize = 0;
    int64_t sparseBlockCount = 0;

    bool pageAttentionFlag = false;
    int64_t blockSize = 0;
    uint32_t blockTypeSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint32_t totalBlockNum = 0;

    uint32_t actualLenDimsQ = 0;
    uint32_t maxActualseq = 0;

    bool actualQSeqLenFlag = false;
    bool actualSeqLenFlag = false;
    bool isSameSeqAllKVTensor = true;
    bool isSameActualseq = true;
    uint32_t actualLenDimsKV = 0;
    std::vector<int64_t> kvListSeqLens {};

    uint32_t sparseMode = 0;
    int64_t preTokens = INT64_MAX;
    int64_t nextTokens = INT64_MAX;
    uint32_t attentionMode = 2;
    bool returnSoftmaxLse = false;

    ge::DataType inputQType = ge::DT_FLOAT16;
    ge::DataType inputKvType = ge::DT_FLOAT16;
    ge::DataType outputType = ge::DT_FLOAT16;

    KvStorageMode kvStorageMode = KvStorageMode::BATCH_CONTINUOUS;

    MPSLayout qLayout = MPSLayout::BSND;
    MPSLayout topkLayout = MPSLayout::BSND;
    MPSLayout outLayout = MPSLayout::BSND;
    MPSLayout kvLayout = MPSLayout::BSND;
    MPSLayout softmaxMaxLayout = MPSLayout::BNSG;
    MPSLayout softmaxSumLayout = MPSLayout::BNSG;

    ge::DataType inputQRopeType = ge::DT_FLOAT16;
    ge::DataType inputKRopeType = ge::DT_FLOAT16;

    uint64_t l2CacheSize = 0;
};

class MPSMlaTiling {
public:
    explicit MPSMlaTiling(gert::TilingContext *context) : context_(context) {}
    ge::graphStatus DoOpTiling(MPSTilingInfo *sfaInfo);

    void SetMaxCoreNum(uint32_t n) { maxCoreNum_ = n; }

    ge::graphStatus CalcOnlyTiling(MPSTilingInfo *sfaInfo);

    SfaOffloadOptB1Tiling &GetTilingData() { return tilingData_; }
    uint32_t GetUsedCoreNum() const { return usedCoreNum_; }
    uint64_t GetWorkspaceSizeValue() const { return workspaceSize_; }
    uint64_t GetLibApiSize() const { return libapiSize_; }

private:
    ge::graphStatus SetBlockDim(uint32_t blockDim) const;
    ge::graphStatus SetTilingKey(uint64_t tilingKey) const;
    ge::graphStatus SetWorkspaceSize(uint64_t workspaceSize) const;
    ge::graphStatus SetTilingData(TilingDef &tilingData) const;
    gert::TilingContext *context_ = nullptr;
    ge::graphStatus GetPlatformInfo();
    void GenTilingKey();
    bool DealSameSeqEachBatch();

    void ZeroTensorProcess() const;
    void InitParams();

    void Split();
    bool IsBalanceSplitCore();

    void SplitBalanced();
    void CalcInnerSize(uint32_t s2Size);

    bool IsFlashDecode(uint32_t coreNum);

    void FillTilingBaseParamsMla();
    void FillTilingSplitKVMla();

    void FillTilingSingleCoreParamsMla();
    void FillTilingSingleCoreTensorSizeMla();
    void FillTiling();

    void CalcUbBmm();
    void CheckUbSpace();
    void NormalCalcFDWorkSpace(const uint32_t actCoreNum);
    void CalcFDWorkSpace(const uint32_t actCoreNum);
    void GetWorkspaceSize();

    uint32_t CalcBalanceFDParamNums(const uint32_t actCoreNum) const;

    void CalcBlockDim();

    uint32_t GetTypeSize(ge::DataType dtype) const;

    bool balanceModeFlag_ = false;
    bool splitKVFlag_ = false;

    uint32_t coreNum_ = 0;
    MPSPerfMode perfMode_ = MPSPerfMode::V_TEMPLATE_MODE;
    uint32_t kvSplitPart_ = 1;
    size_t mmResUbSize_ = 0;
    size_t bmm2ResUbSize_ = 0;
    size_t qPreSizeMla_= 0;
    uint32_t sInnerLoopTimes_ = 0;
    uint32_t sInnerSize_ = 0;
    uint32_t sInnerSizeTail_ = 0;
    uint32_t sInnerSizeAlign_ = 0;
    uint32_t kvSplit_ = 0;
    uint32_t usedCoreNum_ = 0;
    uint32_t formerCoreNum_ = 0;
    uint32_t blockSplitBn2Range_ = 0;
    uint32_t tailSplitedBatchRange_ = 0;

    uint32_t aicNum_ = 0;
    uint32_t aivNum_ = 0;
    size_t libapiSize_ = 0;

    SfaOffloadOptB1Tiling tilingData_;
    uint32_t blockDim_{0};
    uint64_t workspaceSize_{0};
    uint64_t tilingKey_{0};

    uint32_t headDimAlign_ = 0;
    uint32_t mBaseSize_ = 128;
    uint32_t mFdBaseSize_ = 8;

    uint32_t maxCoreNum_ = 0;

    MPSTilingInfo *sfaInfo_ = nullptr;
};

class MPSTilingCheck {
public:
    explicit MPSTilingCheck(const MPSTilingInfo &sfaInfo) : sfaInfo_(sfaInfo) {};
    ~MPSTilingCheck() = default;
    virtual ge::graphStatus Process();
private:
    void Init();
    void LogErrorDtypeSupport(const std::vector<ge::DataType> &expectDtypeList,
        const ge::DataType &actualDtype, const std::string &name) const;
    ge::graphStatus CheckDtypeSupport(const gert::CompileTimeTensorDesc *desc,
        const std::string &name) const;
    template <typename T> void LogErrorNumberSupport(const std::vector<T> &expectNumberList,
        const T &actualValue, const std::string &name, const std::string subName) const;
    template <typename T> void LogErrorDimNumSupport(const std::vector<T> &expectNumberList,
        const T &actualValue, const std::string &name) const;
    ge::graphStatus CheckDimNumSupport(const gert::StorageShape *shape,
        const std::vector<size_t> &expectDimNumList, const std::string &name) const;
    ge::graphStatus CheckDimNumInLayoutSupport(const MPSLayout &layout,
        const gert::StorageShape *shape, const std::string &name) const;
    void LogErrorLayoutSupport(const std::vector<MPSLayout> &expectLayoutList,
        const MPSLayout &actualLayout, const std::string &name) const;
    ge::graphStatus GetExpectedShape(gert::Shape &shapeExpected,
    const MPSTilingShapeCompareParam &param, const MPSLayout &layout) const;
    ge::graphStatus CompareShape(MPSTilingShapeCompareParam &param,
        const gert::Shape &shape, const MPSLayout &layout, const std::string &name) const;
    ge::graphStatus CheckLayoutSupport(const MPSLayout &actualLayout, const std::string &name) const;
    ge::graphStatus CheckSingleParaQuery() const;
    ge::graphStatus CheckSingleParaKey() const;
    ge::graphStatus CheckSingleParaValue() const;
    ge::graphStatus CheckSingleParaQueryRope() const;
    ge::graphStatus CheckSingleParaKeyRope() const;
    ge::graphStatus CheckSingleParaAttenOut() const;
    ge::graphStatus CheckSingleParaNumHeads() const;
    ge::graphStatus CheckSingleParaKvHeadNums() const;
    ge::graphStatus CheckSingleParaLayout() const;
    ge::graphStatus CheckSingleParaSparseMode() const;
    ge::graphStatus CheckSingleParaSparseBlockSize() const;
    ge::graphStatus CheckSingleParaSlotOut() const;
    ge::graphStatus CheckSinglePara() const;
    ge::graphStatus CheckMultiParaConsistency() const;
    ge::graphStatus CheckRopeExistence();
    ge::graphStatus CheckExists(const void *pointer, const std::string &name) const;
    ge::graphStatus CheckNotExists(const void *pointer, const std::string &name) const;
    ge::graphStatus CheckExistsByMap(const std::map<std::string, const void *> &paramMap) const;
    ge::graphStatus CheckNotExistsByMap(const std::map<std::string, const void *> &paramMap) const;
    ge::graphStatus CheckExistenceByMap(std::map<std::string, const void *> &existMap,
        std::map<std::string, const void *> &notExistMap) const;
    template <typename T> ge::graphStatus CheckAttrValueByMap(
        std::map<std::string, std::pair<const T *, T>> &attrMap) const;
    ge::graphStatus CheckParaExistenceMlaNoquant() const;
    ge::graphStatus CheckParaExistenceGqaNoquant() const;
    ge::graphStatus CheckParaExistenceMla() const;
    ge::graphStatus CheckParaExistence();
    ge::graphStatus GetActualSeqLenSize(uint32_t &size, const gert::Tensor *tensor,
        const MPSLayout &layout, const std::string &name) const;
    void SetMPSShapeCompare();
    ge::graphStatus CheckQRope();
    ge::graphStatus CheckQRopeShape();
    ge::graphStatus CheckVAndKRopeShapeForBatchContinuous();
    ge::graphStatus CheckVAndKRopeShapeForPageAttention();
    ge::graphStatus CheckVAndKRopeShape();
    ge::graphStatus CheckVAndKRope();
    ge::graphStatus CheckTopK();
    ge::graphStatus CheckTopkShape();
    ge::graphStatus CheckBlockTable() const;
    ge::graphStatus CheckDTypeConsistency(const ge::DataType &actualDtype,
    const ge::DataType &expectDtype, const std::string &name) const;

    ge::graphStatus CheckAttenOut();
    ge::graphStatus CheckAttenOutShape();
    ge::graphStatus CheckSoftmaxMax();
    ge::graphStatus CheckSoftmaxMaxShape();
    ge::graphStatus CheckSoftmaxSum();
    ge::graphStatus CheckSoftmaxSumShape();
    ge::graphStatus CheckActualSeqLensQ();
    ge::graphStatus CheckActualSeqLensQShape();
    ge::graphStatus CheckActualSeqLensQDType();
    ge::graphStatus CheckActualSeqLens();
    ge::graphStatus CheckActualSeqLensDType();
    ge::graphStatus CheckActualSeqLensShape();
    ge::graphStatus CheckMultiParaConsistency();

    ge::graphStatus CheckFeatureMlaNoQuantShape() const;
    ge::graphStatus CheckFeatureMlaNoQuantLayout() const;
    ge::graphStatus CheckFeatureMlaNoQuantDtype() const;
    ge::graphStatus CheckFeatureMlaNoquantPa() const;
    ge::graphStatus CheckFeatureMlaNoquant() const;
    ge::graphStatus CheckFeatureMla() const;
    ge::graphStatus CheckFeature() const;

    ge::graphStatus CheckSingleParaPreTokens() const;
    ge::graphStatus CheckSingleParaNextTokens() const;

private:
    const char *opName_;
    fe::PlatFormInfos *platformInfo_;
    MPSParaInfo opParamInfo_;
    const MPSTilingInfo &sfaInfo_;

    uint32_t bSize_ = 0;
    uint32_t n1Size_ = 0;
    uint32_t n2Size_ = 0;
    uint32_t gSize_ = 0;
    uint32_t s1Size_ = 0;
    int64_t s2Size_ = 0;
    uint32_t qkHeadDim_ = 0;
    uint32_t vHeadDim_ = 0;
    uint32_t ropeHeadDim_ = 0;
    bool qRopePacked_ = false;
    uint32_t qTSize_ = 0;
    uint32_t kvTSize_ = 0;
    KvStorageMode kvStorageMode_ = KvStorageMode::BATCH_CONTINUOUS;
    uint32_t sparseBlockCount_ = 0;
    int64_t sparseBlockSize_ = 0;

    MPSLayout qLayout_ = MPSLayout::BSND;
    MPSLayout topkLayout_ = MPSLayout::BSND;
    MPSLayout outLayout_ = MPSLayout::BSND;
    MPSLayout kvLayout_ = MPSLayout::BSND;
    MPSLayout softmaxMaxLayout_ = MPSLayout::BNSG;
    MPSLayout softmaxSumLayout_ = MPSLayout::BNSG;

    uint32_t maxBlockNumPerBatch_ = 0;
    int64_t blockSize_ = 0;

    uint32_t aicNum_ = 0;
    uint32_t aivNum_ = 0;
    NpuArch npuArch_ = NpuArch::DAV_2201;
    bool isA5_ = false;
    uint64_t l2CacheSize_ = 0;

    ge::DataType inputQType_ = ge::DT_FLOAT16;
    ge::DataType inputKvType_ = ge::DT_FLOAT16;
    ge::DataType outputType_ = ge::DT_FLOAT16;
    ge::DataType inputQRopeType_ = ge::DT_FLOAT16;
    ge::DataType inputKRopeType_ = ge::DT_FLOAT16;

    gert::Shape queryShapeCmp_{};
    gert::Shape keyShapeCmp_{};
    gert::Shape valueShapeCmp_{};
    gert::Shape topkShapeCmp_{};
    gert::Shape queryRopeShapeCmp_{};
    gert::Shape keyRopeShapeCmp_{};
    gert::Shape attenOutShapeCmp_{};
    gert::Shape softmaxMaxShapeCmp_{};
    gert::Shape softmaxSumShapeCmp_{};
};

class MPSInfoParser {
public:
    explicit MPSInfoParser(const gert::TilingContext *context, bool fusedMode = false)
        : context_(context), fusedMode_(fusedMode) {}
    ~MPSInfoParser() = default;

    ge::graphStatus CheckRequiredInOutExistence() const;
    ge::graphStatus CheckRequiredAttrExistence() const;
    ge::graphStatus CheckRequiredParaExistence() const;

    ge::graphStatus GetActualSeqLenSize(uint32_t &size, const gert::Tensor *tensor,
        MPSLayout &layout, const std::string &name) const;
    ge::graphStatus GetActualSeqLenQSize(uint32_t &size);
    ge::graphStatus GetOpName();
    ge::graphStatus GetNpuInfo();
    void GetOptionalInputParaInfo();
    void GetInputParaInfo();
    void GetOutputParaInfo();
    ge::graphStatus GetAttrParaInfo();
    ge::graphStatus GetKvCache();
    ge::graphStatus GetOpParaInfo();

    ge::graphStatus GetInOutDataType();
    ge::graphStatus GetBatchSize();
    ge::graphStatus GetQTSize();
    ge::graphStatus GetKVTSize();
    ge::graphStatus GetQkHeadDim();
    ge::graphStatus GetS1Size();
    ge::graphStatus GetKvStorageMode();
    ge::graphStatus GetKvLayout();
    void SetMPSShape();
    ge::graphStatus GetS2SizeForBatchContinuous();
    ge::graphStatus GetMaxBlockNumPerBatch();
    ge::graphStatus GetBlockSize();
    ge::graphStatus GetS2SizeForPageAttention();
    ge::graphStatus GetS2Size();
    ge::graphStatus GetValueHeadDim();
    ge::graphStatus GetRopeHeadDim();
    ge::graphStatus GetQueryAndOutLayout();
    ge::graphStatus GetTopkLayout();
    ge::graphStatus GetSoftmaxMaxAndSumLayout();
    ge::graphStatus GetN1Size();
    ge::graphStatus GetN2Size();
    ge::graphStatus GetGSize();
    ge::graphStatus GetSparseBlockCount();
    ge::graphStatus GetActualseqInfo();
    void GenerateInfo(MPSTilingInfo &sfaInfo);
    ge::graphStatus Parse(MPSTilingInfo &sfaInfo);

public:
    bool HasAxis(const MPSAxis &axis, const MPSLayout &layout, const gert::Shape &shape) const;
    size_t GetAxisIdx(const MPSAxis &axis, const MPSLayout &layout) const;
    uint32_t GetAxisNum(const gert::Shape &shape, const MPSAxis &axis,const MPSLayout &layout) const;

    const gert::TilingContext *context_ = nullptr;

    bool fusedMode_ = true;
    gert::CompileTimeTensorDesc vSoftmaxDesc_;
    gert::StorageShape vSoftmaxShape_;

    const char *opName_;
    fe::PlatFormInfos *platformInfo_;
    MPSParaInfo opParamInfo_;
    static constexpr int64_t invalidDimValue_ = std::numeric_limits<int64_t>::min();

    uint32_t bSize_ = 0;
    uint32_t n1Size_ = 0;
    uint32_t n2Size_ = 0;
    uint32_t gSize_ = 0;
    uint32_t s1Size_ = 0;
    int64_t s2Size_ = 0;
    uint32_t qkHeadDim_ = 0;
    uint32_t vHeadDim_ = 0;
    uint32_t ropeHeadDim_ = 0;
    bool qRopePacked_ = false;
    uint32_t qTSize_ = 0;
    uint32_t kvTSize_ = 0;
    KvStorageMode kvStorageMode_ = KvStorageMode::BATCH_CONTINUOUS;
    uint32_t sparseBlockCount_ = 0;

    MPSLayout qLayout_ = MPSLayout::BSND;
    MPSLayout topkLayout_ = MPSLayout::BSND;
    MPSLayout outLayout_ = MPSLayout::BSND;
    MPSLayout kvLayout_ = MPSLayout::BSND;
    MPSLayout softmaxMaxLayout_ = MPSLayout::BNSG;
    MPSLayout softmaxSumLayout_ = MPSLayout::BNSG;
    uint32_t maxBlockNumPerBatch_ = 0;
    uint32_t blockSize_ = 0;

    NpuArch npuArch_ = NpuArch::DAV_2201;
    bool isA5_ = false;

    ge::DataType inputQType_ = ge::DT_FLOAT16;
    ge::DataType inputKvType_ = ge::DT_FLOAT16;
    ge::DataType outputType_ = ge::DT_FLOAT16;
    ge::DataType inputQRopeType_ = ge::DT_FLOAT16;
    ge::DataType inputKRopeType_ = ge::DT_FLOAT16;

    uint64_t l2CacheSize_ = 0;

    bool isSameSeqAllKVTensor_ = true;
    bool isSameActualseq_ = true;
    uint32_t maxActualseq_ = 0;

    uint32_t actualLenDimsQ_ = 0;
    uint32_t actualLenDimsKV_ = 0;

    gert::Shape queryShape_{};
    gert::Shape keyShape_{};
    gert::Shape valueShape_{};
    gert::Shape slotOutShape_{};
    gert::Shape queryRopeShape_{};
    gert::Shape keyRopeShape_{};
};

ge::graphStatus TilingAsuMissPackSfaFusedCalc(gert::TilingContext *context,
                                              uint32_t maxCoreNum,
                                              MPSTilingInfo *sfaInfoInOut,
                                              SfaOffloadOptAux *auxOut,
                                              uint32_t &outUsedCoreNum,
                                              uint64_t &outWorkspaceSize,
                                              uint64_t &outLibApiSize);
}
}
#endif
