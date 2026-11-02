#ifndef asu_miss_pack_sfa_KERNEL_MLA_H
#define asu_miss_pack_sfa_KERNEL_MLA_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "asu_b1_tiling_view.h"
#include "adv_api/matmul_intf.h"
#include "adv_api/matrix/matmul/tiling.h"
#include "../asu_miss_pack_sfa_common.h"
#include "asu_miss_pack_sfa_service_cube_mla.h"
#include "asu_miss_pack_sfa_service_vector_mla.h"


using namespace matmul;
using AscendC::CacheMode;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

struct TempLoopInfo {
    uint32_t bn2IdxInCurCore = 0;
    uint32_t bIdx = 0U;
    uint32_t n2Idx = 0U;
    uint64_t s2BasicSizeTail = 0U;
    uint32_t s2LoopTimes = 0U;
    uint64_t curActualSeqLen = 0ULL;
    uint64_t curActualSeqLenOri = 0ULL;
    bool curActSeqLenIsZero = false;
    int32_t nextTokensPerBatch = 0;

    uint64_t actS1Size = 1ULL;
    uint32_t tndCoreStartKVSplitPos;
    bool tndIsS2SplitCore;

    uint32_t gS1Idx = 0U;
    uint64_t mBasicSizeTail = 0U;
};

template <typename SFAT> class AsuMissPackSfaMla {
public:
    using T = float;
    using Q_T = typename SFAT::queryType;
    using KV_T = typename SFAT::kvType;
    using KVIN_T = typename SFAT::kvInType;   // 外部 packed KV 行元素类型（量化档 = int8_t）
    using OUT_T = typename SFAT::outputType;
    using Q_ROPE_T = Q_T;
    using K_ROPE_T = KV_T;
    using UPDATE_T = T;
    using MM1_OUT_T = T;
    using MM2_OUT_T = T;

    __aicore__ inline AsuMissPackSfaMla(){};

    // 与 arch35（A5）完全同形的 Init：offload 的 5 个源/路由参数改由 AsuSet* 注入。
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                __gm__ uint8_t *sparseIndices, __gm__ uint8_t *actualSeqLengthsQ,
                                __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *blockTable,
                                __gm__ uint8_t *queryRope, __gm__ uint8_t *keyRope,
                                __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax,
                                __gm__ uint8_t *softmaxSum, __gm__ uint8_t *workspace,
                                const AsuB1TilingView *__restrict tiling,
                                __gm__ uint8_t *gmTiling, TPipe *tPipe);

    // ── offload 注入（逐条对齐 arch35 的 kernel 层透传）──────────────────────────
    __aicore__ inline void AsuSetSource(__gm__ uint8_t *srcKey, __gm__ uint8_t *srcRope,
                                        __gm__ uint8_t *srcBt, __gm__ uint8_t *tokPos, int64_t srcTblW)
    {
        srcKeyPtr_     = srcKey;
        srcRopePtr_    = srcRope;
        srcBtPtr_      = srcBt;
        tokPosPtr_     = tokPos;
        srcTblW_       = srcTblW;
        asuSourceSet_  = true;
    }
    __aicore__ inline void AsuSetOffloadRoute(int64_t memberStride, int64_t ctrlOff, int64_t segLen)
    {
        memberStride_ = memberStride;
        ctrlOff_      = ctrlOff;
        segLen_       = segLen;
        asuRouteSet_  = true;
    }
    __aicore__ inline void AsuSetHostKv(int64_t hostKvAddr, int64_t hostBlocks, int64_t tblCols,
                                        int64_t blockSz, int64_t rows, bool primary)
    {
        hostKvAddr_   = hostKvAddr;
        hostBlocks_   = hostBlocks;
        hostTblCols_  = tblCols;
        hostBlockSz_  = blockSz;
        hostRows_     = rows;
        hostPrimary_  = primary;
        asuHostSet_   = true;
    }

    __aicore__ inline void Process();

private:
    static constexpr bool PAGE_ATTENTION = SFAT::pageAttention;
    static constexpr int TEMPLATE_MODE = SFAT::templateMode;
    static constexpr bool FLASH_DECODE = SFAT::flashDecode;
    static constexpr SFA_LAYOUT LAYOUT_T = SFAT::layout;
    static constexpr SFA_LAYOUT KV_LAYOUT_T = SFAT::kvLayout;

    static constexpr uint32_t PRELOAD_NUM = 2;
    static constexpr uint32_t N_BUFFER_M_BASIC_SIZE = 256;
    static constexpr uint32_t SFA_PRELOAD_TASK_CACHE_SIZE = 3;

    static constexpr uint32_t SYNC_V0_C1_FLAG = 6;
    static constexpr uint32_t SYNC_C1_V1_FLAG = 7;
    static constexpr uint32_t SYNC_V1_C2_FLAG = 8;
    static constexpr uint32_t SYNC_C2_V2_FLAG = 9;
    static constexpr uint32_t SYNC_C2_V1_FLAG = 4;
    static constexpr uint32_t SYNC_V1_NUPDATE_C2_FLAG = 5;

    static constexpr uint64_t SYNC_MM2RES_BUF1_FLAG = 10;
    static constexpr uint64_t SYNC_MM2RES_BUF2_FLAG = 11;
    static constexpr uint64_t SYNC_FDOUTPUT_BUF_FLAG = 12;

    static constexpr uint32_t BLOCK_ELEMENT_NUM = SFAVectorService<SFAT>::BYTE_BLOCK / sizeof(T);

    static constexpr uint64_t kvHeadNum = 1ULL;
    static constexpr uint64_t headDim = 512ULL;
    static constexpr uint64_t headDimAlign = 512ULL;
    static constexpr uint64_t headDimRope = 64ULL;
    // Q 在 GM 里是 [T, gSize, 576] 的**单平面 packed**（nope 512 + rope 64 按 head 打包）
    // ⇒ 每个 head 的行距是 576；而 attention_out 是 [T, gSize, 512] 连续布局 ⇒ 行距仍是 512。
    // 两者绝不可混用：kvMergeGm_ 用的是「nope 平面 512 / rope 平面 64」两平面布局，
    // 把它的 headDim 当成 Q 行距会得到 64*h 的整行错位（h=9k 时恰好对齐，极具迷惑性）。
    static constexpr uint64_t qRowStride   = headDim + headDimRope;   // 576
    static constexpr uint64_t outRowStride = headDim;                 // 512
    static_assert((qRowStride * sizeof(Q_T)) % 32U == 0U,
                  "Q head 行距必须是 32B 整数倍（Nd2Nz 的 srcDValue）");
    static constexpr uint32_t msdIterNum = 2U;

    static constexpr uint32_t dbWorkspaceRatio = PRELOAD_NUM;

    const AsuB1TilingView *__restrict tilingData = nullptr;

    TPipe *pipe = nullptr;

    uint64_t mSizeVStart = 0ULL;
    int64_t threshold = 0;
    uint64_t topKBaseOffset = 0ULL;
    uint64_t s2BatchBaseOffset = 0;
    uint64_t tensorACoreOffset = 0ULL;
    uint64_t tensorBCoreOffset = 0ULL;
    uint64_t tensorARopeCoreOffset = 0ULL;
    uint64_t tensorBRopeCoreOffset = 0ULL;
    uint64_t tensorBOffset = 0ULL;
    uint64_t attenOutOffset = 0ULL;

    uint32_t tmpBlockIdx = 0U;
    uint32_t aiCoreIdx = 0U;
    uint32_t usedCoreNum = 0U;

    __gm__ uint8_t *keyPtr = nullptr;
    __gm__ uint8_t *valuePtr = nullptr;
    __gm__ uint8_t *wsBase_ = nullptr;   // 诊断用：workspace 基址（阶段标记落点）
    __gm__ uint8_t *membershipPtr_ = nullptr;

    // offload 注入的暂存（Init 结束时一次性下发给 vectorService）
    __gm__ uint8_t *srcKeyPtr_  = nullptr;
    __gm__ uint8_t *srcRopePtr_ = nullptr;
    __gm__ uint8_t *srcBtPtr_   = nullptr;
    __gm__ uint8_t *tokPosPtr_  = nullptr;
    int64_t srcTblW_      = 0;
    int64_t memberStride_ = 0;
    int64_t ctrlOff_      = 0;
    int64_t segLen_       = 0;
    int64_t hostKvAddr_   = 0;
    int64_t hostBlocks_   = 0;
    int64_t hostTblCols_  = 0;
    int64_t hostBlockSz_  = 0;
    int64_t hostRows_     = 0;
    bool    hostPrimary_  = false;
    bool    asuSourceSet_ = false;
    bool    asuRouteSet_  = false;
    bool    asuHostSet_   = false;

    ConstInfo constInfo{};
    TempLoopInfo tempLoopInfo{};

    SFAMatmulService<SFAT> matmulService;
    SFAVectorService<SFAT> vectorService;

    GlobalTensor<Q_T> queryGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<KVIN_T> keyInGm;   // 与 keyGm 同指针，供 vector 侧按 1B 行（量化档）寻址
    GlobalTensor<KV_T> valueGm;
    GlobalTensor<Q_ROPE_T> qRopeGm;
    GlobalTensor<K_ROPE_T> kRopeGm;

    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<T> softmaxMaxGm;
    GlobalTensor<T> softmaxSumGm;
    GlobalTensor<int32_t> topKGm;

    GlobalTensor<int32_t> actualSeqLengthsQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;
    __aicore__ inline int32_t MetaAt(uint32_t slot, uint32_t i)
    {
        return (slot == 0U) ? actualSeqLengthsQGm.GetValue(i) : actualSeqLengthsKVGm.GetValue(i);
    }

    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<MM2_OUT_T> mm2ResGm;
    GlobalTensor<KV_T> kvMergeGm_;
    GlobalTensor<int32_t> kvValidSizeGm_;

    GlobalTensor<int32_t> mm2ResInt32Gm;
    GlobalTensor<UPDATE_T> vec2ResGm;

    GlobalTensor<T> accumOutGm;
    GlobalTensor<T> lseSumFdGm;
    GlobalTensor<T> lseMaxFdGm;

    GlobalTensor<T> lseSumFaGm;
    GlobalTensor<T> lseMaxFaGm;

    __aicore__ inline void InitTilingData();
    __aicore__ inline void InitCalcParamsEach();
    __aicore__ inline void InitBuffers();
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths);
    __aicore__ inline void InitOutputSingleCore();

    __aicore__ inline void ProcessBalance();
    __aicore__ inline void PreloadPipeline(uint32_t loop, uint64_t s2Start, uint64_t s2LoopIdx,
                                           RunInfo extraInfo[SFA_PRELOAD_TASK_CACHE_SIZE], uint32_t &curTopKIdx, uint64_t &curOffsetInSparseBlock);

    __aicore__ inline void GetActualSeqLen(uint32_t bIdx, uint32_t s1Idx = 0);
    __aicore__ inline void GetSparseActualSeqLen(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx);
    __aicore__ inline void CalcSinnerTopKBegin(RunInfo &info, uint32_t &curTopKIdx, uint64_t &curOffsetInSparseBlock);
    __aicore__ inline void UpdateInnerLoopCond();
    __aicore__ inline void DealActSeqLenIsZero(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx);
    __aicore__ inline void CalcParams(uint32_t loop, uint64_t s2Start, uint32_t s2LoopIdx, RunInfo &info);
    __aicore__ inline void GetAxisStartIdx(uint32_t bN2EndPrev, uint32_t gS1EndPrev, uint32_t s2EndPrev);
    __aicore__ inline uint64_t GetBalanceActualSeqLengths(uint32_t slot, uint32_t bIdx);
    __aicore__ inline uint32_t GetActualSeqLenKV(uint32_t bIdx);
    __aicore__ inline void GetBN2Idx(uint32_t bN2Idx, uint32_t &bIdx, uint32_t &n2Idx);
    __aicore__ inline void UpdateInner(uint32_t &s2End, uint32_t &curS2End, uint32_t s1Idx, bool isEnd);
    __aicore__ inline void GetPreNextTokensLeftUp();

    __aicore__ inline void ComputeMm1(const RunInfo &info);

    __aicore__ inline void ComputeMm2(const RunInfo &info);
    __aicore__ inline void Bmm2DataCopyOut(uint64_t attenOutOffset, LocalTensor<OUT_T> &attenOutUb, uint32_t startRow,
                                           uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void InitAllZeroOutput(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx);
};

template <typename SFAT> __aicore__ inline void AsuMissPackSfaMla<SFAT>::InitTilingData()
{
    usedCoreNum = tilingData->singleCoreParams.usedCoreNum;
    constInfo.coreNumTotal = usedCoreNum;   // 原始 cluster 数（24），phaseC 分片用
    // splitKVNum = 一个 token 的 s2 被切成几段（1 = 不切）。0 视为 1，保证老 tiling 行为不变。
    constInfo.splitKVNum = (tilingData->splitKVParams.s2 == 0U) ? 1U : tilingData->splitKVParams.s2;
    constInfo.segId = (constInfo.splitKVNum > 1U) ? (aiCoreIdx % constInfo.splitKVNum) : 0U;
    constInfo.mmResUbSize = tilingData->singleCoreTensorSize.mmResUbSize;
    constInfo.bmm2ResUbSize = tilingData->singleCoreTensorSize.bmm2ResUbSize;
    constInfo.vec1ResUbSize = constInfo.mmResUbSize * msdIterNum;

    constInfo.batchSize = tilingData->baseParams.batchSize;
    constInfo.qHeadNum = constInfo.gSize = tilingData->baseParams.nNumOfQInOneGroup;
    constInfo.kvSeqSize = tilingData->baseParams.seqSize;
    constInfo.qSeqSize = tilingData->baseParams.qSeqSize;
    constInfo.maxBlockNumPerBatch = tilingData->baseParams.maxBlockNumPerBatch;
    constInfo.kvCacheBlockSize = tilingData->baseParams.blockSize;
    constInfo.outputLayout = static_cast<SFA_LAYOUT>(tilingData->baseParams.outputLayout);
    constInfo.mBaseSize = tilingData->innerSplitParams.mBaseSize;
    constInfo.s2BaseSize = tilingData->innerSplitParams.s2BaseSize;
    constInfo.kvHeadNum = kvHeadNum;
    constInfo.headDim = headDim;
    constInfo.headDimRope = headDimRope;
    constInfo.qRowStride = qRowStride;
    constInfo.sparseBlockSize = tilingData->baseParams.sparseBlockSize;
    constInfo.sparseBlockCount = tilingData->baseParams.sparseBlockCount;
    constInfo.sparseMode = tilingData->baseParams.sparseMode;
    constInfo.preTokens = tilingData->baseParams.preTokens;
    constInfo.nextTokens = tilingData->baseParams.nextTokens;
    constInfo.attentionMode = tilingData->baseParams.attentionMode;
    constInfo.returnSoftmaxLse = tilingData->baseParams.returnSoftmaxLse;

    constInfo.preLoadNum = PRELOAD_NUM;
    constInfo.nBufferMBaseSize = N_BUFFER_M_BASIC_SIZE;
    constInfo.syncV0C1 = SYNC_V0_C1_FLAG;
    constInfo.syncC1V1 = SYNC_C1_V1_FLAG;
    constInfo.syncV1C2 = SYNC_V1_C2_FLAG;
    constInfo.syncC2V2 = SYNC_C2_V2_FLAG;
    constInfo.syncC2V1 = SYNC_C2_V1_FLAG;
    constInfo.syncV1NupdateC2 = SYNC_V1_NUPDATE_C2_FLAG;
}

template <typename SFAT> __aicore__ inline void AsuMissPackSfaMla<SFAT>::InitBuffers()
{
    if ASCEND_IS_AIV {
        vectorService.InitBuffers(pipe);
    } else {
        matmulService.InitBuffers(pipe);
    }
}

template <typename SFAT>
__aicore__ inline void
AsuMissPackSfaMla<SFAT>::InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ,
                                                                __gm__ uint8_t *actualSeqLengths)
{
    constInfo.actualLenDimsQ = tilingData->baseParams.actualLenDimsQ;
    constInfo.actualLenDimsKV = tilingData->baseParams.actualLenDimsKV;
    if (constInfo.actualLenDimsKV != 0) {
        actualSeqLengthsKVGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengths, constInfo.actualLenDimsKV);
    }
    if (constInfo.actualLenDimsQ != 0) {
        actualSeqLengthsQGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQ, constInfo.actualLenDimsQ);
    }
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::InitAllZeroOutput(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx)
{
    if (constInfo.outputLayout == SFA_LAYOUT::TND) {
        uint32_t tBase = bIdx == 0 ? 0 : static_cast<uint32_t>(MetaAt(0U, bIdx - 1U));
        uint32_t s1Count = tempLoopInfo.actS1Size;

        uint64_t attenOutOffset = (tBase + s1Idx) * kvHeadNum * constInfo.gSize * headDim +
                                    n2Idx * constInfo.gSize * headDim;
        sfa_compat::InitOutput<OUT_T>(attentionOutGm[attenOutOffset], constInfo.gSize * headDim, 0);
        if (constInfo.returnSoftmaxLse) {
            uint64_t softmaxSumOffset = n2Idx * static_cast<uint32_t>(MetaAt(0U, constInfo.batchSize - 1U)) * constInfo.gSize +
 	                                    (tBase + s1Idx) * constInfo.gSize;
            uint64_t softmaxMaxOffset = softmaxSumOffset;
            sfa_compat::InitOutput<T>(softmaxSumGm[2U * softmaxSumOffset + constInfo.gSize], constInfo.gSize, 0);
 	        sfa_compat::InitOutput<T>(softmaxMaxGm[2U * softmaxMaxOffset], constInfo.gSize, 0);
        }
    } else if (constInfo.outputLayout == SFA_LAYOUT::BSND) {
        uint64_t attenOutOffset = bIdx * constInfo.qSeqSize * kvHeadNum * constInfo.gSize * headDim +
                                    s1Idx * kvHeadNum * constInfo.gSize * headDim +
                                    n2Idx * constInfo.gSize * headDim;
        sfa_compat::InitOutput<OUT_T>(attentionOutGm[attenOutOffset], constInfo.gSize * headDim, 0);
        if (constInfo.returnSoftmaxLse) {
            uint64_t softmaxSumOffset = bIdx * kvHeadNum * constInfo.qSeqSize * constInfo.gSize +
 	                                    n2Idx * constInfo.qSeqSize * constInfo.gSize +
 	                                    s1Idx * constInfo.gSize;
            uint64_t softmaxMaxOffset = softmaxSumOffset;
            sfa_compat::InitOutput<T>(softmaxSumGm[2U * softmaxSumOffset + constInfo.gSize], constInfo.gSize, 0);
 	        sfa_compat::InitOutput<T>(softmaxMaxGm[2U * softmaxMaxOffset], constInfo.gSize, 0);
        }
    }
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::InitOutputSingleCore()
{
    uint32_t coreNum = usedCoreNum;
    if (coreNum != 0) {
        uint64_t totalOutputSize = constInfo.batchSize * constInfo.qHeadNum * constInfo.qSeqSize * constInfo.headDim;
        uint64_t singleCoreSize = (totalOutputSize + (2 * coreNum) - 1) / (2 * coreNum);
        uint64_t tailSize = totalOutputSize - tmpBlockIdx * singleCoreSize;
        uint64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;
        if (tmpBlockIdx * singleCoreSize < totalOutputSize && singleInitOutputSize > 0) {
            sfa_compat::InitOutput<OUT_T>(attentionOutGm[tmpBlockIdx * singleCoreSize], singleInitOutputSize, 0);
        }
        if (constInfo.returnSoftmaxLse) {
            uint64_t totalReturnSoftmaxSize = constInfo.batchSize * constInfo.kvHeadNum * constInfo.qSeqSize * constInfo.gSize;
            uint64_t singleCoreReturnSoftmaxSize = (totalReturnSoftmaxSize + (2 * coreNum) - 1) / (2 * coreNum);
            uint64_t tailReturnSoftmaxSize = totalReturnSoftmaxSize - tmpBlockIdx * singleCoreReturnSoftmaxSize;
            uint64_t singleInitReturnSoftmaxSize = tailReturnSoftmaxSize < singleCoreReturnSoftmaxSize ?
                                                   tailReturnSoftmaxSize : singleCoreReturnSoftmaxSize;
            if (tmpBlockIdx * singleCoreReturnSoftmaxSize < totalReturnSoftmaxSize && singleInitReturnSoftmaxSize > 0) {
                sfa_compat::InitOutput<T>(softmaxSumGm[2U * tmpBlockIdx * singleCoreReturnSoftmaxSize + constInfo.gSize], singleInitReturnSoftmaxSize, 0);
                sfa_compat::InitOutput<T>(softmaxMaxGm[2U * tmpBlockIdx * singleCoreReturnSoftmaxSize], singleInitReturnSoftmaxSize, 0);
            }
        }
        if (LAYOUT_T != SFA_LAYOUT::TND) { SyncAll(); }
    }
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::GetActualSeqLen(uint32_t bIdx, uint32_t s1Idx)
{
    tempLoopInfo.curActualSeqLenOri = GetActualSeqLenKV(bIdx);
    tempLoopInfo.actS1Size = GetBalanceActualSeqLengths(0U, bIdx);
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::GetSparseActualSeqLen(uint32_t bIdx, uint32_t s1Idx,
                                                                            uint32_t n2Idx)
{
    if (tempLoopInfo.nextTokensPerBatch < 0 && s1Idx < (-tempLoopInfo.nextTokensPerBatch)) {
        tempLoopInfo.curActualSeqLen = 0;
        return;
    }
    int64_t threshold = tempLoopInfo.curActualSeqLenOri;
    if (constInfo.sparseMode == 3) {
        threshold = static_cast<int64_t>(tempLoopInfo.nextTokensPerBatch) + s1Idx + 1;
    }

    tempLoopInfo.curActualSeqLen = (constInfo.sparseBlockCount * constInfo.sparseBlockSize > threshold) ?
                                           threshold :
                                           constInfo.sparseBlockCount * constInfo.sparseBlockSize;
}

template <typename SFAT>
__aicore__ inline uint32_t AsuMissPackSfaMla<SFAT>::GetActualSeqLenKV(uint32_t bIdx)
{
    if constexpr (KV_LAYOUT_T == SFA_LAYOUT::TND) {
        if (bIdx > 0) {
            return MetaAt(2U, bIdx) - MetaAt(2U, bIdx - 1U);
        } else if (bIdx == 0) {
            return MetaAt(2U, 0U);
        } else {
            return 0;
        }
    } else {
        if (constInfo.actualLenDimsKV == 0) {
            return constInfo.kvSeqSize;
        } else if (constInfo.actualLenDimsKV == 1) {
            return MetaAt(2U, 0U);
        } else {
            return MetaAt(2U, bIdx);
        }
    }
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::DealActSeqLenIsZero(uint32_t bIdx, uint32_t s1Idx, uint32_t n2Idx)
{
    if ASCEND_IS_AIV {
        InitAllZeroOutput(bIdx, s1Idx, n2Idx);
    }
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::GetPreNextTokensLeftUp()
{
    if (constInfo.sparseMode == 3) {
        tempLoopInfo.nextTokensPerBatch =
            static_cast<int32_t>(tempLoopInfo.curActualSeqLenOri) - static_cast<int32_t>(tempLoopInfo.actS1Size);
    }
}

template <typename SFAT> __aicore__ inline void AsuMissPackSfaMla<SFAT>::UpdateInnerLoopCond()
{
    if ((tempLoopInfo.curActualSeqLen == 0) || (tempLoopInfo.actS1Size == 0)) {
        tempLoopInfo.curActSeqLenIsZero = true;
        return;
    }
    tempLoopInfo.curActSeqLenIsZero = false;
    tempLoopInfo.mBasicSizeTail = (tempLoopInfo.actS1Size * constInfo.gSize) % constInfo.mBaseSize;
    tempLoopInfo.mBasicSizeTail =
        (tempLoopInfo.mBasicSizeTail == 0) ? constInfo.mBaseSize : tempLoopInfo.mBasicSizeTail;
    tempLoopInfo.s2LoopTimes = 0;
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::UpdateInner(uint32_t &s2End, uint32_t &curS2End,
                                                                                  uint32_t s1Idx, bool isEnd)
{
    uint32_t s1BaseSize = 1;
    int64_t s1Offset = s1BaseSize * s1Idx;
    int64_t s2LastToken = Min(s1Offset + tempLoopInfo.nextTokensPerBatch + s1BaseSize,tempLoopInfo.curActualSeqLenOri);
    s2LastToken = Min(constInfo.sparseBlockSize * constInfo.sparseBlockCount, s2LastToken);
    curS2End = (s2LastToken + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
    tempLoopInfo.s2LoopTimes = isEnd ? constInfo.s2End + 1 : curS2End;
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::Init(__gm__ uint8_t *query,
                       __gm__ uint8_t *key, __gm__ uint8_t *value,
                       __gm__ uint8_t *sparseIndices,
                       __gm__ uint8_t *actualSeqLengthsQ,
                       __gm__ uint8_t *actualSeqLengths,
                       __gm__ uint8_t *blockTable,
                       __gm__ uint8_t *queryRope, __gm__ uint8_t *keyRope,
                       __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum,
                       __gm__ uint8_t *workspace, const AsuB1TilingView *__restrict tiling,
                       __gm__ uint8_t *gmTiling, TPipe *tPipe)
{
    if ASCEND_IS_AIV {
        tmpBlockIdx = GetBlockIdx();
        aiCoreIdx = tmpBlockIdx / 2;
    } else {
        tmpBlockIdx = GetBlockIdx();
        aiCoreIdx = tmpBlockIdx;
    }

    tilingData = tiling;
    wsBase_ = workspace;
    if ASCEND_IS_AIC {
    }

    InitTilingData();
    if ASCEND_IS_AIC {
    }
    InitActualSeqLen(actualSeqLengthsQ, actualSeqLengths);
    if ASCEND_IS_AIC {
    }

    InitCalcParamsEach();
    if ASCEND_IS_AIC {
    }
    pipe = tPipe;
    keyPtr = key;
    valuePtr = value;

    queryGm.SetGlobalBuffer((__gm__ Q_T *)query);
    keyGm.SetGlobalBuffer((__gm__ KV_T *)keyPtr);
    keyInGm.SetGlobalBuffer((__gm__ KVIN_T *)keyPtr);
    valueGm.SetGlobalBuffer((__gm__ KV_T *)valuePtr);
    qRopeGm.SetGlobalBuffer((__gm__ Q_ROPE_T *)queryRope);
    kRopeGm.SetGlobalBuffer((__gm__ K_ROPE_T *)keyRope);

    attentionOutGm.SetGlobalBuffer((__gm__ OUT_T *)attentionOut);
    softmaxMaxGm.SetGlobalBuffer((__gm__ T *)softmaxMax);
    softmaxSumGm.SetGlobalBuffer((__gm__ T *)softmaxSum);
    if ASCEND_IS_AIV {
        if (constInfo.needInit && LAYOUT_T != SFA_LAYOUT::TND) {
            InitOutputSingleCore();
        }
    }

    uint64_t offset = 0;
    mm1ResGm.SetGlobalBuffer(
        (__gm__ MM1_OUT_T *)(workspace + offset +
                             aiCoreIdx * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(MM1_OUT_T)));
    offset += usedCoreNum * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(MM1_OUT_T);

    vec1ResGm.SetGlobalBuffer(
        (__gm__ KV_T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(KV_T)));
    offset += usedCoreNum * dbWorkspaceRatio * constInfo.mmResUbSize * sizeof(KV_T);

    mm2ResGm.SetGlobalBuffer(
        (__gm__ MM2_OUT_T *)(workspace + offset +
                             aiCoreIdx * dbWorkspaceRatio * constInfo.bmm2ResUbSize * sizeof(MM2_OUT_T)));
    offset += usedCoreNum * dbWorkspaceRatio * constInfo.bmm2ResUbSize * sizeof(MM2_OUT_T);
    mm2ResInt32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(mm2ResGm.GetPhyAddr(0)));

    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        kvMergeGm_.SetGlobalBuffer((__gm__ KV_T *)(workspace + offset + aiCoreIdx * 512 * 576 * 4 * sizeof(KV_T)));
        offset += usedCoreNum * 512 * 576 * 4 * sizeof(KV_T);

        kvValidSizeGm_.SetGlobalBuffer(
            (__gm__ int32_t *)(workspace + offset + (aiCoreIdx * 2) * 128 * 4 * sizeof(int32_t)));
        // 每个 AIC 2 个 subblock × 128 项 int32（4 slot 的 ring）。此前漏推进 offset，
        // 会让下面的 FD 三块（accumOut / lseMax / lseSum）与 kvValidSize 同址重叠。
        offset += usedCoreNum * 2U * 128U * 4U * sizeof(int32_t);
    }

    if constexpr (FLASH_DECODE) {
        // 用 host 显式给的 wsOffSlot 定位（user 相对，与 wsOffSoftmaxMax 同一基准），
        // 不依赖 device/host 两侧 offset 累加是否严格对齐。
        const uint64_t fdOff = static_cast<uint64_t>(tilingData->wsOffPartial);
        accumOutGm.SetGlobalBuffer((__gm__ float *)(workspace + fdOff));
        lseSumFdGm.SetGlobalBuffer((__gm__ float *)(workspace + fdOff) +
                                   tilingData->splitKVParams.accumOutSize);
        lseMaxFdGm.SetGlobalBuffer((__gm__ float *)(workspace + fdOff) +
                                   tilingData->splitKVParams.accumOutSize +
                                   tilingData->splitKVParams.logSumExpSize / 2);
    }

    (void)blockTable;
    membershipPtr_ = sparseIndices;
    if ASCEND_IS_AIV {
        vectorService.AsuSetMembership(membershipPtr_);
        vectorService.AsuSetSource(srcKeyPtr_, srcRopePtr_, srcBtPtr_, tokPosPtr_, srcTblW_);
        vectorService.AsuSetOffloadRoute(memberStride_, ctrlOff_, segLen_);
        vectorService.AsuSetHostKv(hostKvAddr_, hostBlocks_, hostTblCols_, hostBlockSz_, hostRows_,
                                   hostPrimary_);
        vectorService.InitParams(constInfo, tilingData);
        vectorService.InitMm2ResInt32GmGlobalTensor(mm2ResInt32Gm);
        if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
            vectorService.InitVec0GlobalTensor(kvValidSizeGm_, kvMergeGm_, kRopeGm, keyInGm);
        }
        vectorService.InitVec1GlobalTensor(mm1ResGm, vec1ResGm, actualSeqLengthsQGm,
                                           actualSeqLengthsKVGm, lseMaxFdGm, lseSumFdGm, topKGm, softmaxMaxGm, softmaxSumGm);
        vectorService.InitVec2GlobalTensor(accumOutGm, vec2ResGm, mm2ResGm, attentionOutGm);
        if constexpr (FLASH_DECODE) {
            // FD 区用裸指针显式交给 vector service（accum / lseSum / lseMax 三段连续）
            const uint64_t fdOff = static_cast<uint64_t>(tilingData->wsOffPartial);
            vectorService.AsuSetFdBase(workspace + fdOff,
                                       tilingData->splitKVParams.accumOutSize,
                                       tilingData->splitKVParams.logSumExpSize / 2U);
        }
    }

    if ASCEND_IS_AIC {
        matmulService.InitParams(constInfo);
        matmulService.InitMm1GlobalTensor(queryGm, qRopeGm, keyGm, kRopeGm, mm1ResGm);
        matmulService.InitMm2GlobalTensor(vec1ResGm, valueGm, mm2ResGm, attentionOutGm);
        matmulService.InitPageAttentionInfo(kvMergeGm_, topKGm,
                                            constInfo.kvCacheBlockSize, constInfo.maxBlockNumPerBatch);
    }
    if ASCEND_IS_AIC {
    }
    if (pipe != nullptr) {
        InitBuffers();
    }
    if ASCEND_IS_AIC {
    }
}

template <typename SFAT> __aicore__ inline void AsuMissPackSfaMla<SFAT>::InitCalcParamsEach()
{
    // FD partial / lse 的每段行数 = 全局 head 行数（TND: ΣactS1 * gSize）
    if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
        constInfo.fdRowsTotal = (constInfo.batchSize == 0U) ? 0ULL :
            static_cast<uint64_t>(MetaAt(0U, constInfo.batchSize - 1U)) *
            static_cast<uint64_t>(constInfo.gSize);
    } else {
        constInfo.fdRowsTotal = static_cast<uint64_t>(constInfo.batchSize) *
                                static_cast<uint64_t>(constInfo.qSeqSize) *
                                static_cast<uint64_t>(constInfo.gSize);
    }

    uint32_t totalBaseNum = 0;
	uint32_t s1GBaseSize = constInfo.gSize;
	uint32_t actBatchS2 = 1;
    // ── unit 拆分：一个 base task 由 splitKVNum 个核分担（每核负责一段 s2）──
    // coreNum 表示"能承载多少个 base task"，currCoreIdx 是"本核属于哪个任务组"。
    const uint32_t unitNum = (constInfo.splitKVNum == 0U) ? 1U : constInfo.splitKVNum;
    const uint32_t blockNum = usedCoreNum;                       // host 给的 cluster 数（24）
    uint32_t coreNum = blockNum / unitNum;
    if (coreNum == 0U) { coreNum = 1U; }
	uint32_t currCoreIdx = aiCoreIdx / unitNum;
    uint32_t actBatchS1 = 1;
    for (uint32_t bIdx = 0; bIdx < constInfo.batchSize; bIdx++) {
		uint32_t actBatchS1 = GetBalanceActualSeqLengths(0U, bIdx);
        if (actBatchS1 < constInfo.qSeqSize) {
            constInfo.needInit = true;
        }
        totalBaseNum += actBatchS1*actBatchS2 ;
    }
    uint32_t avgBaseNum = 1;
    if (totalBaseNum > coreNum) {
        avgBaseNum = (totalBaseNum + coreNum - 1) / coreNum;
    }else {
        coreNum = (totalBaseNum == 0U) ? 1U : totalBaseNum;
    }
    // 实际参与的核 = 任务组数 × 每组 unitNum 个核（aiCoreIdx 连续；>= usedCoreNum 的核只参与 phaseC 屏障）
    usedCoreNum = coreNum * unitNum;
    if (blockNum < usedCoreNum) { usedCoreNum = blockNum; }
    if(aiCoreIdx>=usedCoreNum){
        return;
    }
	uint32_t accumBaseNum = 0;
    uint32_t targetBaseNum = 0;
    uint32_t lastValidBIdx = 0;
    uint32_t lastValidactBatchS1=0;
    bool setStart=false;
	targetBaseNum = (currCoreIdx + 1) * avgBaseNum;
    uint32_t targetStartBaseNum = targetBaseNum-avgBaseNum;
    for (uint32_t bN2Idx = 0; bN2Idx < constInfo.batchSize * constInfo.kvHeadNum; bN2Idx++) {
        uint32_t bIdx = bN2Idx / constInfo.kvHeadNum;
		actBatchS1 = GetBalanceActualSeqLengths(0U, bIdx);
        for (uint32_t s1GIdx = 0; s1GIdx < actBatchS1; s1GIdx++) {
            accumBaseNum += 1;
            if(!setStart && accumBaseNum >= targetStartBaseNum){
                constInfo.bN2Start = bN2Idx;
                constInfo.gS1Start = s1GIdx;
                setStart=true;
            }
            if (accumBaseNum >= targetBaseNum) {
                constInfo.bN2End = bN2Idx;
                constInfo.gS1End = s1GIdx;
                constInfo.s2End = 0;
                constInfo.coreStartKVSplitPos = 0;
                // ★ 判据必须用「任务组号」而不是「核号」：s2 切核时同一组的 unitNum 个核
                //   共用同一份 [bN2Start..bN2End] 范围、靠 segId 切 s2；若这里按 aiCoreIdx!=0
                //   推进，组内其余核的 bN2Start 会被推到 bN2End+1 ⇒ 主 loop 一次都不跑
                //   ⇒ 它们的 FD partial 全 0（曾表现为 phaseC 只有 seg0 有数据、corr≈1/nSeg）。
                //   unitNum==1（nSeg=1）时 currCoreIdx==aiCoreIdx，与原行为完全等价。
                // 另外：推进后若越过 bN2End/gS1End 则回退 —— 否则该核一行都不写（B>=32 且
                // task 数不能整除核数时必现：表现为部分 token 的 attention_out 保持初值）。
                if (currCoreIdx != 0U) {
                    const uint32_t prevB = constInfo.bN2Start;
                    const uint32_t prevS = constInfo.gS1Start;
                    GetAxisStartIdx(constInfo.bN2Start, constInfo.gS1Start, 0);
                    if ((constInfo.bN2Start > constInfo.bN2End) ||
                        (constInfo.bN2Start == constInfo.bN2End &&
                         constInfo.gS1Start > constInfo.gS1End)) {
                        constInfo.bN2Start = prevB;
                        constInfo.gS1Start = prevS;
                    }
                }
                return;
			}
		}
		if ((actBatchS1 > 0) && (actBatchS2 > 0)) {
            lastValidBIdx = bIdx;
            lastValidactBatchS1 = actBatchS1;
        }
    }
    if (!setStart){
        constInfo.bN2Start = lastValidBIdx;
        constInfo.gS1Start = lastValidactBatchS1-1;
    }
    if (accumBaseNum < targetBaseNum) {
		constInfo.bN2End = lastValidBIdx;
        constInfo.gS1End = lastValidactBatchS1-1;
        constInfo.s2End = 0;
        constInfo.coreStartKVSplitPos = 0;
        if (currCoreIdx != 0U) {
            GetAxisStartIdx(constInfo.bN2Start, constInfo.gS1Start, 0);
        }
        return;
    }
}

template <typename SFAT>
__aicore__ inline void
AsuMissPackSfaMla<SFAT>::Bmm2DataCopyOut(uint64_t attenOutOffset, LocalTensor<OUT_T> &attenOutUb,
                                                               uint32_t startRow, uint32_t dealRowCount,
                                                               uint32_t columnCount, uint32_t actualColumnCount)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = dealRowCount;
    dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
    dataCopyParams.srcStride = (columnCount - actualColumnCount) / (SFAVectorService<SFAT>::BYTE_BLOCK / sizeof(OUT_T));
    dataCopyParams.dstStride = 0;
    DataCopyPad(attentionOutGm[attenOutOffset + (mSizeVStart + startRow) * actualColumnCount], attenOutUb,
                dataCopyParams);
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::CalcParams(uint32_t loop, uint64_t s2Start,
                                                                                 uint32_t s2LoopIdx, RunInfo &info)
{
    info.loop = loop;
    info.bIdx = tempLoopInfo.bIdx;
    info.gS1Idx = tempLoopInfo.gS1Idx;
    info.s2Idx = s2LoopIdx;
    info.curSInnerLoopTimes = tempLoopInfo.s2LoopTimes;

    info.tndIsS2SplitCore = tempLoopInfo.tndIsS2SplitCore;
    info.tndCoreStartKVSplitPos = tempLoopInfo.tndCoreStartKVSplitPos;
    info.isBmm2Output = false;

    info.actS1Size = tempLoopInfo.actS1Size;

    info.actMBaseSize = constInfo.mBaseSize;
    uint32_t remainedGS1Size = tempLoopInfo.actS1Size * constInfo.gSize - tempLoopInfo.gS1Idx;
    if (remainedGS1Size <= constInfo.mBaseSize && remainedGS1Size > 0) {
        info.actMBaseSize = tempLoopInfo.mBasicSizeTail;
    }

    info.isValid = s2LoopIdx < tempLoopInfo.s2LoopTimes;

    if ASCEND_IS_AIV {
        info.mSize = info.actMBaseSize;
        info.mSizeV = (info.mSize <= 16) ? info.mSize : (((info.mSize + 15) / 16 + 1) / 2 * 16);
        info.mSizeVStart = 0;
        if (tmpBlockIdx % 2 == 1) {
            info.mSizeVStart = info.mSizeV;
            info.mSizeV = info.mSize - info.mSizeV;
        }
    }

    info.isChangeBatch = false;

    info.isFirstSInnerLoop = s2LoopIdx == s2Start;
    if (info.isFirstSInnerLoop) {
        tempLoopInfo.bn2IdxInCurCore++;
    }
    info.isLastS2Loop = s2LoopIdx == tempLoopInfo.s2LoopTimes - 1;
    info.bn2IdxInCurCore = tempLoopInfo.bn2IdxInCurCore - 1;
    uint64_t actualSeqQPrefixSum;
    if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
        actualSeqQPrefixSum = (info.bIdx <= 0) ? 0 : static_cast<uint64_t>(MetaAt(0U, info.bIdx - 1U));
    } else {
        actualSeqQPrefixSum = (info.bIdx <= 0) ? 0 : info.bIdx * constInfo.qSeqSize;
    }
    info.tndBIdxOffsetForQ = actualSeqQPrefixSum * constInfo.qHeadNum * qRowStride;

    uint64_t actualSeqKVPrefixSum;
    if constexpr (KV_LAYOUT_T == SFA_LAYOUT::TND) {
        actualSeqKVPrefixSum = (info.bIdx <= 0) ? 0 : static_cast<uint64_t>(MetaAt(2U, info.bIdx - 1U));
    } else {
        actualSeqKVPrefixSum = (info.bIdx <= 0) ? 0 : info.bIdx * constInfo.kvSeqSize;
    }
    info.tndBIdxOffsetForKV = actualSeqKVPrefixSum * constInfo.kvHeadNum * headDim;

    if (info.isFirstSInnerLoop) {
        // rope 基址（qRopeGm）已含第 0 个 head 的 +512，故按 token 推进时行距同样是 576（64 个 packed head）
        uint64_t tndBIdxRopeOffsetForQ = actualSeqQPrefixSum * constInfo.qHeadNum * qRowStride;
        tensorACoreOffset = info.tndBIdxOffsetForQ + info.gS1Idx * qRowStride;
        tensorARopeCoreOffset = tndBIdxRopeOffsetForQ + info.gS1Idx * qRowStride;
        // attention_out 是 [T, gSize, 512] 连续布局，行基址必须按 512 算，不能跟 Q 的 576
        attenOutOffset = actualSeqQPrefixSum * constInfo.qHeadNum * outRowStride +
                         info.gS1Idx * outRowStride;

        uint64_t tndBIdxRopeOffsetForK = actualSeqKVPrefixSum * constInfo.kvHeadNum * headDimRope;
        tensorBCoreOffset = info.tndBIdxOffsetForKV + info.n2Idx * headDim;
        tensorBRopeCoreOffset = tndBIdxRopeOffsetForK + info.n2Idx * headDimRope;
        if (constInfo.sparseMode == 3) {
            threshold = static_cast<int64_t>(tempLoopInfo.nextTokensPerBatch) + info.gS1Idx / constInfo.gSize + 1;
        } else {
            threshold = tempLoopInfo.curActualSeqLenOri;
        }
        if constexpr(LAYOUT_T == SFA_LAYOUT::BSND) {
            topKBaseOffset = info.bIdx * constInfo.qSeqSize * constInfo.kvHeadNum * constInfo.sparseBlockCount +
                            info.gS1Idx / constInfo.gSize * constInfo.kvHeadNum * constInfo.sparseBlockCount +
                            info.n2Idx * constInfo.sparseBlockCount;
        } else if (LAYOUT_T == SFA_LAYOUT::TND) {
            // 直接由 token 前缀推 topk 基址；不要再用 tndBIdxOffsetForQ / headDim 反解
            // （那个式子依赖 Q 行距 = headDim，改成 576 后会算错）
            topKBaseOffset = actualSeqQPrefixSum * constInfo.kvHeadNum * constInfo.sparseBlockCount +
                             info.n2Idx * constInfo.sparseBlockCount +
                             info.gS1Idx / constInfo.gSize * constInfo.kvHeadNum * constInfo.sparseBlockCount;
        } else {
            topKBaseOffset = info.bIdx * constInfo.kvHeadNum * constInfo.qSeqSize * constInfo.sparseBlockCount +
                            info.n2Idx * constInfo.qSeqSize * constInfo.sparseBlockCount +
                            info.gS1Idx / constInfo.gSize * constInfo.sparseBlockCount;
        }
    }
    info.topKBaseOffset = topKBaseOffset;
    info.threshold = threshold;
    info.tensorAOffset = tensorACoreOffset;
    info.tensorARopeOffset = tensorARopeCoreOffset;
    info.tensorBOffset = tensorBCoreOffset;
    info.tensorBRopeOffset = tensorBRopeCoreOffset;
    info.attenOutOffset = attenOutOffset;

    uint64_t sInnerOffsetDataSize = info.s2Idx * constInfo.s2BaseSize;
    info.s2BatchOffset = s2BatchBaseOffset + sInnerOffsetDataSize;

    info.curActualSeqLenOri = tempLoopInfo.curActualSeqLenOri;
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        if (tempLoopInfo.curActualSeqLen > sInnerOffsetDataSize) {
            info.actualSingleProcessSInnerSize = tempLoopInfo.curActualSeqLen - sInnerOffsetDataSize;
            info.actualSingleProcessSInnerSize = info.actualSingleProcessSInnerSize > constInfo.s2BaseSize ?
                                                constInfo.s2BaseSize : info.actualSingleProcessSInnerSize;
        } else {
            info.actualSingleProcessSInnerSize = 0;
        }
        info.actualSingleProcessSInnerSizeAlign =
            SFAAlign((uint32_t)info.actualSingleProcessSInnerSize, (uint32_t)SFAVectorService<SFAT>::BYTE_BLOCK);
    }
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::ComputeMm1(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;
        matmulService.ComputeMm1(info, mSplitInfo);
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC1V1);
    }
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::ComputeMm2(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;
        CrossCoreWaitFlag(constInfo.syncV1C2);
        matmulService.ComputeMm2(info, mSplitInfo);
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC2V2);
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC2V1);
    }
}

template <typename SFAT> __aicore__ inline void AsuMissPackSfaMla<SFAT>::Process()
{
    if ASCEND_IS_AIC {
    }
#if (ASU_KVQ_DBG == 4)
    // 诊断档 4：两核在进入计算前直接返回。用于判定「Trap 是否在 Init / InitBuffers 之前或之中」，
    // 同时验证 workspace 阶段标记通道是否可用（正常应看到 1/2/3/20，且不 Trap）。
    return;
#endif
    // ── FD lse 预清零（nSeg>1）：空段（topk 段数 < nSeg）不会有核写它，
    //    靠 sum=0 ⇒ c_n=0 让它在 phaseC 里自动不参与合并。只清 lse 两块（很小），
    //    accum 里的残余会因为 c_n=0 而乘成 0，不需要清。
    // 1) 事件/默认 buffer 就绪（清零与主计算都依赖流水线状态已建立）
    if (aiCoreIdx < usedCoreNum) {
        if ASCEND_IS_AIV {
            vectorService.AllocEventID();
            vectorService.InitSoftmaxDefaultBuffer();
        } else {
            matmulService.AllocEventID();
        }
    }

    // 2) FD lse 预清零（必须在任何段的 partial/lse 写入之前）
    if ASCEND_IS_AIV {
        if (constInfo.splitKVNum > 1U &&
            aiCoreIdx < usedCoreNum && GetSubBlockIdx() == 0U) {
            vectorService.AsuZeroLse(aiCoreIdx, usedCoreNum, 3U);   // 3 = sum 与 max 两块都清
        }
    }

    // 3) Mix 全核同步：isAIVOnly 必须 false（官方约束：Mix 算子用 true 只做 Vector 全核同步）。
    //    <false> 内部是「AIC 等 AIV → 跨 AIC → AIV 等 AIC」三步握手 ⇒ AIC/AIV 都必须调用。
    if (constInfo.splitKVNum > 1U) {
        SyncAll<false>();
    }

    // 4) 主计算
    if (aiCoreIdx < usedCoreNum) {
        ProcessBalance();

        if ASCEND_IS_AIV {
            vectorService.FreeEventID();
        } else {
            matmulService.FreeEventID();
        }
    }

    // ── phase 切换 + phaseC：严格照 A3 融合算子的规范
    //    （asu_fused4_chain.cpp:147-156 / fused_lightning_indexer_lookup_kv_gather_sfa.cpp:99-102）：
    //      PipeBarrier<PIPE_ALL> → SyncAll（两核都有工作的前驱用 <false>）→ tPipe.Reset()（全核执行）
    //      → 新 phase 重新 InitBuffer → 重新 AllocEventID → 才能继续发 MTE。
    //    Reset 把主 phase 的全部 UB buffer 还池、分配游标归零；不 Reset 就借旧 buffer 或另开
    //    第二个 TPipe，A3 上必 507057（旧结论：能 InitBuffer/Get<>，但发不出任何 MTE 指令）。
    if (constInfo.splitKVNum > 1U) {
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
        if (pipe != nullptr) {
            pipe->Reset();      // ★ 与 FLKS 一致：Reset 在 AIV 守卫之外，AIC 与 AIV 都执行
        }
        if ASCEND_IS_AIV {
            vectorService.InitPhaseCBuffers(pipe);   // Reset 之后重新 InitBuffer（专用 4 块）
            vectorService.AllocEventID();            // 重新 arm 7 个 MTE/V 令牌
            if (aiCoreIdx < usedCoreNum && GetSubBlockIdx() == 0U) {
                vectorService.AsuPhaseCMerge(aiCoreIdx, usedCoreNum);
            }
            vectorService.FreeEventID();
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();      // 收尾：AIC 不许在 AIV 之前退出
    }
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::GetBN2Idx(uint32_t bN2Idx, uint32_t &bIdx,
                                                                                uint32_t &n2Idx)
{
    bIdx = bN2Idx / kvHeadNum;
    n2Idx = bN2Idx % kvHeadNum;
}

template <typename SFAT> __aicore__ inline void AsuMissPackSfaMla<SFAT>::ProcessBalance()
{
    RunInfo extraInfo[SFA_PRELOAD_TASK_CACHE_SIZE];
    uint32_t gloop = 0;
    int gS1LoopEnd;
    bool globalLoopStart = true;
    if ASCEND_IS_AIC {
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_FIX>(constInfo.syncC2V1);
        if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
        }
    }
    for (uint32_t bN2LoopIdx = constInfo.bN2Start; bN2LoopIdx <= constInfo.bN2End; bN2LoopIdx++) {
        GetBN2Idx(bN2LoopIdx, tempLoopInfo.bIdx, tempLoopInfo.n2Idx);
        GetActualSeqLen(tempLoopInfo.bIdx);
        GetPreNextTokensLeftUp();
        if (tempLoopInfo.actS1Size == 0) {
            continue;
        }
        int gS1SplitNum = (tempLoopInfo.actS1Size * constInfo.gSize + constInfo.mBaseSize - 1) / constInfo.mBaseSize;
        gS1LoopEnd = (bN2LoopIdx == constInfo.bN2End) ? constInfo.gS1End : gS1SplitNum - 1;
        int64_t prefixQ = 0;
        if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
            prefixQ = (tempLoopInfo.bIdx <= 0) ? 0 :
                static_cast<int64_t>(MetaAt(0U, tempLoopInfo.bIdx - 1U));
        }
        for (uint32_t gS1LoopIdx = constInfo.gS1Start; gS1LoopIdx <= gS1LoopEnd; gS1LoopIdx++) {
            tempLoopInfo.gS1Idx = gS1LoopIdx * constInfo.mBaseSize;
            GetSparseActualSeqLen(tempLoopInfo.bIdx, gS1LoopIdx, tempLoopInfo.n2Idx);
            UpdateInnerLoopCond();

            // membership / offload_query 按 **全局 token 行** 预取并就地三态编码。
            // 行号与 MergeKv 内 tokenRow 的算法逐字一致（TND: prefixQ + s1InBatch）。
            if ASCEND_IS_AIV {
                int64_t tokenRow = 0;
                if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
                    tokenRow = (prefixQ + static_cast<int64_t>(tempLoopInfo.gS1Idx) /
                                             static_cast<int64_t>(constInfo.gSize)) *
                                   static_cast<int64_t>(constInfo.kvHeadNum) +
                               static_cast<int64_t>(tempLoopInfo.n2Idx);
                } else {
                    tokenRow = static_cast<int64_t>(tempLoopInfo.bIdx) *
                                   static_cast<int64_t>(constInfo.qSeqSize) +
                               static_cast<int64_t>(tempLoopInfo.gS1Idx) /
                                   static_cast<int64_t>(constInfo.gSize);
                }
                vectorService.AsuPreloadSlotMissRow(tokenRow);
            }

            if (tempLoopInfo.curActSeqLenIsZero) {
                // 整 token 无命中：只让 seg0 清零一次，其它段什么都不做（避免多核重复写同一块）
                if (constInfo.segId == 0U) {
                    DealActSeqLenIsZero(tempLoopInfo.bIdx, gS1LoopIdx, tempLoopInfo.n2Idx);
                }
            }
            int s2SplitNum =
                (tempLoopInfo.curActualSeqLen + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
            bool isEnd = (bN2LoopIdx == constInfo.bN2End) && (gS1LoopIdx == constInfo.gS1End);

            // ── s2 切核：把本 token 的 s2Total 个 s2 loop 均分给 splitKVNum 个核 ──
            // segBeg/segEnd 都是**全局** loop 下标（不是偏移），因为 MergeKv 里
            // topkGmIdxAcc = (s2GmStartOffset + s2Idx*s2BaseSize)/sparseBlockSize 要按全局 topk 取
            // membership；而写 kvMergeGm_ 用的是段内 0 基偏移，两者天然解耦。
            const uint32_t nSeg = constInfo.splitKVNum;
            const uint32_t perSeg =
                (static_cast<uint32_t>(s2SplitNum) + nSeg - 1U) / nSeg;
            uint32_t segBeg = static_cast<uint32_t>(constInfo.segId) * perSeg;
            uint32_t segEnd = segBeg + perSeg;
            if (segEnd > static_cast<uint32_t>(s2SplitNum)) {
                segEnd = static_cast<uint32_t>(s2SplitNum);
            }
            if (segBeg >= segEnd) {
                // 本段无工作（topk 段数 < nSeg）：等价成空段，仍走 drain 以保持流水线状态一致
                segBeg = 0U;
                segEnd = 0U;
            }
            tempLoopInfo.s2LoopTimes = segEnd;
            tempLoopInfo.tndIsS2SplitCore = (nSeg > 1U);
            tempLoopInfo.tndCoreStartKVSplitPos = static_cast<uint32_t>(constInfo.segId);
            // ★ 每个 token 结束都必须 drain 流水（2 个空转），**不能只给本核最后一个 token**：
            //   PreloadPipeline 的 vec1/vec2 落后 vec0 约 2 个 loop，`AsuPreloadSlotMissRow`
            //   又在下一个 token 的 gS1 迭代开头就覆盖 slotRowUb_/srcTokRowUb_/srcBlkRowUb_。
            //   原先 `isEnd ? 2 : 0` 让非末 token 完全不 drain，于是「每核 >= 2 个 token 且含 miss」
            //   时上一个 token 仍在途的 miss 表被覆盖 ⇒ 数值错（实测 hit=1.0 正常、hit=0.9 时
            //   B>=25 即 dmax≈3.4e-3；B<=24 每核 1 个 token 所以不暴露）。
            constexpr uint32_t kPipelineDrainLoops = 2U;
            const uint32_t extraLoop = kPipelineDrainLoops;

            uint32_t curTopKIdx = 0;
            uint64_t curOffsetInSparseBlock = 0;
            for (uint32_t s2LoopIdx = segBeg; s2LoopIdx < (segEnd + extraLoop); s2LoopIdx++) {
                PreloadPipeline(gloop, segBeg, s2LoopIdx, extraInfo, curTopKIdx, curOffsetInSparseBlock);
                ++gloop;
            }
            globalLoopStart = false;
        }
        constInfo.gS1Start = 0;
    }
    if ASCEND_IS_AIV {
        CrossCoreWaitFlag(constInfo.syncC2V1);
        if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
            CrossCoreWaitFlag(3);
            CrossCoreWaitFlag(3);
            CrossCoreWaitFlag(3);
            CrossCoreWaitFlag(3);
        }
    }
}

template <typename SFAT>
__aicore__ inline void
AsuMissPackSfaMla<SFAT>::PreloadPipeline(uint32_t loop, uint64_t s2Start, uint64_t s2LoopIdx,
                                                               RunInfo extraInfo[SFA_PRELOAD_TASK_CACHE_SIZE], uint32_t &curTopKIdx, uint64_t &curOffsetInSparseBlock)
{
    RunInfo &extraInfo0 = extraInfo[loop % SFA_PRELOAD_TASK_CACHE_SIZE];
    RunInfo &extraInfo2 = extraInfo[(loop + 2) % SFA_PRELOAD_TASK_CACHE_SIZE];
    RunInfo &extraInfo1 = extraInfo[(loop + 1) % SFA_PRELOAD_TASK_CACHE_SIZE];

    CalcParams(loop, s2Start, s2LoopIdx, extraInfo0);
    CalcSinnerTopKBegin(extraInfo0, curTopKIdx, curOffsetInSparseBlock);

    if ASCEND_IS_AIV {
        WaitFlag<AscendC::HardEvent::V_MTE2>(SFAVectorService<SFAT>::SYNC_MERGE_ALIAS_FLAG);
    }
    if (extraInfo0.isValid) {
        if ASCEND_IS_AIC {
            if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
                CrossCoreWaitFlag(constInfo.syncV0C1);
            }
            ComputeMm1(extraInfo0);
        } else {
            if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
                CrossCoreWaitFlag(3);
                vectorService.MergeKv(extraInfo0);
                CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV0C1);
            }
        }
    }
    if (extraInfo2.isValid) {
        if ASCEND_IS_AIV {
            vectorService.ProcessVec1L(extraInfo2);
        }
        if ASCEND_IS_AIC {
            ComputeMm2(extraInfo2);
            if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
                CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE2>(3);
            }
        }
    }
    if (extraInfo1.isValid) {
        if ASCEND_IS_AIV {
            vectorService.ProcessVec2L(extraInfo1);
        }
        extraInfo1.isValid = false;
    }
    if ASCEND_IS_AIV {
        SetFlag<AscendC::HardEvent::V_MTE2>(SFAVectorService<SFAT>::SYNC_MERGE_ALIAS_FLAG);
    }
}

template <typename SFAT>
__aicore__ inline uint64_t
AsuMissPackSfaMla<SFAT>::GetBalanceActualSeqLengths(uint32_t slot, uint32_t bIdx)
{
    if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
        if (bIdx > 0) {
            return MetaAt(slot, bIdx) - MetaAt(slot, bIdx - 1U);
        } else if (bIdx == 0) {
            return MetaAt(slot, 0U);
        } else {
            return 0;
        }
    } else {
        if (constInfo.actualLenDimsQ == 0) {
            return constInfo.qSeqSize;
        } else if (constInfo.actualLenDimsQ == 1) {
            return MetaAt(slot, 0U);
        } else {
            return MetaAt(slot, bIdx);
        }
    }
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::GetAxisStartIdx(uint32_t bN2EndPrev,
                                                                                      uint32_t s1GEndPrev,
                                                                                      uint32_t s2EndPrev)
{
    uint32_t bEndPrev = bN2EndPrev / kvHeadNum;
    uint32_t actualSeqQPrev = GetBalanceActualSeqLengths(0U, bEndPrev);
    uint32_t s1GPrevBaseNum = (actualSeqQPrev * constInfo.gSize + constInfo.mBaseSize - 1) / constInfo.mBaseSize;
    constInfo.bN2Start = bN2EndPrev;
    constInfo.gS1Start = s1GEndPrev;

    constInfo.s2Start = 0;
    if (s1GEndPrev >= s1GPrevBaseNum - 1) {
        constInfo.gS1Start = 0;
        constInfo.bN2Start++;
    } else {
        constInfo.gS1Start++;
    }
}

template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::CalcSinnerTopKBegin(RunInfo &info, uint32_t &curTopKIdx, uint64_t &curOffsetInSparseBlock)

{
    (void)info;
    (void)curTopKIdx;
    (void)curOffsetInSparseBlock;
    return;
}

#endif
