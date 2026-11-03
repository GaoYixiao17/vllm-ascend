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

    // ── phaseC 总开关：唯一真源在 asu_miss_pack_sfa_common.h 的 ASU_ENABLE_PHASE_C
    //    （host 侧 op_host/sfa_offload_opt_tiling.cpp 的 kEnablePhaseC 必须同值）。
    // false ⇒ nSeg 恒 1，Process() 里 lse 预清零 / SyncAll<false> / pipe->Reset /
    //         InitPhaseCBuffers / AsuPhaseCMerge 全部**编译期消失**，
    //         Process() 与 fused_lookup_kvgather_sfa 的 phaseB（:751-769）逐行同形。
    static constexpr bool kEnablePhaseC = ASU_ENABLE_PHASE_C;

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
    // phaseC 诊断开关的成员化（ProcessBalance 里也要看，不能只做 Process 的局部量）
    bool pcSkipZero_ = false;   // ASU_PC_SKIP=10：跳过"空段就地补零"（反证用，正常不该开）
    bool pcLegacy_   = false;   // ASU_PC_SKIP=11：走 P2 之前的旧路径（整片 AsuZeroLse + 屏障①）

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
    // s2 段边界的**唯一真源**（主循环与 route 窗口共用，禁止各写一份）
    __aicore__ inline void CalcS2SegRange(uint32_t s2SplitNum, uint32_t &s2Beg, uint32_t &s2End) const;
    // 由当前 curActualSeqLen 派生本核 route 窗口，并注入 vectorService（单位 = topk 项）
    __aicore__ inline void AsuUpdateRouteWin();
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

// ── s2 段边界：**唯一真源** ────────────────────────────────────────────────────────
// 主循环（ProcessBalance）与 route 窗口（AsuUpdateRouteWin）都必须调它。
// 两份公式各写一遍的后果：窗口与实算区间错位，而 asuSlotRowUb_ 没有 GM 回退 ⇒ 静默数值错。
// 语义（与 FUSED :828-831 逐字等价）：kEnablePhaseC=false 时退化为整段 [s2Start, s2SplitNum)。
template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::CalcS2SegRange(uint32_t s2SplitNum,
                                                              uint32_t &s2Beg, uint32_t &s2End) const
{
    s2Beg = static_cast<uint32_t>(constInfo.s2Start);
    s2End = s2SplitNum;
    if constexpr (kEnablePhaseC) {
        const uint32_t nSegC = constInfo.splitKVNum;
        if (nSegC > 1U) {
            // 切 nSeg 核 ⇒ 每核 perSeg 个 s2 窗：切 4 核各 1 窗、切 2 核各 2 窗、不切 4 窗。
            const uint32_t perSeg = (s2End + nSegC - 1U) / nSegC;
            s2Beg = static_cast<uint32_t>(constInfo.segId) * perSeg;
            s2End = s2Beg + perSeg;
            if (s2End > s2SplitNum) {
                s2End = s2SplitNum;
            }
            if (s2Beg >= s2End) {       // 本段无工作（topk 段数 < nSeg）
                s2Beg = 0U;
                s2End = 0U;
            }
        }
    }
}

// ── 派生并注入本核 route 窗口（单位 = topk 项）──────────────────────────────────────
// 窗口 = [s2Beg, s2End) 这 perSeg 个 s2 块 ⇒ topk 项口径 = s2Beg*s2BaseSize（sbs 恒 1）。
// ★ 必须用**本 token** 的 curActualSeqLen：调用点若在 GetSparseActualSeqLen 之前，
//   拿到的是上一个 token 的残值 ⇒ 窗口与实算区间错位（MergeKv 的 O(1) 防呆会 Trap）。
template <typename SFAT>
__aicore__ inline void AsuMissPackSfaMla<SFAT>::AsuUpdateRouteWin()
{
    // ★ nSeg=1（不切核）时窗口恒为**整行**：winBase_=0、winLen_=2048，成员初值即正确，
    //   不需要按 token 重算。早退省掉每 token 一次 CalcS2SegRange + 2 次乘除，
    //   也让 preload 的 UB 偏移与长度走常量（与窗口化之前的代码形态一致）。
    //   splitKVNum 在一个 kernel 实例内由 tiling 决定、恒定不变 ⇒ 这个判断不会"半路改变"。
    if (constInfo.splitKVNum <= 1U) {
        return;
    }
    const uint32_t s2SplitNum =
        static_cast<uint32_t>((tempLoopInfo.curActualSeqLen + constInfo.s2BaseSize - 1) /
                              constInfo.s2BaseSize);
    uint32_t s2Beg = 0U;
    uint32_t s2End = 0U;
    CalcS2SegRange(s2SplitNum, s2Beg, s2End);
    const int64_t sbs = (constInfo.sparseBlockSize > 0) ? constInfo.sparseBlockSize : 1;
    vectorService.AsuSetRouteWin(static_cast<int64_t>(s2Beg) * constInfo.s2BaseSize / sbs,
                                 static_cast<int64_t>(s2End - s2Beg) * constInfo.s2BaseSize / sbs);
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

    InitTilingData();
    InitActualSeqLen(actualSeqLengthsQ, actualSeqLengths);

    InitCalcParamsEach();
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
    if (pipe != nullptr) {
        InitBuffers();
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
                // 与 FUSED（:569-571）一致：前推后**不回退** —— 切不到任务的多余核
                // bN2Start 越过 bN2End，L1 循环 0 次，什么都不做。
                // （曾为修「B>=32 时部分 token 保持初值」加过 rollback 让多余核重做最后一行；
                //   关掉 phaseC、nSeg=1 后该问题不再存在，且 rollback 会让多余核重复写同一 token，
                //   属于偏离 FUSED 的额外工作，故删除。）
                if (currCoreIdx != 0U) {
                    GetAxisStartIdx(constInfo.bN2Start, constInfo.gS1Start, 0);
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
#if (ASU_KVQ_DBG == 4)
    // 诊断档 4：两核在进入计算前直接返回。用于判定「Trap 是否在 Init / InitBuffers 之前或之中」，
    // 同时验证 workspace 阶段标记通道是否可用（正常应看到 1/2/3/20，且不 Trap）。
    return;
#endif
    // ── kEnablePhaseC=false 时，本函数与 FUSED（asu_miss_pack_sfa_kernel_mla.h:751-769）逐行同形：
    //      if (aiCoreIdx < usedCoreNum) { AllocEventID → ProcessBalance → FreeEventID }
    //    phaseC 的三段（FD lse 预清零 / Mix 全核 SyncAll<false> / Reset+合并）被编译期裁掉，
    //    指令流里一条都不剩。
    if (aiCoreIdx < usedCoreNum) {
        if ASCEND_IS_AIV {
            vectorService.AllocEventID();
            vectorService.InitSoftmaxDefaultBuffer();
        } else {
            matmulService.AllocEventID();
        }
    }

    // phaseC 分级跳过（诊断用，host 由 ASU_PC_SKIP 写 offDstPad1）：
    //   0  = 正常（默认，P2 之后：无整片预清零、无屏障①，只有屏障②）
    //   1  = 只跳 merge 本体          ⇒ Δ(0→1) = merge 本体
    //   2  = 跳整个 phaseC 段         ⇒ 只剩 E1（切分但无 phaseC）
    //   10 = 跳"空段就地补零"（P2-a/P2-b）—— 反证用：若与 0 档结果相同，说明补零没生效
    //   11 = 走 P2 之前的旧路径（整片 AsuZeroLse + 屏障①）—— 同 binary 做 P2 位精确 A/B
    //   3/4 已废弃（映射为 2）、5/6/7 已废弃（映射为 0），保留映射只是为了让旧脚本不崩。
    // ⚠ 1/2 档 attention_out 不是合并结果 ⇒ 数值无效，只能看时间。
    //   所有核读同一个 tiling 值 ⇒ 屏障配对天然一致，不会出现半数核到齐的死锁。
    // 说明：屏障③（"防 AIC 在 AIV 之前退出"）经 `ASU_PC_SKIP=5` 实测可删 ——
    //   连跑验证 md5 与保留时逐字节相同（47411d15…），且省 3.3 µs，故已从默认路径移除。
    const uint64_t pcRaw = 0ULL;  // offDstPad1 carries runtime storage geometry.
    uint64_t pcSkip = pcRaw;
    if (pcRaw == 3ULL || pcRaw == 4ULL) { pcSkip = 2ULL; }                    // 废弃档 → 全跳
    if (pcRaw == 5ULL || pcRaw == 6ULL || pcRaw == 7ULL) { pcSkip = 0ULL; }   // 废弃档 → 正常
    const bool pcSkipAll  = (pcSkip == 2ULL);
    const bool pcSkipMrge = (pcSkip == 1ULL);
    const bool pcSkipZero = (pcRaw == 10ULL);     // 跳就地补零（反证）
    const bool pcLegacy   = (pcRaw == 11ULL);     // 旧路径（P2 之前）
    pcSkipZero_ = pcSkipZero;
    pcLegacy_   = pcLegacy;

    if constexpr (kEnablePhaseC) {
        // ── 旧路径（仅 ASU_PC_SKIP=11 的 A/B 用）：整片预清零 + 全片屏障① ──────────
        //    P2 之前每个 run 都在这里清零 `nSeg*fdRowsTotal` 个 float（B=1 时 8 KB），
        //    并付一次全片屏障。它存在的唯一理由是"空段（topk 段数 < nSeg）没有核会写 lse"，
        //    而清零按 **core 序号** 切片、与写侧的 (seg, token) 分工互为转置 ⇒ 必须全片可见。
        //    P2 改成"空段由该段自己的核就地补零"（P2-a / P2-b），与写侧同核同址，
        //    于是这次清零与屏障都可以去掉。生产配置 KV ≥ 64K、topk=2048 ⇒ s2SplitNum=4=nSeg
        //    ⇒ 本来就没有空段，两个新分支在热路径上都不执行。
        if (pcLegacy && !pcSkipAll && constInfo.splitKVNum > 1U) {
            if ASCEND_IS_AIV {
                if (aiCoreIdx < usedCoreNum && GetSubBlockIdx() == 0U) {
                    vectorService.AsuZeroLse(aiCoreIdx, usedCoreNum, 3U);   // 3 = sum 与 max 两块都清
                }
                SyncAll<true>();
            }
        }
    }

    if (aiCoreIdx < usedCoreNum) {
        ProcessBalance();

        if ASCEND_IS_AIV {
            vectorService.FreeEventID();
        } else {
            matmulService.FreeEventID();
        }
    }

    if constexpr (kEnablePhaseC) {
        // ── phase 切换 + phaseC：**照抄 A5 的编排**（AIC 不进 phaseC、只留 1 次 AIV 屏障）
        //    A5（arch35/sparse_flash_attention_kernel_mla.h:533-539）：
        //        if (S2SplitNum > 1) { if ASCEND_IS_AIV { PipeBarrier<PIPE_ALL>;
        //                                                 SyncAll<true>(); Merge; } }
        //    即 AIC 完全不参与 phaseC 的屏障，主循环结束后直接退出。
        //    A3 原来用 3 次 SyncAll<false>（Mix 三段握手，AIC 必须到场），实测框架开销
        //    16.6 µs（B=1 总时长 81.7 µs 的 20%），其中 3 次握手占 10~14 µs。
        //    SyncAll<true> 在 A3 Mix kernel 已有生产用例：
        //      fused_lightning_indexer_lookup_kv_gather_sfa.cpp:129、asu_fused4_chain.cpp:148。
        // ★ 硬约束：SyncAll 绝不能进 `aiCoreIdx < usedCoreNum` 守卫 —— nSeg=4 时有 8 个 cluster
        //   空转，它们也必须到屏障，否则死锁。
        if (!pcSkipAll && constInfo.splitKVNum > 1U) {
            // ── 屏障②：所有 AIV 的 partial（accum/lse）都写完，phaseC 才能读。
            //    AIC 的 mm2 结果早已被 syncC2V1/syncV1C2 逐轮消费干净（AIC 每轮都
            //    CrossCoreWaitFlag 自节流），它无事可等 ⇒ 不参与。
            if ASCEND_IS_AIV {
                PipeBarrier<PIPE_ALL>();
                SyncAll<true>();
            }
            if (pipe != nullptr) {
                // ★ 保持 AIV 守卫**之外**：Reset 是纯标量游标归位（主 phase 的 buffer 还池），
                //   AIC 侧不 Reset 无副作用（它此后不再分配），且省不出时间；动了只增风险
                //   （A3 上"同 kernel 两个 TPipe 必 507057"）。
                pipe->Reset();
            }
            if ASCEND_IS_AIV {
                vectorService.InitPhaseCBuffers(pipe);   // Reset 之后重新 InitBuffer（专用 4 块）
                // ★ 这里**不再** Alloc/FreeEventID：phaseC 用的是字面量 id（0~6），
                //   而 AllocEventID() arm 的是主 phase 的 V_MTE2{2..6}/MTE3_V{4,5}，
                //   留着既无用、又会把 phaseC 的 id 与"已 arm 未 wait"的 flag 撞在一起。
                // 【P1】merge 宽度 ×2：两个 subblock 都参与（aivIdx = 2*cluster + sub）。
                if (!pcSkipMrge && GetBlockIdx() < 2U * usedCoreNum) {
                    vectorService.AsuPhaseCMerge(GetBlockIdx(), 2U * usedCoreNum);
                }
                // ★ 屏障③（原"防 AIC 在 AIV 之前退出"）已删除：
                //   `ASU_PC_SKIP=5` 实测过"去掉它 + md5 与保留时逐字节相同"，且省 3.3 µs。
                //   A5 也是让 AIC 直接退出（arch35/sparse_flash_attention_kernel_mla.h:533-539），
                //   A3 的 asu_fused4_chain.cpp:221 同样没有任何收尾屏障。
            }
        }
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
        // ★ 与 FUSED（asu_miss_pack_sfa_kernel_mla.h:801-814）逐行一致：
        //   预取在 **bIdx 循环内、gS1 循环之前**，每个 token 行一次。
        //   FUSED 传 (bIdx, rowAnchor)：rowAnchor 是「大数组元素偏移」，用来把全局 topk 下标折算成
        //   行内 2048 项的下标；我方 membership 是「每 token 行 2048 项」，直接给行号 tokenRow 即可
        //   —— 语义等价（tokenRow 的算式与 MergeKv 内逐字相同）。
        //   decode 下 actS1Size==1 ⇒ gS1 恒 1 轮，故 gS1Start 处的 tokenRow 就是本 bIdx 的唯一行。
        {
            int64_t tokenRow0 = 0;
            if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
                const int64_t prefixQ = (tempLoopInfo.bIdx <= 0) ? 0 :
                    static_cast<int64_t>(MetaAt(0U, tempLoopInfo.bIdx - 1U));
                tokenRow0 = (prefixQ + static_cast<int64_t>(constInfo.gS1Start) *
                                       static_cast<int64_t>(constInfo.mBaseSize) /
                                       static_cast<int64_t>(constInfo.gSize)) *
                                static_cast<int64_t>(constInfo.kvHeadNum) +
                            static_cast<int64_t>(tempLoopInfo.n2Idx);
            } else {
                tokenRow0 = static_cast<int64_t>(tempLoopInfo.bIdx) *
                                static_cast<int64_t>(constInfo.qSeqSize) +
                            static_cast<int64_t>(constInfo.gS1Start) *
                                static_cast<int64_t>(constInfo.mBaseSize) /
                                static_cast<int64_t>(constInfo.gSize);
            }
            if ASCEND_IS_AIV {
                // ★ 窗口只在**真切核**（splitKVNum>1）时才需要按 token 重算：nSeg=1 时窗恒为
                //   整行，`AsuUpdateRouteWin` 内部也早退，这里的 GetSparseActualSeqLen 对它是纯重复
                //   —— 下面 gS1 首轮还会用同样参数再调一次（幂等，只写 curActualSeqLen、不读 GM）。
                //   窗口化之前没有这两行，这里按 splitKVNum 门控，让 nSeg=1 回到原形态。
                if (constInfo.splitKVNum > 1U) {
                    GetSparseActualSeqLen(tempLoopInfo.bIdx, constInfo.gS1Start, tempLoopInfo.n2Idx);
                    AsuUpdateRouteWin();
                }
                vectorService.AsuPreloadSlotMissRow(tokenRow0);
            }
        }
        int gS1SplitNum = (tempLoopInfo.actS1Size * constInfo.gSize + constInfo.mBaseSize - 1) / constInfo.mBaseSize;
        gS1LoopEnd = (bN2LoopIdx == constInfo.bN2End) ? constInfo.gS1End : gS1SplitNum - 1;
        for (uint32_t gS1LoopIdx = constInfo.gS1Start; gS1LoopIdx <= gS1LoopEnd; gS1LoopIdx++) {
            tempLoopInfo.gS1Idx = gS1LoopIdx * constInfo.mBaseSize;
            GetSparseActualSeqLen(tempLoopInfo.bIdx, gS1LoopIdx, tempLoopInfo.n2Idx);
            // Empty rows have no reduction to accumulate. Avoid repeatedly feeding
            // an all-masked row through the unsplit online-softmax update path.
            if (constInfo.splitKVNum <= 1U) {
                const int64_t prefix = tempLoopInfo.bIdx == 0U ? 0 : MetaAt(0U, tempLoopInfo.bIdx - 1U);
                const int64_t tokenRow = prefix + tempLoopInfo.gS1Idx / constInfo.gSize;
                GlobalTensor<int32_t> positions;
                positions.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tokPosPtr_));
                bool empty = true;
                const uint32_t count = constInfo.sparseBlockCount;
                for (uint32_t k = 0U; k < count; ++k) {
                    if (positions.GetValue(tokenRow * count + k) >= 0) { empty = false; break; }
                }
                if (empty) {
                    tempLoopInfo.curActualSeqLen = 0;
                    if ASCEND_IS_AIV {
                        RunInfo commitInfo {};
                        commitInfo.s2Idx = 0;
                        commitInfo.gS1Idx = tempLoopInfo.gS1Idx;
                        vectorService.AsuCommitCurrentKv(commitInfo, tokenRow);
                    }
                }
            }
            UpdateInnerLoopCond();

            // actS1Size>1 时一个 bIdx 内含多个 gS1，各自对应**不同的 token 行**，必须在换行时重新预取。
            // decode（actS1Size==1）恒 1 轮 ⇒ 条件恒 false，整段不执行、零开销，与 FUSED 指令序列相同。
            if (gS1LoopIdx != constInfo.gS1Start) {
                int64_t tokenRowG = 0;
                if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
                    const int64_t prefixQ = (tempLoopInfo.bIdx <= 0) ? 0 :
                        static_cast<int64_t>(MetaAt(0U, tempLoopInfo.bIdx - 1U));
                    tokenRowG = (prefixQ + static_cast<int64_t>(tempLoopInfo.gS1Idx) /
                                           static_cast<int64_t>(constInfo.gSize)) *
                                    static_cast<int64_t>(constInfo.kvHeadNum) +
                                static_cast<int64_t>(tempLoopInfo.n2Idx);
                } else {
                    tokenRowG = static_cast<int64_t>(tempLoopInfo.bIdx) *
                                    static_cast<int64_t>(constInfo.qSeqSize) +
                                static_cast<int64_t>(tempLoopInfo.gS1Idx) /
                                    static_cast<int64_t>(constInfo.gSize);
                }
                if ASCEND_IS_AIV {
                    // 换 token 行 ⇒ 窗口必须跟着换（curActualSeqLen 已在上面 :998 刷新）。
                    AsuUpdateRouteWin();
                    vectorService.AsuPreloadSlotMissRow(tokenRowG);
                }
            }

            if (tempLoopInfo.curActSeqLenIsZero) {
                DealActSeqLenIsZero(tempLoopInfo.bIdx, gS1LoopIdx, tempLoopInfo.n2Idx);
            }
            int s2SplitNum =
                (tempLoopInfo.curActualSeqLen + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
            bool isEnd = (bN2LoopIdx == constInfo.bN2End) && (gS1LoopIdx == constInfo.gS1End);
            // ── s2 段边界：调唯一真源 CalcS2SegRange（route 窗口早已用它算好，两处必须同源）。
            //    kEnablePhaseC=false 时它编译期退化为 [s2Start, s2SplitNum)，与 FUSED 逐字等价。
            uint32_t s2Beg = 0U;
            uint32_t s2End = 0U;
            CalcS2SegRange(static_cast<uint32_t>(s2SplitNum), s2Beg, s2End);
            if constexpr (kEnablePhaseC) {
                if (constInfo.splitKVNum > 1U) {
                    tempLoopInfo.tndIsS2SplitCore = true;
                    tempLoopInfo.tndCoreStartKVSplitPos = static_cast<uint32_t>(constInfo.segId);
                } else {
                    tempLoopInfo.tndIsS2SplitCore = false;
                }
                // ── P2-a：本 s2 段为空 ⇒ 这一段**没有任何核会写 lse**，由它自己的核就地补零 ──
                //   替代原来的"Run 开头整片 AsuZeroLse + 全片屏障①"。
                // ★ 只有空段才能这样整块补零：段非空时，同 cluster 的两个 AIV subblock 写的是
                //   同一 gS1 块的不同 M 半步（ProcessVec1L:1859-1869），subblock0 整块补零会
                //   抹掉 subblock1 已写好的真值，且此时已无屏障 ⇒ 随机错。
                // ★ rows 必须用 actMBaseSize 同式（= min(mBaseSize, actS1Size*gSize - gS1Idx)），
                //   直接用 mBaseSize 会在尾部块写穿到下一个 seg 区（那是别的核的地盘）。
                // 生产配置 KV ≥ 64K / topk=2048 ⇒ s2SplitNum=4=nSeg ⇒ 恒不进本分支。
                if (!pcSkipZero_ && constInfo.splitKVNum > 1U && s2Beg >= s2End) {
                    if ASCEND_IS_AIV {
                        if (GetSubBlockIdx() == 0U) {
                            const uint64_t remain = static_cast<uint64_t>(tempLoopInfo.actS1Size) *
                                                        constInfo.gSize -
                                                    static_cast<uint64_t>(tempLoopInfo.gS1Idx);
                            if (remain > 0ULL) {
                                const uint32_t rows = static_cast<uint32_t>(
                                    (remain < constInfo.mBaseSize) ? remain : constInfo.mBaseSize);
                                vectorService.AsuZeroLseRows(tempLoopInfo.gS1Idx, rows);
                            }
                        }
                    }
                }
            }
            tempLoopInfo.s2LoopTimes = s2End;
            if constexpr (!kEnablePhaseC) {
                tempLoopInfo.tndIsS2SplitCore =
                    ((constInfo.s2Start == 0) && (tempLoopInfo.s2LoopTimes == s2SplitNum)) ? false : true;
                tempLoopInfo.tndCoreStartKVSplitPos =
                    globalLoopStart ? constInfo.coreStartKVSplitPos : 0;
            }
            // drain：与 FUSED 一致，只在本核最后一个 token 的最后一次 gS1 上多跑 2 拍排空流水
            // （vec1/vec2 落后 vec0 两拍；gloop 跨 bIdx 连续累加，中间的 bIdx 切换无需排空 ——
            //   vec1/vec2 消费的是 vec0 已搬进 UB 的 KV，不再读 slotRowUb_，故预取换行是安全的。
            //   实测：改回 isEnd?2:0 后 B=25/32（每核多 token）hit0.9 仍 PASS，dmax 4.8e-05。）
            uint32_t extraLoop = isEnd ? 2 : 0;

            uint32_t curTopKIdx = 0;
            uint64_t curOffsetInSparseBlock = 0;
            for (uint32_t s2LoopIdx = s2Beg; s2LoopIdx < (s2End + extraLoop); s2LoopIdx++) {
                PreloadPipeline(gloop, s2Beg, s2LoopIdx, extraInfo, curTopKIdx, curOffsetInSparseBlock);
                ++gloop;
            }
            globalLoopStart = false;
            constInfo.s2Start = 0;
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
        // 【P4 · 2026-11-02】合并区别名夹子仅 fp16 需要：它保护 inputBuff1 的
        // 「合并环(MTE2 写) × mm1/mm2 ping-pong(MTE2 写、V 读)」跨 loop 顺序。
        // int8（kvQuant）的合并环/环槽全部由 **V 写**（反量化）—— 与 mm-res 同为
        // V 消费、同 pipe 程序序；staging 虽是 MTE2 写，但其 V(MTE2_V)/MTE3(M3M2)
        // 归还信号在流水内自洽（见 KVQ 三阶段），不依赖本夹子。
        // ⚠ 依赖 B 版布局：staging[0..2] 落 nope 面 [16,384, 32,256)，与 mm 半区
        //   的别名关系同 fp16 环槽一致（原实现即如此），摘夹子后由 KVQ 流水自身的
        //   信号保证顺序。九档+B6/B7 门禁验证。
        if (!SFAT::kvQuant || constInfo.splitKVNum <= 1U) {
            WaitFlag<AscendC::HardEvent::V_MTE2>(SFAVectorService<SFAT>::SYNC_MERGE_ALIAS_FLAG);
        }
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
        // 【P4】同上：int8 摘除（V_MTE2 id=6 的 Set/Wait 必须成对出现，两侧同门控）
        if (!SFAT::kvQuant || constInfo.splitKVNum <= 1U) {
            SetFlag<AscendC::HardEvent::V_MTE2>(SFAVectorService<SFAT>::SYNC_MERGE_ALIAS_FLAG);
        }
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
