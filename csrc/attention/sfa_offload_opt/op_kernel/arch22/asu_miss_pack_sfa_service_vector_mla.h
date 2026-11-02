#ifndef asu_miss_pack_sfa_SERVICE_VECTOR_MLA_H
#define asu_miss_pack_sfa_SERVICE_VECTOR_MLA_H

#define ASU_FIX_ATOMIC_BARRIER 0

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../asu_miss_pack_sfa_common.h"
#include "asu_miss_pack_sfa_phase_c.h"

// 【临时·bring-up 诊断】arch22 INT8 反量化分段开关，由 op_host/CMakeLists.txt 用
// -DASU_KVQ_DBG=N 注入（宿主环境变量 ASU_A3_KVQ_DBG）。定位 Trap 用，默认 0 = 生产全量：
//   0 = 全量（staging + nope 反量化 + rope 搬运）
//   1 = 不做 rope 段搬运
//   2 = 只搬 staging，完全不反量化（V 不参与）
//   3 = 完全跳过 KVQ（执行流回到原始 fp16 路径）
// 定位结束后删除本段与三处 #if。
#ifndef ASU_KVQ_DBG
#define ASU_KVQ_DBG 0   // 0 = 生产全量（int8 反量化必须执行）
#endif

using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

template <typename SFAT> class SFAVectorService {
public:
    using T = float;
    using KV_T = typename SFAT::kvType;
    using KVIN_T = typename SFAT::kvInType;   // 外部 packed KV 行元素类型：量化档 = int8_t(1B)
    using OUT_T = typename SFAT::outputType;
    using UPDATE_T = T;
    using MM1_OUT_T = float;
    using MM2_OUT_T = float;
    // 量化档（A3 INT8）。false 时下面所有 KVQ 分支都 constexpr 掉，非量化路径逐字节不变。
    static constexpr bool KVQ = SFAT::kvQuant;
    static constexpr uint64_t SYNC_MERGE_ALIAS_FLAG = 6;

    __aicore__ inline SFAVectorService(){};
    __aicore__ inline void ProcessVec1L(const RunInfo &info);
    __aicore__ inline void ProcessVec2L(const RunInfo &info);
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void InitParams(const struct ConstInfo &constInfo,
                                      const AsuB1TilingView *__restrict tilingData);
    __aicore__ inline void InitMm2ResInt32GmGlobalTensor(GlobalTensor<int32_t> mm2ResInt32Gm);

    __aicore__ inline void InitVec0GlobalTensor(const GlobalTensor<int32_t> &kvValidSizeGm,
                                                const GlobalTensor<KV_T> &kvMergeGm,
                                                const GlobalTensor<KV_T> &keyRopeGm,
                                                const GlobalTensor<KVIN_T> &keyGm);
    __aicore__ inline void InitVec1GlobalTensor(GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<KV_T> vec1ResGm,
                                                GlobalTensor<int32_t> actualSeqLengthsQGm,
                                                GlobalTensor<int32_t> actualSeqLengthsKVGm, GlobalTensor<T> lseMaxFdGm,
                                                GlobalTensor<T> lseSumFdGm, GlobalTensor<int32_t> topKGm,
                                                GlobalTensor<T> softmaxMaxGm, GlobalTensor<T> softmaxSumGm);
    __aicore__ inline void InitVec2GlobalTensor(GlobalTensor<T> accumOutGm, GlobalTensor<UPDATE_T> vec2ResGm,
                                                GlobalTensor<MM2_OUT_T> mm2ResGm, GlobalTensor<OUT_T> attentionOutGm);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void InitSoftmaxDefaultBuffer();
    // ── offload 路由注入（与 arch35/A5 完全同构，见 arch35 同名函数）───────────────
    // A3 上「phaseA 的 lookup 路径」已彻底删除：membership / offload_query /
    // host_block_table 一律按 **token 行** 索引，行内 route 区 = [ctrlOff-2048, ctrlOff)。
    __aicore__ inline void AsuSetSource(__gm__ uint8_t *srcKey, __gm__ uint8_t *srcRope,
                                        __gm__ uint8_t *srcBt, __gm__ uint8_t *tokPos,
                                        int64_t srcTblW)
    {
        asuSrcKeyGm_.SetGlobalBuffer((__gm__ KVIN_T *)srcKey);
        (void)srcRope;   // 量化档 rope 已在 656B 行内，不再单独寻址（与 arch35 同）
        asuSrcBtGm_.SetGlobalBuffer((__gm__ int32_t *)srcBt);
        asuTokPosGm_.SetGlobalBuffer((__gm__ int32_t *)tokPos);
        asuSrcTblW_ = srcTblW;
    }
    __aicore__ inline void AsuSetOffloadRoute(int64_t memberStride, int64_t ctrlOff, int64_t segLen)
    {
        asuMemberStride_ = memberStride;
        asuCtrlOff_      = ctrlOff;
        asuSegLen_       = segLen;
        asuRouteOn_      = (memberStride > 0 && ctrlOff >= 2048 && segLen > 0 && segLen <= 32766);
    }
    __aicore__ inline void AsuSetHostKv(int64_t hostKvAddr, int64_t hostBlocks, int64_t tblCols,
                                        int64_t blockSz, int64_t rows, bool primary)
    {
        asuHostBlocks_  = hostBlocks;
        asuHostCols_    = tblCols;
        asuHostBs_      = blockSz;
        asuHostRows_    = rows;
        asuHostPrimary_ = primary;
        asuHostOn_ = (hostKvAddr != 0 && hostBlocks > 0 && tblCols > 0 && blockSz > 0 && rows > 0);
        if (asuHostOn_) {
            asuHostKvGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ int8_t *>(static_cast<uintptr_t>(hostKvAddr)));
        }
    }
    __aicore__ inline void AsuSetMembership(__gm__ uint8_t *membership)
    {
        asuSlotOutGm_.SetGlobalBuffer((__gm__ int16_t *)membership);
    }

    // 预取 token 行：membership 的 route 区（2048 项 int16）+ offload_query（2048 项 int32）。
    // tokenRow = 全局 token 行号（TND 下 = prefixQ + s1InBatch）。
    __aicore__ inline void AsuCommitCurrentKv(const RunInfo &info, int64_t row)
    {
        if constexpr (!KVQ) { return; }
        if (!asuHostOn_ || GetSubBlockIdx() != 0 || info.s2Idx != 0 ||
            info.gS1Idx % constInfo.gSize != 0) { return; }
        const int64_t control = row * asuMemberStride_ + asuCtrlOff_;
        if (asuSlotOutGm_.GetValue(control + 15) != ASU_HOST_KV_MARKER ||
            asuSlotOutGm_.GetValue(control + 13) == 0) { return; }
        const uint32_t token = static_cast<uint16_t>(asuSlotOutGm_.GetValue(control + 11)) |
            (static_cast<uint32_t>(static_cast<uint16_t>(asuSlotOutGm_.GetValue(control + 12))) << 16U);
        const int64_t pageSize = constInfo.kvCacheBlockSize;
        const int64_t slot = asuSlotOutGm_.GetValue(control + 14);
        if (token / pageSize >= asuHostCols_ || slot < 0 || slot >= hitSegLen_) {
            AscendC::Trap(); return;
        }
        const int64_t page = asuSrcBtGm_.GetValue(row * asuHostCols_ + token / pageSize);
        if (page < 0 || page >= asuHostBlocks_) { AscendC::Trap(); return; }
        DataCopyExtParams copy{1, KVQ_SRC_ROW_BYTES, 0, 0, 0};
        SetFlag<HardEvent::MTE3_MTE2>(2);
        WaitFlag<HardEvent::MTE3_MTE2>(2);
        DataCopyPad(kvqStageUb_, keyGm_[MulInRow(hitSegBase_ + slot)], copy, kvqSrcPadParams_);
        SetFlag<HardEvent::MTE2_MTE3>(2);
        WaitFlag<HardEvent::MTE2_MTE3>(2);
        DataCopyPad(asuHostKvGm_[(page * pageSize + token % pageSize) * KVQ_SRC_ROW_BYTES], kvqStageUb_, copy);
        SetFlag<HardEvent::MTE3_MTE2>(2);
        WaitFlag<HardEvent::MTE3_MTE2>(2);
    }

    __aicore__ inline void AsuPreloadSlotMissRow(int64_t tokenRow)
    {
        const uint64_t rowBase = asuRouteOn_
            ? (static_cast<uint64_t>(tokenRow) * static_cast<uint64_t>(asuMemberStride_) +
               static_cast<uint64_t>(asuCtrlOff_) - 2048U)
            : (static_cast<uint64_t>(tokenRow) * 2048U);
        DataCopy(asuSlotRowUb_, asuSlotOutGm_[rowBase], 2048U);

        asuAuxOn_ = (asuSrcTblW_ != 0);
        if (asuAuxOn_) {
            DataCopy(asuSrcTokRowUb_, asuTokPosGm_[static_cast<uint64_t>(tokenRow) * 2048U], 2048U);
        }
        SetFlag<AscendC::HardEvent::MTE2_S>(5);
        WaitFlag<AscendC::HardEvent::MTE2_S>(5);
        if (asuRouteOn_) {
            AsuEncodeRouteRow();
        }
    }

    // route 区就地三态编码（逐条对齐 arch35 的 AsuEncodeRouteRow）：
    //   e >= 1  → e-1               （已装填，读 dest 池第 e-1 槽）
    //   e == 0  → -segLen-2         （读源，不回写）
    //   e <= -1 → e-1               （读源，回写 dest 池第 -e-1 槽）
    // 与 arch35 的 Maxs/Mins/Mul/Adds 序列数学等价，但只占一块 scratch（UB 预算紧张）。
    __aicore__ inline void AsuEncodeRouteRow()
    {
        const int16_t nSlot = static_cast<int16_t>(-asuSegLen_ - 2);
        LocalTensor<int16_t> scratch = outputBuff2.template Get<int16_t>();   // Vec0 相位独占
        // scratch = 1 - clamp(e,-1,1)^2  （即 e==0 ? 1 : 0）
        Maxs(scratch, asuSlotRowUb_, static_cast<int16_t>(-1), 2048);
        PipeBarrier<PIPE_V>();
        Mins(scratch, scratch, static_cast<int16_t>(1), 2048);
        PipeBarrier<PIPE_V>();
        Mul(scratch, scratch, scratch, 2048);
        PipeBarrier<PIPE_V>();
        Muls(scratch, scratch, static_cast<int16_t>(-1), 2048);
        PipeBarrier<PIPE_V>();
        Adds(scratch, scratch, static_cast<int16_t>(1), 2048);
        PipeBarrier<PIPE_V>();
        // scratch = (e==0) * (-segLen-2)
        Muls(scratch, scratch, nSlot, 2048);
        PipeBarrier<PIPE_V>();
        // out = (e-1) + (e==0)*(-segLen-2)
        Adds(asuSlotRowUb_, asuSlotRowUb_, static_cast<int16_t>(-1), 2048);
        PipeBarrier<PIPE_V>();
        Add(asuSlotRowUb_, asuSlotRowUb_, scratch, 2048);
        PipeBarrier<PIPE_V>();
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void RowDivs(LocalTensor<float> dstUb, LocalTensor<float> src0Ub, LocalTensor<float> src1Ub,
                                   uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void RowMuls(LocalTensor<T> dstUb, LocalTensor<T> src0Ub, LocalTensor<T> src1Ub,
                                   uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);

    // ── 路由解码（逐条对齐 arch35）────────────────────────────────────────────────
    __aicore__ inline int32_t AsuSrcOffsetFromRow(int32_t rowIdx, int64_t tokenRow);
    __aicore__ inline int64_t AsuResolveFromV(int16_t v, int32_t rowIdx, int64_t tokenRow, int32_t &slot);
    __aicore__ inline void AsuResolveS2Pair(int32_t rowIdx0, int64_t tokenRow,
                                            int64_t &ko0, int64_t &ko1,
                                            int32_t &slot0, int32_t &slot1);
    __aicore__ inline int64_t GetkeyOffset(int64_t s2Idx);

    __aicore__ inline void WriteBackMiss(int64_t ubKvOff, int64_t ubRopeOff, int32_t slot, uint32_t bIdx);
    __aicore__ inline void MergeKv(const RunInfo &runInfo);

    __aicore__ inline void CopyInKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                    int64_t ko0, int64_t ko1, int32_t slot0, int32_t slot1);
    __aicore__ inline void CopyOutMrgeResult(int64_t mte2Size, int64_t mte3Size, int64_t s2StartGmOffset,
                                             int64_t mergeMte3Idx, const RunInfo &runInfo);
    __aicore__ inline void SetInfInBlk(const LocalTensor<T> &mmResUb, uint32_t dealRowCount, uint32_t columnCount,
                                       uint64_t startId, uint64_t endId);
    __aicore__ inline void SetMidInf(const LocalTensor<T> &mmResUb, uint32_t dealRowCount, uint32_t columnCount,
                                     uint64_t startId, uint64_t endId);

    __aicore__ inline void CopyInSingleKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                          int64_t keyOffset, int32_t slot, uint32_t bIdx);
    // KVQ：把 staging 里的 rows 行原始 672B 行反量化进 kvMergUb_ 的当前 slot 记录区。
    __aicore__ inline void KvqDequantSlot(int64_t rows, int64_t recBase);
    // phaseC：s2 切核后的多段 partial 合并（内核尾部调用，AIV 侧，subblock0 执行）
    __attribute__((noinline)) __aicore__ void AsuPhaseCMerge(uint32_t aivIdx, uint32_t aivNum);
    // phaseC 专用 buffer 的重新分配（必须在 pipe->Reset() 之后调用；不新开 TPipe）
    __aicore__ inline void InitPhaseCBuffers(TPipe *pipe);
    // FD lse 两块的分片清零（必须复用已有 pipe；sfa_compat::InitOutput 会新开 TPipe，本路径不该用）
    __attribute__((noinline)) __aicore__ void AsuZeroLse(uint32_t aivIdx, uint32_t numCores,
                                                            uint32_t level);
    // FD partial / lse 区：用裸指针显式构造 float 张量，避免 GlobalTensor<T>→<float> 转换带来的寻址歧义
    __aicore__ inline void AsuSetFdBase(__gm__ uint8_t *fdBase, uint32_t accumElems, uint32_t lseElems)
    {
        fdBase_ = fdBase;
        fdAccumElems_ = accumElems;
        fdLseElems_ = lseElems;
    }
    // 直接用 Init 里已经绑好的成员张量的地址（主 loop 已经往这些地址写过，必然有效）
    __aicore__ inline GlobalTensor<float> FdAccumGm() const
    {
        GlobalTensor<float> t;
        t.SetGlobalBuffer(const_cast<__gm__ float *>(
            reinterpret_cast<const __gm__ float *>(accumOutGm.GetPhyAddr())));
        return t;
    }
    __aicore__ inline GlobalTensor<float> FdLseSumGm() const
    {
        GlobalTensor<float> t;
        t.SetGlobalBuffer(const_cast<__gm__ float *>(
            reinterpret_cast<const __gm__ float *>(lseSumFdGm.GetPhyAddr())));
        return t;
    }
    __aicore__ inline GlobalTensor<float> FdLseMaxGm() const
    {
        GlobalTensor<float> t;
        t.SetGlobalBuffer(const_cast<__gm__ float *>(
            reinterpret_cast<const __gm__ float *>(lseMaxFdGm.GetPhyAddr())));
        return t;
    }

    __aicore__ inline void ProcessVec1SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void DealBmm1ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow,
                                                uint32_t dealRowCount, uint32_t columnCount, uint32_t loopId);
    __aicore__ inline void SoftmaxFlashV2Compute(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                 LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb,
                                                 uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
                                                 uint32_t actualColumnCount);
    __aicore__ inline void AmlaVecCompute(const RunInfo &info, const MSplitInfo &mSplitInfo, LocalTensor<T> &mmResUb,
                                          LocalTensor<uint8_t> &softmaxTmpUb, uint32_t startRow, uint32_t dealRowCount,
                                          uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void ElewiseCompute(const RunInfo &info, const LocalTensor<T> &mmResUb, uint32_t dealRowCount,
                                          uint32_t columnCount);
    __aicore__ inline void ProcessAmlaNupdate(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void ComputeLogSumExpAndCopyToGm(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                       LocalTensor<T> &softmaxSumUb, LocalTensor<T> &softmaxMaxUb);
    __aicore__ inline void CopyFALseToGm(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                        LocalTensor<T> &softmaxSumUb, LocalTensor<T> &softmaxMaxUb);
    __aicore__ inline void SetBmm2FirstSInnerBias(const RunInfo &info, const MSplitInfo &mSplitInfo);

    __aicore__ inline void ProcessVec2SingleBuf(const RunInfo &info, const MSplitInfo &mSplitInfo);
    __aicore__ inline void DealBmm2ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow,
                                                uint32_t dealRowCount, uint32_t columnCount,
                                                uint32_t actualColumnCount);
    __aicore__ inline void ProcessVec2Inner(const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t mStartRow,
                                            uint32_t mDealSize);
    __aicore__ inline void Bmm2DataCopyOutTrans(const RunInfo &info, LocalTensor<OUT_T> &attenOutUb, uint32_t wsMStart,
                                                uint32_t dealRowCount, uint32_t columnCount,
                                                uint32_t actualColumnCount);
    __aicore__ inline void Bmm2ResCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                          uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2CastAndCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                              uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2FDDataCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                             uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline uint64_t CalcAccumOffset(uint32_t bN2Idx, uint32_t gS1Idx);
    __aicore__ inline void GetConfusionTransposeTiling(int64_t numR, int64_t numC, const uint32_t stackBufferSize,
                                                       const uint32_t typeSize, ConfusionTransposeTiling &tiling);

    static constexpr uint64_t BYTE_BLOCK = 32UL;
    static constexpr uint32_t REPEAT_BLOCK_BYTE = 256U;
    static constexpr uint32_t FP32_BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(float);
    static constexpr uint32_t FP32_REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(float);
    static constexpr uint32_t REPEATE_STRIDE_UP_BOUND = 256;

private:
    static constexpr bool PAGE_ATTENTION = SFAT::pageAttention;
    static constexpr int TEMPLATE_MODE = SFAT::templateMode;
    static constexpr bool FLASH_DECODE = SFAT::flashDecode;
    static constexpr SFA_LAYOUT LAYOUT_T = SFAT::layout;
    static constexpr SFA_LAYOUT KV_LAYOUT_T = SFAT::kvLayout;

    static constexpr uint64_t MERGE_CACHE_GM_BUF_NUM = 4;

    static constexpr uint32_t MERGE_RING_SLOTS      = 4U;

    static constexpr uint32_t MERGE_SLOT_TOKENS     = 16U;
    static constexpr uint32_t MERGE_REC_KV_ELEMS    = 512U;
    static constexpr uint32_t MERGE_REC_ROPE_ELEMS  = 64U;
    static constexpr uint32_t MERGE_REC_ELEMS       = MERGE_REC_KV_ELEMS + MERGE_REC_ROPE_ELEMS;
    static constexpr uint32_t MERGE_SLOT_REC_ELEMS  = MERGE_SLOT_TOKENS * MERGE_REC_ELEMS;

    static constexpr uint32_t MERGE_UB_KV_GAP_BLK =
        (MERGE_REC_ROPE_ELEMS * sizeof(KV_T)) / 32U;
    static constexpr uint32_t MERGE_UB_ROPE_GAP_BLK =
        (MERGE_REC_KV_ELEMS * sizeof(KV_T)) / 32U;
    static_assert(((MERGE_REC_ELEMS * sizeof(KV_T)) % 64U) == 0U,
                  "interleaved per-token record must stay 64B (cacheline) aligned");
    static_assert((MERGE_REC_KV_ELEMS * sizeof(KV_T)) % 32U == 0U &&
                      (MERGE_REC_ROPE_ELEMS * sizeof(KV_T)) % 32U == 0U,
                  "interleaved sub-records must stay 32B (DMA block) aligned");

    // ── KVQ：arch22 的 INT8 量化 KV（契约与 A5 arch35 / 官方 C8 逐字节一致）──────────
    //   源行(host swap) 656B = nope 512B(int8) + rope 128B(Q_T，不反量化) + scale 16B(4×fp32)
    //   dest 行(我方 KV 池) 672B = 656 + 16B pad（32B 对齐 ⇒ Hit 可用 32B 单位的 DataCopy）
    //   反量化后的记录仍是 MERGE_REC_KV_ELEMS/ROPE_ELEMS 个 2B 元素，故 MERGE_REC_* 不动。
    static constexpr uint32_t KVQ_NOPE_BYTES    = 512U;
    static constexpr uint32_t KVQ_ROPE_BYTES    = 128U;
    static constexpr uint32_t KVQ_SCALE_OFF     = 640U;
    static constexpr uint32_t KVQ_SCALE_BYTES   = 16U;
    static constexpr uint32_t KVQ_SRC_ROW_BYTES = 656U;
    static constexpr uint32_t KVQ_DST_ROW_BYTES = 672U;
    static constexpr uint32_t KVQ_GROUP_ELM     = 128U;   // 每 128 个 nope 元素一组 scale
    static constexpr uint32_t KVQ_STAGE_ROWS    = MERGE_SLOT_TOKENS;
    static constexpr uint32_t KVQ_STAGE_BYTES   = KVQ_STAGE_ROWS * KVQ_DST_ROW_BYTES;
    static_assert(!KVQ || sizeof(KVIN_T) == 1U, "packed KV source row assumes 1-byte element");
    static_assert(!KVQ || KVQ_NOPE_BYTES + KVQ_ROPE_BYTES + KVQ_SCALE_BYTES == KVQ_SRC_ROW_BYTES,
                  "656B source row = 512 nope + 128 rope + 16 scale");
    static_assert(!KVQ || (KVQ_DST_ROW_BYTES % 32U) == 0U, "672B dest row must stay 32B aligned");
    static_assert(!KVQ || KVQ_ROPE_BYTES == MERGE_REC_ROPE_ELEMS * sizeof(KV_T),
                  "rope segment must be 64 x sizeof(KV_T) bytes");

    // ── offload 路由编码（与 arch35 / 友商 C8 同语义）────────────────────────────
    // membership 的每个 int16 e：e>=1 命中且槽号 = e-1；e<=-1 读源并装填到 -e-1；e==0 读源不写回。
    // 编码后（AsuEncodeRouteRow 就地转换）三态：>=0 = dest 槽号；-1 = Skip；<=-2 = 源行偏移。
    static constexpr int32_t  ASU_ENC_NULL        = -1;
    static constexpr int16_t  ASU_HOST_KV_MARKER  = 0x5A57;
    static constexpr int32_t  ASU_HOST_ERR_CTRL   = 9;
    static constexpr uint32_t ASU_ROUTE_ROW_ELM   = 2048U;
    static constexpr uint32_t ASU_HOST_ROW_BYTES  = 656U;

    static constexpr uint64_t SYNC_INPUT_BUF1_FLAG = 2;
    static constexpr uint64_t SYNC_INPUT_BUF1_PONG_FLAG = 3;
    static constexpr uint64_t SYNC_INPUT_BUF2_FLAG = 4;
    static constexpr uint64_t SYNC_INPUT_BUF2_PONG_FLAG = 5;
    static constexpr uint64_t SYNC_OUTPUT_BUF1_FLAG = 4;
    static constexpr uint64_t SYNC_OUTPUT_BUF2_FLAG = 5;
    static constexpr uint64_t SYNC_INPUT_V0BUF_FLAG = 6;
    static_assert(MERGE_RING_SLOTS * MERGE_SLOT_REC_ELEMS * sizeof(KV_T) >=
                      ConstInfo::BUFFER_SIZE_BYTE_32K * 2U,
                  "inputBuff1 must also hold the mm1/mm2 ping-pong (2 x 32K)");
    static constexpr uint32_t INPUT1_BUFFER_OFFSET = ConstInfo::BUFFER_SIZE_BYTE_32K;
    static constexpr uint32_t SOFTMAX_TMP_BUFFER_OFFSET = ConstInfo::BUFFER_SIZE_BYTE_1K;
    static constexpr uint32_t BASE_BLOCK_MAX_ELEMENT_NUM = ConstInfo::BUFFER_SIZE_BYTE_32K / sizeof(T);
    static constexpr uint32_t BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(T);
    static constexpr T FLOAT_E_SCALAR = 8388608;
    static constexpr T LN2 = 0.6931471805599453094172;
    static constexpr T RECIP_OF_LN2 = 1 / LN2;
    static constexpr T SOFTMAX_MIN_NUM = -2e38;

    const AsuB1TilingView *__restrict tilingData;

    uint32_t pingpongFlag = 0U;
    ConstInfo constInfo = {};

    GlobalTensor<int32_t> mm2ResInt32Gm;
    GlobalTensor<MM1_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    __gm__ uint8_t *fdBase_ = nullptr;   // user + fdOff（FD partial/lse 区起点）
    uint32_t fdAccumElems_ = 0U;         // accum 段长度（float 个数）
    uint32_t fdLseElems_ = 0U;           // 每个 seg 的 lse 行数
    GlobalTensor<T> lseSumFdGm;
    GlobalTensor<T> lseMaxFdGm;
    GlobalTensor<T> softmaxMaxGm;
    GlobalTensor<T> softmaxSumGm;

    GlobalTensor<int32_t> actualSeqLengthsQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;

public:
    __aicore__ inline int32_t MetaAt(uint32_t slot, uint32_t i)
    {
        return (slot == 0U) ? actualSeqLengthsQGm.GetValue(i) : actualSeqLengthsKVGm.GetValue(i);
    }

private:
    GlobalTensor<UPDATE_T> vec2ResGm;
    GlobalTensor<MM2_OUT_T> mm2ResGm;
    GlobalTensor<T> accumOutGm;
    GlobalTensor<OUT_T> attentionOutGm;

    GlobalTensor<KV_T> kvMergeGm_;
    GlobalTensor<KV_T> keyRopeGm_;
    GlobalTensor<KVIN_T> keyGm_;          // dest KV 池：量化档按 1B 行（672B/行）寻址
    GlobalTensor<int32_t> topkGm_;
    GlobalTensor<int32_t> kvValidSizeGm_;

    TBuf<TPosition::VECCALC> slotMissBuff_;
    GlobalTensor<int16_t> asuSlotOutGm_;     // membership（每 token 行 stride 宽，route 区 2048 项）
    LocalTensor<int16_t> asuSlotRowUb_;
    LocalTensor<int32_t> asuSlotRow32Ub_;

    // offload 路由：host swap 源池 / host_block_table / offload_query（全部按 token 行索引）
    GlobalTensor<KVIN_T>  asuSrcKeyGm_;      // 656B/行
    GlobalTensor<int32_t> asuSrcBtGm_;       // [tokenRow][asuSrcTblW_]
    GlobalTensor<int32_t> asuTokPosGm_;      // [tokenRow][2048]
    GlobalTensor<int8_t>  asuHostKvGm_;      // Mapped Host pool, including current-KV writeback.
    int64_t asuSrcTblW_      = 0;
    int64_t asuMemberStride_ = 0;
    int64_t asuCtrlOff_      = 0;
    int64_t asuSegLen_       = 0;
    bool    asuRouteOn_      = false;
    int64_t asuHostBlocks_   = 0;
    int64_t asuHostCols_     = 0;
    int64_t asuHostBs_       = 0;
    int64_t asuHostRows_     = 0;
    bool    asuHostOn_       = false;
    bool    asuHostPrimary_  = false;
    bool    asuAuxOn_        = false;

    // ── KVQ 专用：原始行暂存（每 slot 16 行 × 672B = 10,752B）+ 两条搬运参数 ──
    TBuf<> kvqStageBuff_;
    LocalTensor<KVIN_T> kvqStageUb_;
    TBuf<> kvqTmpBuff_;                               // 反量化中间量：512×fp32(2KB) + 512×half(1KB)
    LocalTensor<float> kvqF32Ub_;
    LocalTensor<half> kvqHalfUb_;
    DataCopyParams kvqHitParams_;                     // dest 672B：blockLen = 21（32B 单位）
    DataCopyExtParams kvqSrcParams_;                  // host 656B：blockLen = 656（字节）
    DataCopyPadExtParams<KVIN_T> kvqSrcPadParams_;    // rightPadding = 16

    int64_t asuDstRowBytes_ = 672;
    int64_t asuDstRows_ = 0;
    int64_t hitSegLen_    = 0;
    int64_t hitSegBase_   = 0;

    int64_t  hdI_       = 0;
    int64_t  hdrI_      = 0;
    bool     hdIsPow2_  = false;
    uint32_t hdShift_   = 0U;
    bool     hdrIsPow2_ = false;
    uint32_t hdrShift_  = 0U;
    int64_t  hdRecI_    = 0;
    bool     hdRecIsPow2_ = false;
    uint32_t hdRecShift_  = 0U;

    __aicore__ inline int64_t MulHd(int64_t x) { return hdIsPow2_ ? (x << hdShift_) : (x * hdI_); }
    __aicore__ inline int64_t MulHdr(int64_t x) { return hdrIsPow2_ ? (x << hdrShift_) : (x * hdrI_); }
    __aicore__ inline int64_t MulRec(int64_t x) { return hdRecIsPow2_ ? (x << hdRecShift_) : (x * hdRecI_); }
    // KVQ 下两个全局池的元素是 1B，索引即字节：dest 672B/行、host swap 656B/行。
    __aicore__ inline int64_t MulInRow(int64_t x) { return x * asuDstRowBytes_; }
    __aicore__ inline int64_t MulSrcRow(int64_t x) { return x * static_cast<int64_t>(KVQ_SRC_ROW_BYTES); }

    // offload_query 一行（2048 项 int32）的 UB 副本；host_block_table 直接走 GM 标量读
    // （arch35 的同一回退路径），省下 4KB UB 给别的相位。
    TBuf<> asuSrcAuxBuff_;
    LocalTensor<int32_t> asuSrcTokRowUb_;

    TBuf<> inputBuff1;
    TBuf<> mergeKvBuff_;
    TBuf<> outputBuff1;
    TBuf<> outputBuff2;

    TBuf<> tmpBuff1;
    TBuf<> v0ValidSizeBuff;
    TBuf<> lseZeroBuff_;      // FD lse 预清零的零源（主 phase 内合法，不新开 TPipe）

    // ── phaseC 专用 buffer：pipe->Reset() 之后重新 InitBuffer 的独立一套 ──
    //    照 A3 融合算子（asu_fused4_chain.cpp:150-158 / LI 变体 :99-102）的规范：
    //    SyncAll → Reset → 新 phase 重新 InitBuffer，绝不借用主 phase 已分配的 buffer。
    TBuf<> pcWBuff_;          // 8KB：max nSeg*R | sum nSeg*R | c nSeg*R | mAll R | tmp R
    TBuf<> pcOBuff_;          // 4KB：一段 accum 行（headDim 个 fp32）
    TBuf<> pcAccBuff_;        // 4KB：累加行
    TBuf<> pcOutBuff_;        // 2KB：输出行（headDim 个 OUT_T）

    TBuf<> nValueBuff;
    TBuf<> cofValueBuff;
    TBuf<> aMlaSumBuff;
    TBuf<> softmaxMaxBuff;
    TBuf<> softmaxExpBuff;
    TBuf<> softmaxSumBuff;
    TBuf<> softmaxMaxDefaultBuff;
    TBuf<> softmaxSumDefaultBuff;

    LocalTensor<T> softmaxMaxDefaultUb;
    LocalTensor<T> softmaxSumDefaultUb;

    LocalTensor<T> nValueUb;
    LocalTensor<T> cofValueUb;
    LocalTensor<T> aMlaSumUb;
    LocalTensor<T> softmaxMaxUb;
    LocalTensor<T> softmaxSumUb;
    LocalTensor<T> softmaxExpUb;
    LocalTensor<KV_T> kvMergUb_;
    LocalTensor<KV_T> ropeMergUb_;
    LocalTensor<int32_t> v0ValidSizeUb_;

};

template <typename SFAT> __aicore__ inline void SFAVectorService<SFAT>::InitBuffers(TPipe *pipe)
{
    if constexpr (KVQ) {
        // 原始量化行暂存：每 slot MERGE_SLOT_TOKENS 行 × 672B = 10,752B。
        // UB 预算：现有静态占用 176,128B / 196,608B，本块是最后一块，余 9,728B。
        pipe->InitBuffer(kvqStageBuff_, KVQ_STAGE_BYTES);
        kvqStageUb_ = kvqStageBuff_.Get<KVIN_T>();
        // 反量化中间量：512 个 fp32（2KB）+ 512 个 half（1KB，紧跟其后）
        pipe->InitBuffer(kvqTmpBuff_, KVQ_NOPE_BYTES * static_cast<uint32_t>(sizeof(float)) +
                                          KVQ_NOPE_BYTES * static_cast<uint32_t>(sizeof(half)));
        kvqF32Ub_ = kvqTmpBuff_.Get<float>();
        // half 段放在 fp32 段（512×4B = 2KB）之后，避免两段重叠
        kvqHalfUb_ = kvqTmpBuff_.Get<half>()[KVQ_NOPE_BYTES * static_cast<uint32_t>(sizeof(float)) /
                                              static_cast<uint32_t>(sizeof(half))];

        // dest 池 672B/行：32B 对齐 ⇒ 用 DataCopy（blockLen 以 32B 为单位，21 块）。
        kvqHitParams_.blockCount = 1U;
        kvqHitParams_.blockLen   = static_cast<uint16_t>(KVQ_DST_ROW_BYTES >> 5);
        kvqHitParams_.srcStride  = 0U;
        kvqHitParams_.dstStride  = 0U;

        // host swap 656B/行：非 32B 整数倍 ⇒ 必须 DataCopyPad（字节），右侧补 16B 零。
        kvqSrcParams_.blockCount = 1U;
        kvqSrcParams_.blockLen   = static_cast<uint32_t>(KVQ_SRC_ROW_BYTES);
        kvqSrcParams_.srcStride  = 0U;
        kvqSrcParams_.dstStride  = 0U;
        kvqSrcPadParams_.isPad        = true;
        kvqSrcPadParams_.leftPadding  = 0U;
        kvqSrcPadParams_.rightPadding = static_cast<uint8_t>(KVQ_DST_ROW_BYTES - KVQ_SRC_ROW_BYTES);
        kvqSrcPadParams_.paddingValue = static_cast<KVIN_T>(0);
    }

    pipe->InitBuffer(inputBuff1, MERGE_RING_SLOTS * MERGE_SLOT_REC_ELEMS * sizeof(KV_T));

    pipe->InitBuffer(outputBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(outputBuff2, ConstInfo::BUFFER_SIZE_BYTE_4K);

    pipe->InitBuffer(tmpBuff1, ConstInfo::BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(v0ValidSizeBuff, ConstInfo::BUFFER_SIZE_BYTE_2K);
    pipe->InitBuffer(lseZeroBuff_, ConstInfo::BUFFER_SIZE_BYTE_4K);

    pipe->InitBuffer(nValueBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(cofValueBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(aMlaSumBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);

    pipe->InitBuffer(softmaxMaxBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(softmaxExpBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);
    pipe->InitBuffer(softmaxSumBuff, ConstInfo::BUFFER_SIZE_BYTE_1K * constInfo.preLoadNum);

    pipe->InitBuffer(softmaxMaxDefaultBuff, ConstInfo::BUFFER_SIZE_BYTE_1K);
    pipe->InitBuffer(softmaxSumDefaultBuff, ConstInfo::BUFFER_SIZE_BYTE_1K);

    pipe->InitBuffer(slotMissBuff_, ASU_ROUTE_ROW_ELM * sizeof(int16_t));
    asuSlotRowUb_ = slotMissBuff_.Get<int16_t>();
    asuSlotRow32Ub_ = asuSlotRowUb_.template ReinterpretCast<int32_t>();
    asuSlotRow32Ub_.SetSize(ASU_ROUTE_ROW_ELM / 2U);

    // offload_query 一行 = 2048 项 int32
    pipe->InitBuffer(asuSrcAuxBuff_, ASU_ROUTE_ROW_ELM * static_cast<uint32_t>(sizeof(int32_t)));
    asuSrcTokRowUb_ = asuSrcAuxBuff_.Get<int32_t>();

    nValueUb = nValueBuff.Get<T>();
    cofValueUb = cofValueBuff.Get<T>();
    aMlaSumUb = aMlaSumBuff.Get<T>();

    softmaxMaxUb = softmaxMaxBuff.Get<T>();
    softmaxSumUb = softmaxSumBuff.Get<T>();
    softmaxExpUb = softmaxExpBuff.Get<T>();

    softmaxMaxDefaultUb = softmaxMaxDefaultBuff.Get<T>();
    softmaxSumDefaultUb = softmaxSumDefaultBuff.Get<T>();

    kvMergUb_ = inputBuff1.Get<KV_T>();
    ropeMergUb_ = inputBuff1.Get<KV_T>()[MERGE_REC_KV_ELEMS];

    v0ValidSizeUb_ = v0ValidSizeBuff.Get<int32_t>();
}

// ─────────────────────────────────────────────────────────────────────────────
// phaseC 专用 buffer 的重新分配。
// 调用前置条件（与 A3 融合算子完全一致）：pipe->Reset() 已把所有 buffer 还池、分配游标归零。
// 必须在 Reset 之后、AllocEventID 之前调用；只 InitBuffer 这 4 块，不碰主 phase 的任何 buffer。
// ─────────────────────────────────────────────────────────────────────────────
template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::InitPhaseCBuffers(TPipe *pipe)
{
    constexpr uint32_t PC_W_BYTES   = 8192U;   // (3*nSeg+2)*gSize 个 fp32 的上限（gSize<=128 时 7168B）
    constexpr uint32_t PC_ROW_BYTES = 4096U;   // headDim(512) 个 fp32
    constexpr uint32_t PC_OUT_BYTES = 2048U;   // headDim(512) 个 2B 输出
    pipe->InitBuffer(pcWBuff_, PC_W_BYTES);
    pipe->InitBuffer(pcOBuff_, PC_ROW_BYTES);
    pipe->InitBuffer(pcAccBuff_, PC_ROW_BYTES);
    pipe->InitBuffer(pcOutBuff_, PC_OUT_BYTES);
}

template <typename SFAT>
__aicore__ inline void
SFAVectorService<SFAT>::InitParams(const struct ConstInfo &constInfo,
                                                 const AsuB1TilingView *__restrict tilingData)
{
    asuDstRowBytes_ = static_cast<uint32_t>(tilingData->offDstPad1);
    asuDstRows_ = static_cast<uint32_t>(tilingData->offDstPad1 >> 32U);

    this->constInfo = constInfo;
    this->tilingData = tilingData;

    hdI_      = static_cast<int64_t>(constInfo.headDim);
    hdrI_     = static_cast<int64_t>(constInfo.headDimRope);
    hdIsPow2_ = (hdI_ > 0) && ((hdI_ & (hdI_ - 1)) == 0);
    hdShift_  = 0U;
    if (hdIsPow2_) {
        int64_t t = hdI_;
        while (t > 1) { t >>= 1; ++hdShift_; }
    }
    hdrIsPow2_ = (hdrI_ > 0) && ((hdrI_ & (hdrI_ - 1)) == 0);
    hdrShift_  = 0U;
    if (hdrIsPow2_) {
        int64_t t = hdrI_;
        while (t > 1) { t >>= 1; ++hdrShift_; }
    }

    hdRecI_      = hdI_ + hdrI_;
    hdRecIsPow2_ = (hdRecI_ > 0) && ((hdRecI_ & (hdRecI_ - 1)) == 0);
    hdRecShift_  = 0U;
    if (hdRecIsPow2_) {
        int64_t t = hdRecI_;
        while (t > 1) { t >>= 1; ++hdRecShift_; }
    }
}

template <typename SFAT>
__aicore__ inline void
SFAVectorService<SFAT>::InitMm2ResInt32GmGlobalTensor(GlobalTensor<int32_t> mm2ResInt32Gm)
{
    this->mm2ResInt32Gm = mm2ResInt32Gm;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::InitVec0GlobalTensor(
    const GlobalTensor<int32_t> &kvValidSizeGm, const GlobalTensor<KV_T> &kvMergeGm,
    const GlobalTensor<KV_T> &keyRopeGm, const GlobalTensor<KVIN_T> &keyGm)
{
    this->kvMergeGm_ = kvMergeGm;
    this->keyRopeGm_ = keyRopeGm;
    this->keyGm_ = keyGm;
    this->kvValidSizeGm_ = kvValidSizeGm;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::InitVec1GlobalTensor(
    GlobalTensor<MM1_OUT_T> mm1ResGm, GlobalTensor<KV_T> vec1ResGm,
    GlobalTensor<int32_t> actualSeqLengthsQGm, GlobalTensor<int32_t> actualSeqLengthsKVGm, GlobalTensor<T> lseMaxFdGm,
    GlobalTensor<T> lseSumFdGm, GlobalTensor<int32_t> topKGm, GlobalTensor<T> softmaxMaxGm, GlobalTensor<T> softmaxSumGm)
{
    this->mm1ResGm = mm1ResGm;
    this->vec1ResGm = vec1ResGm;
    this->actualSeqLengthsQGm = actualSeqLengthsQGm;
    this->actualSeqLengthsKVGm = actualSeqLengthsKVGm;
    this->lseMaxFdGm = lseMaxFdGm;
    this->lseSumFdGm = lseSumFdGm;
    this->topkGm_ = topKGm;
    this->softmaxMaxGm = softmaxMaxGm;
    this->softmaxSumGm = softmaxSumGm;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::InitVec2GlobalTensor(GlobalTensor<T> accumOutGm,
                                                                    GlobalTensor<UPDATE_T> vec2ResGm,
                                                                    GlobalTensor<MM2_OUT_T> mm2ResGm,
                                                                    GlobalTensor<OUT_T> attentionOutGm)
{
    this->accumOutGm = accumOutGm;
    this->vec2ResGm = vec2ResGm;
    this->mm2ResGm = mm2ResGm;
    this->attentionOutGm = attentionOutGm;
}

template <typename SFAT> __aicore__ inline void SFAVectorService<SFAT>::AllocEventID()
{
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_MERGE_ALIAS_FLAG);
}

template <typename SFAT> __aicore__ inline void SFAVectorService<SFAT>::FreeEventID()
{
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_MERGE_ALIAS_FLAG);
}

template <typename SFAT> __aicore__ inline void SFAVectorService<SFAT>::InitSoftmaxDefaultBuffer()
{
    Duplicate(softmaxMaxDefaultUb, SOFTMAX_MIN_NUM, SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T));
    Duplicate(softmaxSumDefaultUb, ConstInfo::FLOAT_ZERO, SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T));
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::CopyFALseToGm(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                        LocalTensor<T> &softmaxSumUb, LocalTensor<T> &softmaxMaxUb)

{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    uint64_t baseOffset = mSplitInfo.nBufferStartM / 2;
    size_t size = mSplitInfo.vecDealM;

    int64_t offset = 0;
    if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
        uint64_t actualSeqQTotal = (info.bIdx <= 0) ? 0 : static_cast<uint64_t>(MetaAt(0U, constInfo.batchSize - 1U));
        uint64_t actualSeqQPrefixSum = (info.bIdx <= 0) ? 0 : static_cast<uint64_t>(MetaAt(0U, info.bIdx - 1U));
        offset += info.n2Idx * actualSeqQTotal * constInfo.gSize +
                  (actualSeqQPrefixSum + info.gS1Idx / constInfo.gSize) * constInfo.gSize +
                  mSplitInfo.nBufferStartM + mSplitInfo.vecStartM;
    } else {
        offset += info.bIdx * constInfo.kvHeadNum * constInfo.qSeqSize * constInfo.gSize +
                  info.n2Idx * constInfo.qSeqSize * constInfo.gSize +
                  info.gS1Idx / constInfo.gSize * constInfo.gSize +
                  mSplitInfo.nBufferStartM + mSplitInfo.vecStartM;
    }

    if (info.actualSingleProcessSInnerSize != 0) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = sizeof(T) * size;
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        size_t alignedSize = (sizeof(T) * size + 31) / 32 * 32 / sizeof(T);
        LocalTensor<T> tmp = outputBuff2.Get<T>();
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopy(tmp, softmaxMaxUb[baseOffset], alignedSize);
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopyPad(softmaxMaxGm[2U * offset], tmp, dataCopyParams);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);

        tmp = outputBuff2.Get<T>();
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopy(tmp, softmaxSumUb[baseOffset], alignedSize);
        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopyPad(softmaxSumGm[2U * offset + size], tmp, dataCopyParams);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    } else {
        sfa_compat::InitOutput<T>(softmaxSumGm[2U * offset + size], size, ConstInfo::FLOAT_ZERO);
        sfa_compat::InitOutput<T>(softmaxMaxGm[2U * offset], size, SOFTMAX_MIN_NUM);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ComputeLogSumExpAndCopyToGm(const RunInfo &info,
                                                                                         const MSplitInfo &mSplitInfo,
                                                                                         LocalTensor<T> &softmaxSumUb,
                                                                                         LocalTensor<T> &softmaxMaxUb)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    const uint32_t baseOffset = mSplitInfo.nBufferStartM / 2;
    const uint32_t rows = mSplitInfo.vecDealM;
    if (rows == 0U) {
        return;
    }
    // FD lse 布局：[seg][row]，每行 1 个 float（与 CalcAccumOffset 一致，不再 Brcb×8 展开）
    const uint64_t rowBase = CalcAccumOffset(info.bIdx, info.gS1Idx) +
                             static_cast<uint64_t>(mSplitInfo.nBufferStartM) +
                             static_cast<uint64_t>(mSplitInfo.vecStartM);
    if (info.actualSingleProcessSInnerSize != 0) {
        DataCopyExtParams p;
        p.blockCount = 1U;
        p.blockLen = rows * static_cast<uint32_t>(sizeof(T));
        p.srcStride = 0U;
        p.dstStride = 0U;
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        DataCopyPad(lseSumFdGm[rowBase], softmaxSumUb[baseOffset], p);
        DataCopyPad(lseMaxFdGm[rowBase], softmaxMaxUb[baseOffset], p);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    }
    // actualSingleProcessSInnerSize == 0 时交给 AsuZeroLse 的预清零（sum=0 ⇒ 合并时 c_n=0）
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ElewiseCompute(const RunInfo &info,
                                                                            const LocalTensor<T> &mmResUb,
                                                                            uint32_t dealRowCount, uint32_t columnCount)
{
    Muls(mmResUb, mmResUb, static_cast<T>(tilingData->baseParams.scaleValue), dealRowCount * columnCount);
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        uint64_t s2ValidSizeFirstPart = v0ValidSizeUb_.GetValue(128 + info.loop % MERGE_CACHE_GM_BUF_NUM);
        uint64_t s2ValidSizeSecondPart = v0ValidSizeUb_.GetValue(256 + info.loop % MERGE_CACHE_GM_BUF_NUM);

        int64_t s2ProcessSize = info.actualSingleProcessSInnerSize;
        int64_t s2Pair = CeilDiv(s2ProcessSize, 2L * constInfo.sparseBlockSize);
        int64_t s2Mid = CeilDiv(s2Pair, 2L) * 2 * constInfo.sparseBlockSize;
        if (s2Mid > s2ProcessSize) {
            s2Mid = s2ProcessSize;
        }
        if (unlikely(s2ValidSizeFirstPart < s2Mid)) {
            int64_t s2StartCeilAlign = CeilAlign(s2ValidSizeFirstPart, 8);
            int64_t s2MidFloorAlign = s2Mid / 8 * 8;
            SetInfInBlk(mmResUb, dealRowCount, columnCount, s2ValidSizeFirstPart,
                        s2StartCeilAlign >= s2Mid ? s2Mid : s2StartCeilAlign);
            SetMidInf(mmResUb, dealRowCount, columnCount, s2StartCeilAlign, s2MidFloorAlign);
            SetInfInBlk(mmResUb, dealRowCount, columnCount,
                        s2StartCeilAlign <= s2MidFloorAlign ? s2MidFloorAlign : s2StartCeilAlign, s2Mid);
        }
        if (unlikely(s2ValidSizeSecondPart < s2ProcessSize - s2Mid)) {
            int64_t s2StartCeilAlign = CeilAlign(s2Mid + s2ValidSizeSecondPart, 8);
            int64_t s2EndFloorAlign = s2ProcessSize / 8 * 8;
            SetInfInBlk(mmResUb, dealRowCount, columnCount, s2Mid + s2ValidSizeSecondPart,
                        s2StartCeilAlign >= s2ProcessSize ? s2ProcessSize : s2StartCeilAlign);
            SetMidInf(mmResUb, dealRowCount, columnCount, s2StartCeilAlign, s2EndFloorAlign);
            SetInfInBlk(mmResUb, dealRowCount, columnCount,
                        s2StartCeilAlign <= s2EndFloorAlign ? s2EndFloorAlign : s2StartCeilAlign, s2ProcessSize);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::SetInfInBlk(const LocalTensor<T> &mmResUb,
                                                                         uint32_t dealRowCount, uint32_t columnCount,
                                                                         uint64_t startId, uint64_t endId)
{
    if (startId >= endId) {
        return;
    }

    uint64_t startFloorAlignSize = startId / BLOCK_ELEMENT_NUM * BLOCK_ELEMENT_NUM;
    uint64_t notComputePreMaskOneBlk = (1 << (startId - startFloorAlignSize)) - 1;
    uint64_t notComputePostMaskOneBlk = ~((1 << (endId - startFloorAlignSize)) - 1);
    uint64_t notComputeMaskOneBlk = notComputePreMaskOneBlk ^ notComputePostMaskOneBlk;

    uint64_t maskOneBlk = ~notComputeMaskOneBlk;
    uint64_t mask[1] = {maskOneBlk};
    for (int i = 1; i < 8; i++) {
        mask[0] = mask[0] | (maskOneBlk << (i * 8));
    }
    for (uint64_t rowId = 0; rowId < dealRowCount; rowId += 8) {
        Duplicate(mmResUb[rowId * columnCount + startFloorAlignSize], SOFTMAX_MIN_NUM, mask,
                  1, CeilDiv(columnCount, 8), 0);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::SetMidInf(const LocalTensor<T> &mmResUb,
                                                                       uint32_t dealRowCount, uint32_t columnCount,
                                                                       uint64_t startId, uint64_t endId)
{
    if (startId >= endId) {
        return;
    }
    for (uint64_t rowId = 0; rowId < dealRowCount; rowId++) {
        Duplicate(mmResUb[rowId * columnCount + startId], SOFTMAX_MIN_NUM, endId - startId);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::SoftmaxFlashV2Compute(
    const RunInfo &info, const MSplitInfo &mSplitInfo, LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb,
    uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<T> inSumTensor;
    LocalTensor<T> inMaxTensor;
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;
    uint32_t outIdx = info.loop % (constInfo.preLoadNum);
    uint32_t softmaxOutOffset = outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    if (info.isFirstSInnerLoop) {
        inMaxTensor = softmaxMaxDefaultUb;
        inSumTensor = softmaxSumDefaultUb;
    } else {
        uint32_t inIdx = (info.loop - 1) % (constInfo.preLoadNum);
        inMaxTensor = softmaxMaxUb[inIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset];
        inSumTensor = softmaxSumUb[inIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset];
    }
    if (actualColumnCount !=0) {
        SoftMaxShapeInfo srcShape{dealRowCount, columnCount, dealRowCount, actualColumnCount};
        SoftMaxTiling newTiling = SoftMaxFlashV2TilingFuncImpl(
            dealRowCount, columnCount, sizeof(T), sizeof(T), softmaxTmpUb.GetSize(), true, false, false, true);
        SoftmaxFlashV2<T, true, true, false, false, SFA_SOFTMAX_FLASHV2_CFG_WITHOUT_BRC>(
        mmResUb, softmaxSumUb[softmaxOutOffset], softmaxMaxUb[softmaxOutOffset], mmResUb,
        softmaxExpUb[softmaxOutOffset], inSumTensor, inMaxTensor, softmaxTmpUb, newTiling, srcShape);
    } else {
        uint32_t dealRowCountAlign = SFAAlign(dealRowCount, FP32_BLOCK_ELEMENT_NUM);
        DataCopy(softmaxSumUb[softmaxOutOffset], inSumTensor, dealRowCountAlign);
        PipeBarrier<PIPE_V>();
        DataCopy(softmaxMaxUb[softmaxOutOffset], inMaxTensor, dealRowCountAlign);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::AmlaVecCompute(
    const RunInfo &info, const MSplitInfo &mSplitInfo, LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb,
    uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;
    uint32_t calCount = dealRowCount;
    uint32_t outIdx = info.loop % (constInfo.preLoadNum);
    uint32_t softmaxOutOffset = outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    LocalTensor<T> nTmp = softmaxTmpUb.template ReinterpretCast<T>();
    LocalTensor<T> nUpdateTmp = nTmp[SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    Muls(nTmp, softmaxMaxUb[softmaxOutOffset], ((T)(-1.0)) * RECIP_OF_LN2, calCount);

    PipeBarrier<PIPE_V>();
    Cast(nTmp, nTmp, RoundMode::CAST_ROUND, calCount);
    PipeBarrier<PIPE_V>();

    uint32_t prOutIdx = (info.loop - 1) % (constInfo.preLoadNum);
    uint32_t PreSoftmaxOutOffset = prOutIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset;
    if (info.isFirstSInnerLoop) {
        Duplicate(nUpdateTmp, ConstInfo::FLOAT_ZERO, calCount);
    } else {
        Sub(nUpdateTmp, nTmp, nValueUb[PreSoftmaxOutOffset], calCount);
    }
    PipeBarrier<PIPE_V>();
    Adds(nValueUb[softmaxOutOffset], nTmp, ConstInfo::FLOAT_ZERO, calCount);
    PipeBarrier<PIPE_V>();

    LocalTensor<T> nUpdateTmp2 = nTmp[2 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    LocalTensor<KV_T> nTmp_KvT = nTmp[3 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)].template ReinterpretCast<KV_T>();
    LocalTensor<T> tmpCofUb = nTmp[4 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    LocalTensor<T> epsUb = nTmp[5 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    Muls(nUpdateTmp2, softmaxMaxUb[softmaxOutOffset], RECIP_OF_LN2, calCount);
    PipeBarrier<PIPE_V>();
    Add(nTmp, nUpdateTmp2, nTmp, calCount);
    PipeBarrier<PIPE_V>();
    Muls(nTmp, nTmp, LN2, calCount);
    PipeBarrier<PIPE_V>();
    Exp(nTmp, nTmp, calCount);
    PipeBarrier<PIPE_V>();
    Cast(nTmp_KvT, nTmp, RoundMode::CAST_ROUND, calCount);
    PipeBarrier<PIPE_V>();
    Cast(nUpdateTmp2, nTmp_KvT, RoundMode::CAST_NONE, calCount);
    PipeBarrier<PIPE_V>();
    if (info.s2Idx + 1 == info.curSInnerLoopTimes) {
        Mul(aMlaSumUb[softmaxOutOffset], softmaxSumUb[softmaxOutOffset], nUpdateTmp2, calCount);
    }
    if (actualColumnCount == 0) {
        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
        return;
    }
    LocalTensor<T> nTmp3 = nTmp[6 * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
    Brcb(nTmp3, nUpdateTmp2, (dealRowCount + 7) / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    RowMuls(mmResUb, mmResUb, nTmp3, dealRowCount, columnCount, actualColumnCount);

    Div(tmpCofUb, nTmp, nUpdateTmp2, calCount);
    if (info.isFirstSInnerLoop) {
        Duplicate(cofValueUb[softmaxOutOffset], (T)1.0, calCount);
        PipeBarrier<PIPE_V>();
        Div(epsUb, cofValueUb[softmaxOutOffset], tmpCofUb, calCount);
    } else {
        PipeBarrier<PIPE_V>();
        Div(epsUb, cofValueUb[PreSoftmaxOutOffset], tmpCofUb, calCount);
    }
    PipeBarrier<PIPE_V>();

    Adds(cofValueUb[softmaxOutOffset], tmpCofUb, ConstInfo::FLOAT_ZERO, calCount);
    Adds(epsUb, epsUb, (T)(-1.0), calCount);
    PipeBarrier<PIPE_V>();
    Muls(epsUb, epsUb, (T)1.5, calCount);

    Maxs(nUpdateTmp, nUpdateTmp, (T)(-30.0), calCount);
    PipeBarrier<PIPE_V>();
    Adds(epsUb, epsUb, (T)(0.000001), calCount);
    PipeBarrier<PIPE_V>();
    Add(nUpdateTmp, nUpdateTmp, epsUb, calCount);
    PipeBarrier<PIPE_V>();
    Mins(nUpdateTmp, nUpdateTmp, (T)(0.0), calCount);
    PipeBarrier<PIPE_V>();
    Muls(nUpdateTmp, nUpdateTmp, FLOAT_E_SCALAR, calCount);
    PipeBarrier<PIPE_V>();

    LocalTensor<int32_t> tmQue = outputBuff2.Get<int32_t>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    LocalTensor<int32_t> nInt32Out = tmQue[startRow];

    Cast(nInt32Out, nUpdateTmp, RoundMode::CAST_ROUND, dealRowCount);
    PipeBarrier<PIPE_V>();

    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::DealBmm1ResBaseBlock(
    const RunInfo &info, const MSplitInfo &mSplitInfo, uint32_t startRow, uint32_t dealRowCount,
    uint32_t columnCount, uint32_t loopId)
{
    uint32_t computeSize = dealRowCount * columnCount;
    uint64_t inOutGmOffset = (info.loop % constInfo.preLoadNum) * constInfo.mmResUbSize +
                             (mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + startRow) * columnCount;
    LocalTensor<MM1_OUT_T> mmResUb = inputBuff1.Get<MM1_OUT_T>();
    mmResUb = mmResUb[pingpongFlag * INPUT1_BUFFER_OFFSET / sizeof(MM1_OUT_T)];
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);

    DataCopy(mmResUb, mm1ResGm[inOutGmOffset], computeSize);
    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        if (loopId == 0) {
            WaitFlag<HardEvent::MTE2_S>(0);
        }
    }
    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    ElewiseCompute(info, mmResUb, dealRowCount, columnCount);

    PipeBarrier<PIPE_V>();
    LocalTensor<T> tmpAFloorUb = tmpBuff1.Get<T>();
    LocalTensor<uint8_t> softmaxTmpUb = tmpAFloorUb.template ReinterpretCast<uint8_t>();

    SoftmaxFlashV2Compute(info, mSplitInfo, mmResUb, softmaxTmpUb, startRow, dealRowCount, columnCount,
                            info.actualSingleProcessSInnerSize);

    PipeBarrier<PIPE_V>();
    AmlaVecCompute(info, mSplitInfo, mmResUb, softmaxTmpUb, startRow, dealRowCount, columnCount,
                    info.actualSingleProcessSInnerSize);

    PipeBarrier<PIPE_V>();
    LocalTensor<KV_T> tmpMMResCastTensor = outputBuff1.Get<KV_T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);

    Cast(tmpMMResCastTensor, mmResUb, AscendC::RoundMode::CAST_ROUND, computeSize);
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);

    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    DataCopy(vec1ResGm[inOutGmOffset], tmpMMResCastTensor, computeSize);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::SetBmm2FirstSInnerBias(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    uint32_t mSplitSize = 16U;
    uint64_t baseoffset = (info.bn2IdxInCurCore % constInfo.preLoadNum) * constInfo.bmm2ResUbSize +
                            (mSplitInfo.nBufferStartM + mSplitInfo.vecStartM) * constInfo.headDim;
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    LocalTensor<int32_t> tmpTensor = outputBuff1.Get<int32_t>();

    Duplicate(tmpTensor, static_cast<int32_t>(562036736), mSplitSize * constInfo.headDim);
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    uint32_t loopCount = (mSplitInfo.vecDealM + mSplitSize - 1) / mSplitSize;
    for (uint32_t loop = 0; loop < loopCount; loop++) {
        DataCopy(mm2ResInt32Gm[baseoffset + loop * mSplitSize * constInfo.headDim], tmpTensor, mSplitSize * constInfo.headDim);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ProcessAmlaNupdate(const RunInfo &info, const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    if (info.isFirstSInnerLoop) {
        SetBmm2FirstSInnerBias(info, mSplitInfo);
        return;
    }

    LocalTensor<int32_t> nUpdateTensor = outputBuff2.Get<int32_t>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF2_FLAG);

    constexpr uint32_t dGroupSize = 128U;
    constexpr uint32_t mSplitSize = 64U;
    constexpr uint32_t ONE_BLOCK_SIZE = 32U;

    uint32_t subMSize = SFAAlign(mSplitInfo.vecDealM, 16U);
    uint16_t elementPerBlock = ONE_BLOCK_SIZE / sizeof(int32_t);
    uint32_t loopCount = (subMSize + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = subMSize - (loopCount - 1) * mSplitSize;

    for (uint32_t loop = 0, processMSize = mSplitSize; loop < loopCount; loop++) {
        if (loop == (loopCount - 1)) {
            processMSize = tailSplitSize;
        }
        LocalTensor<int32_t> tmpQue = outputBuff1.Get<int32_t>();

        WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
        for (uint32_t i = 0; i < dGroupSize / elementPerBlock; i++) {
            Brcb(tmpQue[i * elementPerBlock],
                 nUpdateTensor[loop * mSplitSize],
                 static_cast<uint8_t>((processMSize + elementPerBlock - 1) / elementPerBlock),
                 {static_cast<uint16_t>(dGroupSize / elementPerBlock),
                  static_cast<uint16_t>(dGroupSize)});
        }

        SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
        WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);

        uint64_t baseoffset = (info.bn2IdxInCurCore % constInfo.preLoadNum) * constInfo.bmm2ResUbSize +
                              (mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + loop * mSplitSize) * constInfo.headDim;

        SetAtomicAdd<int32_t>();
#if ASU_FIX_ATOMIC_BARRIER
        SetFlag<AscendC::HardEvent::S_MTE3>(1);
        WaitFlag<AscendC::HardEvent::S_MTE3>(1);
#endif
        DataCopyParams dataCopyParams;
        dataCopyParams.blockCount = static_cast<uint16_t>(processMSize);
        dataCopyParams.blockLen = dGroupSize * sizeof(int32_t) / ONE_BLOCK_SIZE;
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = static_cast<uint16_t>((constInfo.headDim - dGroupSize) *
                                                         sizeof(int32_t) / ONE_BLOCK_SIZE);
        for (uint32_t i = 0; i < constInfo.headDim / dGroupSize; i++) {
            DataCopy(mm2ResInt32Gm[baseoffset + i * dGroupSize] ,tmpQue, dataCopyParams);
        }
#if ASU_FIX_ATOMIC_BARRIER
        SetFlag<AscendC::HardEvent::MTE3_S>(SYNC_INPUT_V0BUF_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_S>(SYNC_INPUT_V0BUF_FLAG);
#endif
        SetAtomicNone();
        SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ProcessVec1SingleBuf(const RunInfo &info,
                                                                                  const MSplitInfo &mSplitInfo)
{
    if (mSplitInfo.vecDealM == 0) {
        return;
    }
    uint32_t mSplitSize = info.actualSingleProcessSInnerSize == 0 ?
        16 : BASE_BLOCK_MAX_ELEMENT_NUM / info.actualSingleProcessSInnerSizeAlign;
    mSplitSize = mSplitSize / 8 * 8;

    if (mSplitSize > mSplitInfo.vecDealM) {
        mSplitSize = mSplitInfo.vecDealM;
    }
    uint32_t loopCount = (mSplitInfo.vecDealM + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = mSplitInfo.vecDealM - (loopCount - 1) * mSplitSize;

    if constexpr (TEMPLATE_MODE == V_TEMPLATE) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = 256 * sizeof(int32_t);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        DataCopyPadExtParams<int32_t> padParams;
        DataCopyPad(v0ValidSizeUb_[128], kvValidSizeGm_[info.loop % MERGE_CACHE_GM_BUF_NUM * (128 * 2)],
                    dataCopyParams, padParams);
        SetFlag<HardEvent::MTE2_S>(0);
        if (unlikely(loopCount == 0)) {
            WaitFlag<HardEvent::MTE2_S>(0);
        }
    }
    for (uint32_t i = 0, dealSize = mSplitSize; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize;
        }
        DealBmm1ResBaseBlock(info, mSplitInfo, i * mSplitSize, dealSize, info.actualSingleProcessSInnerSizeAlign, i);
        pingpongFlag ^= 1;
    }
}

// ── offload 路由解码（逐条对齐 arch35 的 AsuSrcOffsetFromRow / AsuResolveFromV /
//    AsuResolveS2Pair / GetkeyOffset）─────────────────────────────────────────────
// phaseA 的 lookup 路径已删除：不再有「每 request 一个池条目」「整行 block_table 搬 UB」
// 这类遗留，全部改成 arch35 的「按 token 行索引 + 直读 GM」形态。
template <typename SFAT>
__aicore__ inline int32_t SFAVectorService<SFAT>::AsuSrcOffsetFromRow(int32_t rowIdx, int64_t tokenRow)
{
    const int32_t bs = static_cast<int32_t>(constInfo.kvCacheBlockSize);
    if (bs <= 0 || asuSrcTblW_ <= 0) {
        return -1;
    }
    int32_t srcToken;
    if (asuAuxOn_ && rowIdx < static_cast<int32_t>(ASU_ROUTE_ROW_ELM)) {
        srcToken = asuSrcTokRowUb_.GetValue(static_cast<uint32_t>(rowIdx));
    } else {
        srcToken = asuTokPosGm_.GetValue(static_cast<uint64_t>(tokenRow) *
                                             static_cast<uint64_t>(ASU_ROUTE_ROW_ELM) +
                                         static_cast<uint64_t>(rowIdx));
    }
    if (srcToken < 0) {
        return -1;
    }
    const int32_t tok = srcToken;
    const int32_t blk = tok / bs;
    if (blk >= static_cast<int32_t>(asuSrcTblW_)) {
        // 与友商一致：token 超出 host_block_table 表宽 = 调用方契约违规 ⇒ Trap。
        AscendC::Trap();
        return -1;
    }
    const int32_t off = tok - blk * bs;
    const int32_t physBlock = asuSrcBtGm_.GetValue(
        static_cast<uint64_t>(tokenRow) * static_cast<uint64_t>(asuSrcTblW_) +
        static_cast<uint64_t>(blk));
    if (physBlock < 0 ||
        (asuHostBlocks_ > 0 && static_cast<int64_t>(physBlock) >= asuHostBlocks_)) {
        // 与友商一致：page ∉ [0, host_block_count) ⇒ Trap。
        AscendC::Trap();
        return -1;
    }
    return physBlock * bs + off;
}

template <typename SFAT>
__aicore__ inline int64_t SFAVectorService<SFAT>::AsuResolveFromV(int16_t v, int32_t rowIdx,
                                                                  int64_t tokenRow, int32_t &slot)
{
    slot = -1;
    if (likely(v >= 0)) {
        if (v >= hitSegLen_) { AscendC::Trap(); return ASU_ENC_NULL; }
        return static_cast<int64_t>(v);   // 已装填：v 就是 dest 槽号
    }
    if (v == static_cast<int16_t>(-1)) {
        return static_cast<int64_t>(ASU_ENC_NULL);
    }
    // v <= -2：读源，回写 dest 槽号 = -v-2
    slot = -static_cast<int32_t>(v) - 2;
    const int32_t off = AsuSrcOffsetFromRow(rowIdx, tokenRow);
    return (off < 0) ? static_cast<int64_t>(ASU_ENC_NULL) : (-static_cast<int64_t>(off) - 2);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::AsuResolveS2Pair(
    int32_t rowIdx0, int64_t tokenRow, int64_t &ko0, int64_t &ko1, int32_t &slot0, int32_t &slot1)
{
    const int16_t v0 = asuSlotRowUb_.GetValue(static_cast<uint32_t>(rowIdx0));
    const int16_t v1 = asuSlotRowUb_.GetValue(static_cast<uint32_t>(rowIdx0 + 1));
    ko0 = AsuResolveFromV(v0, rowIdx0, tokenRow, slot0);
    ko1 = AsuResolveFromV(v1, rowIdx0 + 1, tokenRow, slot1);
}

template <typename SFAT>
__aicore__ inline int64_t SFAVectorService<SFAT>::GetkeyOffset(int64_t s2Idx)
{
    if (s2Idx < 0) {
        return s2Idx;
    }
    return hitSegBase_ + s2Idx;
}
template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::WriteBackMiss(int64_t ubKvOff, int64_t ubRopeOff,
                                                             int32_t slot, uint32_t bIdx)
{
    (void)bIdx;
    (void)ubRopeOff;
    if (slot < 0 || static_cast<int64_t>(slot) >= hitSegLen_) {
        return;
    }
    const int64_t dstOff = hitSegBase_ + static_cast<int64_t>(slot);
    SetFlag<AscendC::HardEvent::MTE2_MTE3>(2);
    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(2);
    DataCopyExtParams p;
    p.blockCount = 1U;
    p.srcStride  = 0U;
    p.dstStride  = 0U;
    if constexpr (KVQ) {
        // 量化档回填的是「原始 672B 行」（656 + 16B 零 pad），与 cpugold.dest_expect 逐字节对齐。
        // ubKvOff 是记录槽偏移（slot*REC + row*MERGE_REC_ELEMS），换算成 staging 行偏移。
        const int64_t stageOff = (ubKvOff % static_cast<int64_t>(MERGE_SLOT_REC_ELEMS)) /
                                 static_cast<int64_t>(MERGE_REC_ELEMS) *
                                 static_cast<int64_t>(KVQ_DST_ROW_BYTES);
        p.blockLen = static_cast<uint32_t>(asuDstRowBytes_);
        DataCopyPad(keyGm_[MulInRow(dstOff)], kvqStageUb_[stageOff], p);
        return;
    }
    if constexpr (!KVQ) {
    p.blockLen =
        static_cast<uint32_t>((constInfo.headDim + constInfo.headDimRope) * sizeof(KV_T));
    DataCopyPad(keyGm_[MulRec(dstOff)], kvMergUb_[ubKvOff], p);
    }
}

template <typename SFAT>
__aicore__ inline void
SFAVectorService<SFAT>::CopyInSingleKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                       int64_t keyOffset, int32_t slot, uint32_t bIdx)
{
    if (keyOffset == static_cast<int64_t>(ASU_ENC_NULL)) {
        return;   // Skip：本位置无有效 KV，不占记录槽
    }

    const int64_t recBase = static_cast<int64_t>(mergeMte3Idx % MERGE_RING_SLOTS) *
                                static_cast<int64_t>(MERGE_SLOT_REC_ELEMS) +
                            MulRec(mte2Size - mte3Size);
    const int64_t ubKvOff = recBase;
    const int64_t ubRopeOff = recBase;
    if constexpr (KVQ) {
        // 量化档：先按 1B 行整体搬进 staging（672B/行），反量化留到 CopyOutMrgeResult 一次做。
        const int64_t stageOff = (mte2Size - mte3Size) * static_cast<int64_t>(KVQ_DST_ROW_BYTES);
        if (keyOffset >= 0) {
            // Hit：dest 池行宽 672B，32B 对齐 ⇒ DataCopy（blockLen 以 32B 计，21 块）
            if (asuDstRowBytes_ == KVQ_SRC_ROW_BYTES) {
                DataCopyPad(kvqStageUb_[stageOff], keyGm_[MulInRow(keyOffset)], kvqSrcParams_, kvqSrcPadParams_);
            } else {
                DataCopy(kvqStageUb_[stageOff], keyGm_[MulInRow(keyOffset)], kvqHitParams_);
            }
        } else {
            // Miss：host swap 行宽 656B（非 32B 整数倍）⇒ 必须 DataCopyPad（字节），右侧补 16B 零
            const int64_t srcOff = -static_cast<int64_t>(keyOffset) - 2;
            DataCopyPad(kvqStageUb_[stageOff], asuSrcKeyGm_[MulSrcRow(srcOff)],
                        kvqSrcParams_, kvqSrcPadParams_);
        }
        mte2Size += 1;
        if (slot >= 0) {
            WriteBackMiss(ubKvOff, ubRopeOff, slot, bIdx);
        }
        return;
    }
    if constexpr (!KVQ) {
        DataCopyExtParams intriParams;
        intriParams.blockCount = 1;
        intriParams.dstStride  = 0;
        intriParams.srcStride  = 0;
        DataCopyPadExtParams<KV_T> padParams;
        if (keyOffset >= 0) {
            intriParams.blockLen =
                static_cast<uint32_t>((constInfo.headDim + constInfo.headDimRope) * sizeof(KV_T));
            DataCopyPad(kvMergUb_[recBase], keyGm_[MulRec(keyOffset)], intriParams, padParams);
        } else {
            const int64_t srcOff = -static_cast<int64_t>(keyOffset) - 2;
            intriParams.blockLen = static_cast<uint32_t>(constInfo.headDim * sizeof(KV_T));
            DataCopyPad(kvMergUb_[recBase], asuSrcKeyGm_[MulHd(srcOff)], intriParams, padParams);
        }
        mte2Size += 1;
        if (slot >= 0) {
            WriteBackMiss(ubKvOff, ubRopeOff, slot, bIdx);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::CopyInKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                                        int64_t ko0, int64_t ko1,
                                                        int32_t slot0, int32_t slot1)
{
    // 与 arch35 的 CopyInKvSparse 同构：不做成对合并，逐个位置搬。
    //   原因：量化档源行 656B 非 32B 整数倍、dest 行 672B，两条通路行宽不同，成对合并的
    //   srcStride 无法同时满足；A3 int8 只走单行搬运。
    const uint32_t bIdx = 0U;
    CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, ko0, slot0, bIdx);
    CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, ko1, slot1, bIdx);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::CopyOutMrgeResult(int64_t mte2Size, int64_t mte3Size,
                                                                 int64_t s2GmStartOffset, int64_t mergeMte3Idx,
                                                                 const RunInfo &runInfo)
{
    if (mte2Size <= mte3Size) {
        return;
    }
    if constexpr (KVQ) {
#if (ASU_KVQ_DBG >= 2)
        // 诊断档 >=2：不反量化，V 不参与，保持原有 MTE2→MTE3 依赖
#else
        // staging 里是原始 1B 行；先反量化进 kvMergUb_ 的记录区，之后两条 DataCopyPad 一字不动。
        KvqDequantSlot(mte2Size - mte3Size,
                       static_cast<int64_t>(mergeMte3Idx % MERGE_RING_SLOTS) *
                           static_cast<int64_t>(MERGE_SLOT_REC_ELEMS));
        SetFlag<AscendC::HardEvent::V_MTE3>(3);
        WaitFlag<AscendC::HardEvent::V_MTE3>(3);
#endif
    }
    SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = mte2Size - mte3Size;
    dataCopyParams.blockLen = constInfo.headDim * sizeof(KV_T);

    dataCopyParams.srcStride = MERGE_UB_KV_GAP_BLK;
    dataCopyParams.dstStride = 0;

    DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 + MulHd(s2GmStartOffset + mte3Size)],
                kvMergUb_[mergeMte3Idx % MERGE_RING_SLOTS * MERGE_SLOT_REC_ELEMS], dataCopyParams);

    dataCopyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
    dataCopyParams.srcStride = MERGE_UB_ROPE_GAP_BLK;
    DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 + 512 * 512 +
                           MulHdr(s2GmStartOffset + mte3Size)],
                ropeMergUb_[mergeMte3Idx % MERGE_RING_SLOTS * MERGE_SLOT_REC_ELEMS], dataCopyParams);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::KvqDequantSlot(int64_t rows, int64_t recBase)
{
    if (rows <= 0) {
        return;
    }
    // staging 由 MTE2 写入，V 读之前要 MTE2_V；下面还要标量读 scale，故再加一条 MTE2_S。
    SetFlag<AscendC::HardEvent::MTE2_V>(3);
    WaitFlag<AscendC::HardEvent::MTE2_V>(3);
    SetFlag<AscendC::HardEvent::MTE2_S>(6);
    WaitFlag<AscendC::HardEvent::MTE2_S>(6);

    const LocalTensor<float> kvqSrcF32 = kvqStageUb_.template ReinterpretCast<float>();
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t rec = recBase + r * static_cast<int64_t>(MERGE_REC_ELEMS);
        for (uint32_t j = 0U; j < KVQ_NOPE_BYTES / KVQ_GROUP_ELM; ++j) {
            const int64_t srcByte = r * static_cast<int64_t>(KVQ_DST_ROW_BYTES) +
                                    static_cast<int64_t>(j * KVQ_GROUP_ELM);
            // int8 → half → fp32：没有 int8→fp32 单步通路，官方 C8 同为两步
            Cast(kvqHalfUb_, kvqStageUb_[srcByte], AscendC::RoundMode::CAST_NONE,
                 static_cast<uint64_t>(KVQ_GROUP_ELM));
            PipeBarrier<PIPE_V>();
            Cast(kvqF32Ub_, kvqHalfUb_, AscendC::RoundMode::CAST_NONE,
                 static_cast<uint64_t>(KVQ_GROUP_ELM));
            PipeBarrier<PIPE_V>();
            // 行内 scale：byte 640 起 4×fp32，第 j 组 nope 对应第 j 个 float
            const float scale = kvqSrcF32.GetValue((r * static_cast<int64_t>(KVQ_DST_ROW_BYTES) +
                                                    static_cast<int64_t>(KVQ_SCALE_OFF)) /
                                                       4 +
                                                   static_cast<int64_t>(j));
            Muls(kvqF32Ub_, kvqF32Ub_, scale, static_cast<uint64_t>(KVQ_GROUP_ELM));
            PipeBarrier<PIPE_V>();
            if constexpr (IsSameType<KV_T, bfloat16_t>::value) {
                Cast(kvMergUb_[rec + static_cast<int64_t>(j * KVQ_GROUP_ELM)], kvqF32Ub_,
                     AscendC::RoundMode::CAST_RINT, static_cast<uint64_t>(KVQ_GROUP_ELM));
            } else {
                Cast(kvMergUb_[rec + static_cast<int64_t>(j * KVQ_GROUP_ELM)], kvqF32Ub_,
                     AscendC::RoundMode::CAST_ROUND, static_cast<uint64_t>(KVQ_GROUP_ELM));
            }
            PipeBarrier<PIPE_V>();
        }
#if (ASU_KVQ_DBG < 1)
        // rope 段原样搬（已是 Q_T，不反量化）。UB→UB 用 DataCopy（32B 为单位，128B = 4 块）；
        // 不用 Adds(+0)：arch22 的 Adds 不支持 bf16（只支持 half/float/int16/int32）。
        const LocalTensor<KV_T> ropeSrc =
            kvqStageUb_[r * static_cast<int64_t>(KVQ_DST_ROW_BYTES) +
                        static_cast<int64_t>(KVQ_NOPE_BYTES)]
                .template ReinterpretCast<KV_T>();
        DataCopyParams ropeP;
        ropeP.blockCount = 1U;
        ropeP.blockLen   = static_cast<uint16_t>(KVQ_ROPE_BYTES >> 5);   // 128B = 4 x 32B
        ropeP.srcStride  = 0U;
        ropeP.dstStride  = 0U;
        DataCopy(kvMergUb_[rec + static_cast<int64_t>(MERGE_REC_KV_ELEMS)], ropeSrc, ropeP);
        PipeBarrier<PIPE_V>();
#endif
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::MergeKv(const RunInfo &runInfo)
{
    int64_t s2ProcessSize = runInfo.actualSingleProcessSInnerSize;
    int64_t s2Pair = CeilDiv(s2ProcessSize, 2L * constInfo.sparseBlockSize);

    // membership / offload_query / host_block_table 统一按 **全局 token 行** 索引
    // （与 arch35 的 runInfo.boIdx 同义）。phaseA 遗留的「每 request 一个池条目」已删除。
    int64_t tokenRow = 0;
    if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
        uint64_t actualSeqQPrefixSum = (runInfo.bIdx <= 0) ? 0 : static_cast<uint64_t>(MetaAt(0U, runInfo.bIdx - 1U));
        tokenRow = static_cast<int64_t>(actualSeqQPrefixSum + runInfo.gS1Idx / constInfo.gSize) *
                       static_cast<int64_t>(constInfo.kvHeadNum) +
                   static_cast<int64_t>(runInfo.n2Idx);
    } else {
        tokenRow = static_cast<int64_t>(runInfo.bIdx) * static_cast<int64_t>(constInfo.qSeqSize) +
                   static_cast<int64_t>(runInfo.gS1Idx / constInfo.gSize);
    }

    int64_t mergeMte3Idx = 0;
    int64_t mte2Size = 0;
    int64_t mte3Size = 0;
    const int64_t s2IdxBase_ = runInfo.s2Idx * constInfo.s2BaseSize;

    const int64_t control = tokenRow * asuMemberStride_ + asuCtrlOff_;
    // Match the fused Lookup transaction guard in SfaOffloadC8.
    if (asuSlotOutGm_.GetValue(control + 5) == 0x5A44 &&
        asuSlotOutGm_.GetValue(control + 10) == 0x5A46 &&
        asuSlotOutGm_.GetValue(control + 9) != 0) {
        AscendC::Trap(); return;
    }
    const int64_t pool = asuSlotOutGm_.GetValue(control + 4);
    hitSegLen_ = asuSlotOutGm_.GetValue(control + 6);
    hitSegBase_ = pool * hitSegLen_;
    if (pool < 0 || hitSegLen_ <= 0 || hitSegLen_ > 32766 ||
        hitSegBase_ < 0 || hitSegBase_ + hitSegLen_ > asuDstRows_) {
        AscendC::Trap();
        return;
    }
    AsuCommitCurrentKv(runInfo, tokenRow);

    bool needWaitMte3ToMte2 = true;
    for (uint32_t r = 0; r < MERGE_RING_SLOTS; ++r) {
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(r);
    }
    int64_t s2GmStartOffset = GetSubBlockIdx() == 0 ? 0 : CeilDiv(s2Pair, 2L) * 2 * constInfo.sparseBlockSize;
    int64_t s2GmLimit = GetSubBlockIdx() == 0 ? CeilDiv(s2Pair, 2L) * 2 * constInfo.sparseBlockSize: s2ProcessSize;
    if (s2GmLimit > s2ProcessSize) {
        s2GmLimit = s2ProcessSize;
    }

    const int64_t s2LinearInit = s2GmStartOffset + s2IdxBase_;
    int64_t topkGmIdxAcc       = s2LinearInit / constInfo.sparseBlockSize;
    for (int64_t s2GmOffsetArray = s2GmStartOffset; s2GmOffsetArray < s2GmLimit;
         s2GmOffsetArray += 2 * constInfo.sparseBlockSize,
         topkGmIdxAcc    += 2) {
        if (needWaitMte3ToMte2) {
            WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % MERGE_RING_SLOTS);
            needWaitMte3ToMte2 = false;
        }
        const int64_t topkGmIdx0 = topkGmIdxAcc;
        if (unlikely(topkGmIdx0 >= constInfo.sparseBlockCount)) {
            CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
            SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % MERGE_RING_SLOTS);
            mergeMte3Idx++;
            break;
        }
        const int32_t rowIdx0 = static_cast<int32_t>(topkGmIdxAcc);
        int64_t ko0 = static_cast<int64_t>(ASU_ENC_NULL);
        int64_t ko1 = static_cast<int64_t>(ASU_ENC_NULL);
        int32_t slot0 = -1;
        int32_t slot1 = -1;
        const bool pairOk = (topkGmIdxAcc + 1 < static_cast<int64_t>(constInfo.sparseBlockCount)) &&
                            (s2GmOffsetArray + 1 < s2GmLimit);
        if (likely(pairOk)) {
            AsuResolveS2Pair(rowIdx0, tokenRow, ko0, ko1, slot0, slot1);
        } else {
            ko0 = AsuResolveFromV(asuSlotRowUb_.GetValue(static_cast<uint32_t>(rowIdx0)),
                                  rowIdx0, tokenRow, slot0);
        }
        // Hit 的槽号 → dest 池绝对行号；Miss 的负编码原样透传（见 GetkeyOffset）
        ko0 = GetkeyOffset(ko0);
        ko1 = GetkeyOffset(ko1);
        CopyInKv(mte2Size, mte3Size, mergeMte3Idx, ko0, ko1, slot0, slot1);
        if ((mte2Size - mte3Size + 2 * constInfo.sparseBlockSize > MERGE_SLOT_TOKENS) ||
            s2GmOffsetArray + 2 * constInfo.sparseBlockSize >= s2GmLimit) {
            CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
            mte3Size = mte2Size;
            SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % MERGE_RING_SLOTS);
            mergeMte3Idx++;
            needWaitMte3ToMte2 = true;
        }
    }

    if (unlikely(s2GmStartOffset + mte2Size < s2GmLimit)) {
        SetFlag<AscendC::HardEvent::MTE3_V>(0);
        WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % MERGE_RING_SLOTS);
        LocalTensor<KV_T> zeroSlot = kvMergUb_[static_cast<int64_t>(mergeMte3Idx % MERGE_RING_SLOTS) *
                                               static_cast<int64_t>(MERGE_SLOT_REC_ELEMS)];
        Duplicate(zeroSlot, static_cast<KV_T>(0.0), MERGE_REC_ELEMS);
        SetFlag<AscendC::HardEvent::V_MTE3>(0);
        WaitFlag<AscendC::HardEvent::V_MTE3>(0);

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = constInfo.headDim * sizeof(KV_T);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        for (int64_t s2GmOffset = s2GmStartOffset + mte2Size; s2GmOffset < s2GmLimit; s2GmOffset++) {
            DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 + MulHd(s2GmOffset)],
                        zeroSlot, dataCopyParams);
        }
        dataCopyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
        const int64_t ropeBase = MulHd(512);
        for (int64_t s2GmOffset = s2GmStartOffset + mte2Size; s2GmOffset < s2GmLimit; s2GmOffset++) {
            DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 + ropeBase +
                                   MulHdr(s2GmOffset)],
                        ropeMergUb_[static_cast<int64_t>(mergeMte3Idx % MERGE_RING_SLOTS) *
                                    static_cast<int64_t>(MERGE_SLOT_REC_ELEMS)], dataCopyParams);
        }
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % MERGE_RING_SLOTS);
        mergeMte3Idx++;
    }
    for (uint32_t r = 0; r < MERGE_RING_SLOTS; ++r) {
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(r);
    }
    v0ValidSizeUb_.SetValue(runInfo.loop % MERGE_CACHE_GM_BUF_NUM, mte2Size);
    SetFlag<AscendC::HardEvent::S_MTE3>(1);
    WaitFlag<AscendC::HardEvent::S_MTE3>(1);
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = 128 * sizeof(int32_t);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPad(kvValidSizeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * (128 * 2) + GetSubBlockIdx() * 128],
                v0ValidSizeUb_, dataCopyParams);
    SetFlag<AscendC::HardEvent::MTE3_S>(SYNC_INPUT_V0BUF_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_S>(SYNC_INPUT_V0BUF_FLAG);
    return;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ProcessVec1L(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferIdx = i;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;

        mSplitInfo.vecDealM = (mSplitInfo.nBufferDealM <= 16) ? mSplitInfo.nBufferDealM :
                                                                (((mSplitInfo.nBufferDealM + 15) / 16 + 1) / 2 * 16);
        mSplitInfo.vecStartM = 0;
        if (GetBlockIdx() % 2 == 1) {
            mSplitInfo.vecStartM = mSplitInfo.vecDealM;
            mSplitInfo.vecDealM = mSplitInfo.nBufferDealM - mSplitInfo.vecDealM;
        }

        CrossCoreWaitFlag(constInfo.syncC1V1);
        ProcessVec1SingleBuf(info, mSplitInfo);
        CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV1C2);
        CrossCoreWaitFlag(constInfo.syncC2V1);
        if (info.actualSingleProcessSInnerSize != 0) {
            ProcessAmlaNupdate(info, mSplitInfo);
            CrossCoreSetFlag<ConstInfo::SFA_SYNC_MODE2, PIPE_MTE3>(constInfo.syncV1NupdateC2);
        }
        if (info.s2Idx == info.curSInnerLoopTimes - 1 && (constInfo.returnSoftmaxLse || info.tndIsS2SplitCore)) {
            uint32_t outIdx = info.loop % (constInfo.preLoadNum);
            auto sumTensor = softmaxSumUb[outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
            auto maxTensor = softmaxMaxUb[outIdx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T)];
            // 切核时 softmax_max/sum 由各段写 FD 槽、最后 phaseC 统一合并；
            // 这里禁止再写最终 LSE（否则只有最后一段的值会覆盖上去）。
            if (constInfo.returnSoftmaxLse && !info.tndIsS2SplitCore) {
                CopyFALseToGm(info, mSplitInfo, sumTensor, maxTensor);
            }
            if (info.tndIsS2SplitCore) {
                if constexpr (FLASH_DECODE) {

                    ComputeLogSumExpAndCopyToGm(info, mSplitInfo, sumTensor, maxTensor);
                }
            }
        }
    }
}

template <typename SFAT>
// FD partial / lse 的全局行号：[seg][row]，row = 全局 head 行（prefixQ*gSize + gS1Idx）。
// seg 带来的一次偏移在这里统一加，调用点不许再乘 seg（旧代码在 Bmm2FDDataCopyOut 里又乘了一次）。
__aicore__ inline uint64_t SFAVectorService<SFAT>::CalcAccumOffset(uint32_t bIdx, uint32_t gS1Idx)
{
    uint64_t prefixQ = 0ULL;
    if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
        prefixQ = (bIdx <= 0U) ? 0ULL : static_cast<uint64_t>(MetaAt(0U, bIdx - 1U));
    } else {
        prefixQ = static_cast<uint64_t>(bIdx) * static_cast<uint64_t>(constInfo.qSeqSize);
    }
    const uint64_t rowsTotal = (constInfo.fdRowsTotal == 0ULL) ? 1ULL : constInfo.fdRowsTotal;
    const uint64_t seg = static_cast<uint64_t>(constInfo.segId);
    return seg * rowsTotal + prefixQ * constInfo.gSize + static_cast<uint64_t>(gS1Idx);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ProcessVec2SingleBuf(const RunInfo &info,
                                                                                  const MSplitInfo &mSplitInfo)
{
    if (info.s2Idx + 1 != info.curSInnerLoopTimes) {
        return;
    }
    if (mSplitInfo.vecDealM == 0) {
        return;
    }

    ProcessVec2Inner(info, mSplitInfo, 0, mSplitInfo.vecDealM);
}

template <typename SFAT> __aicore__ inline void SFAVectorService<SFAT>::ProcessVec2L(const RunInfo &info)
{
    uint32_t nBufferLoopTimes = (info.actMBaseSize + constInfo.nBufferMBaseSize - 1) / constInfo.nBufferMBaseSize;
    uint32_t nBufferTail = info.actMBaseSize - (nBufferLoopTimes - 1) * constInfo.nBufferMBaseSize;
    for (uint32_t i = 0; i < nBufferLoopTimes; i++) {
        MSplitInfo mSplitInfo;
        mSplitInfo.nBufferIdx = i;
        mSplitInfo.nBufferStartM = i * constInfo.nBufferMBaseSize;
        mSplitInfo.nBufferDealM = (i + 1 != nBufferLoopTimes) ? constInfo.nBufferMBaseSize : nBufferTail;

        mSplitInfo.vecDealM = (mSplitInfo.nBufferDealM <= 16) ? mSplitInfo.nBufferDealM :
                                                                (((mSplitInfo.nBufferDealM + 15) / 16 + 1) / 2 * 16);
        mSplitInfo.vecStartM = 0;
        if (GetBlockIdx() % 2 == 1) {
            mSplitInfo.vecStartM = mSplitInfo.vecDealM;
            mSplitInfo.vecDealM = mSplitInfo.nBufferDealM - mSplitInfo.vecDealM;
        }
        CrossCoreWaitFlag(constInfo.syncC2V2);
        ProcessVec2SingleBuf(info, mSplitInfo);
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::ProcessVec2Inner(const RunInfo &info,
                                                                              const MSplitInfo &mSplitInfo,
                                                                              uint32_t mStartRow, uint32_t mDealSize)
{
    uint32_t mSplitSize = BASE_BLOCK_MAX_ELEMENT_NUM / constInfo.headDim;
    if (mSplitSize > mDealSize) {
        mSplitSize = mDealSize;
    }

    uint32_t loopCount = (mDealSize + mSplitSize - 1) / mSplitSize;
    uint32_t tailSplitSize = mDealSize - (loopCount - 1) * mSplitSize;
    for (uint32_t i = 0, dealSize = mSplitSize; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize;
        }
        DealBmm2ResBaseBlock(info, mSplitInfo, i * mSplitSize + mStartRow, dealSize,
                             constInfo.headDim, constInfo.headDim);
        pingpongFlag ^= 1;
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::GetConfusionTransposeTiling(
    int64_t numR, int64_t numC, const uint32_t stackBufferSize, const uint32_t typeSize,
    ConfusionTransposeTiling &tiling)
{
    (void)stackBufferSize;
    uint32_t blockSize = ONE_BLK_SIZE / typeSize;
    uint32_t height = numC;
    uint32_t width = numR;
    uint32_t highBlock = height / BLOCK_CUBE;
    uint32_t stride = height * blockSize * typeSize / ONE_BLK_SIZE;
    uint32_t repeat = width / blockSize;

    tiling.param0 = blockSize;
    tiling.param1 = height;
    tiling.param2 = width;
    tiling.param3 = highBlock;
    tiling.param4 = stride;
    tiling.param5 = repeat;
}

template <typename SFAT>
__aicore__ inline void
SFAVectorService<SFAT>::Bmm2FDDataCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                        uint32_t wsMStart, uint32_t dealRowCount, uint32_t columnCount,
                                                        uint32_t actualColumnCount)
{
    LocalTensor<T> tmp = outputBuff1.Get<T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    DataCopy(tmp, bmm2ResUb, columnCount * dealRowCount);
    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    // FD partial 布局（fp32）：[seg][row][headDim]，row = 全局 head 行（= prefixQ*gSize + gS1Idx）
    // 旧式子用 kvHeadNum*mBaseSize 当每 token 行数、再把 seg 乘一次（tndCoreStartKVSplitPos 已含 seg），
    // 单位与 seg 都会重复，故一并改掉。
    const uint64_t accumRow = CalcAccumOffset(info.bIdx, info.gS1Idx);
    const uint64_t offset = accumRow * constInfo.headDim + wsMStart * actualColumnCount;
    GlobalTensor<T> dst = accumOutGm[offset];
    if (info.actualSingleProcessSInnerSize != 0) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = dealRowCount;
        dataCopyParams.blockLen = actualColumnCount * sizeof(T);
        dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(T));
        dataCopyParams.dstStride = 0;
        DataCopyPad(dst, tmp, dataCopyParams);
    } else {
        sfa_compat::InitOutput<T>(dst, dealRowCount * actualColumnCount, ConstInfo::FLOAT_ZERO);
    }
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SFAT>
__aicore__ inline void
SFAVectorService<SFAT>::Bmm2DataCopyOutTrans(const RunInfo &info, LocalTensor<OUT_T> &attenOutUb,
                                                           uint32_t wsMStart, uint32_t dealRowCount,
                                                           uint32_t columnCount, uint32_t actualColumnCount)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = dealRowCount;
    dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
    dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(OUT_T));
    dataCopyParams.dstStride = 0;
    DataCopyPad(attentionOutGm[info.attenOutOffset + wsMStart * actualColumnCount], attenOutUb, dataCopyParams);
    return;
}

template <typename SFAT>
__aicore__ inline void
SFAVectorService<SFAT>::Bmm2CastAndCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb,
                                                         uint32_t wsMStart, uint32_t dealRowCount, uint32_t columnCount,
                                                         uint32_t actualColumnCount)
{
    LocalTensor<OUT_T> tmpBmm2ResCastTensor = outputBuff1.Get<OUT_T>();
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    if constexpr (IsSameType<OUT_T, bfloat16_t>::value) {
        Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_RINT, dealRowCount * columnCount);
    } else {
        Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_ROUND, dealRowCount * columnCount);
    }

    SetFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE3>(SYNC_OUTPUT_BUF1_FLAG);
    Bmm2DataCopyOutTrans(info, tmpBmm2ResCastTensor, wsMStart, dealRowCount, columnCount, actualColumnCount);
    SetFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
}

template <typename SFAT>
__aicore__ inline void
SFAVectorService<SFAT>::Bmm2ResCopyOut(const RunInfo &info, LocalTensor<T> &bmm2ResUb, uint32_t wsMStart,
                                                     uint32_t dealRowCount, uint32_t columnCount,
                                                     uint32_t actualColumnCount)
{
    if constexpr (FLASH_DECODE) {
        if (info.tndIsS2SplitCore) {
            Bmm2FDDataCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
        } else {
            Bmm2CastAndCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
        }
    } else {
        Bmm2CastAndCopyOut(info, bmm2ResUb, wsMStart, dealRowCount, columnCount, actualColumnCount);
    }
}

template <typename SFAT>
__aicore__ inline void
SFAVectorService<SFAT>::DealBmm2ResBaseBlock(const RunInfo &info, const MSplitInfo &mSplitInfo,
                                                           uint32_t startRow, uint32_t dealRowCount,
                                                           uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t vec2ComputeSize = dealRowCount * columnCount;
    uint32_t mStart = mSplitInfo.nBufferStartM + mSplitInfo.vecStartM + startRow;
    uint64_t srcGmOffset = (info.bn2IdxInCurCore % constInfo.preLoadNum) * constInfo.bmm2ResUbSize +
                            mStart * columnCount;
    LocalTensor<MM2_OUT_T> tmpBmm2ResUb = inputBuff1.Get<MM2_OUT_T>();
    tmpBmm2ResUb = tmpBmm2ResUb[pingpongFlag * INPUT1_BUFFER_OFFSET / sizeof(MM2_OUT_T)];
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);
    DataCopy(tmpBmm2ResUb, mm2ResGm[srcGmOffset], vec2ComputeSize);

    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_INPUT_BUF1_FLAG);

    LocalTensor<T> bmm2ResUb = tmpBuff1.Get<T>();
    bmm2ResUb.SetSize(vec2ComputeSize);
    LocalTensor<T> absBmm2ResUb = bmm2ResUb.template ReinterpretCast<T>();
    Abs(absBmm2ResUb, tmpBmm2ResUb, vec2ComputeSize);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint8_t> cmpMaskUb = absBmm2ResUb.template ReinterpretCast<uint8_t>();
    CompareScalar(cmpMaskUb, absBmm2ResUb, (T)1e10, CMPMODE::LE, vec2ComputeSize);
    PipeBarrier<PIPE_V>();
    Select(tmpBmm2ResUb, cmpMaskUb, tmpBmm2ResUb, ConstInfo::FLOAT_ZERO,
           SELMODE::VSEL_TENSOR_SCALAR_MODE, vec2ComputeSize);
    PipeBarrier<PIPE_V>();
    uint32_t baseOffset = mSplitInfo.nBufferStartM / 2 + startRow;
    uint32_t idx = info.loop % (constInfo.preLoadNum);
    LocalTensor<T> tmpSumUb = v0ValidSizeBuff.Get<T>()[384];
    Brcb(tmpSumUb, aMlaSumUb[idx * SOFTMAX_TMP_BUFFER_OFFSET / sizeof(T) + baseOffset], (dealRowCount + 7) / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    RowDivs(bmm2ResUb, tmpBmm2ResUb, tmpSumUb, dealRowCount, columnCount, actualColumnCount);
    PipeBarrier<PIPE_V>();
    SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG + pingpongFlag);
    Bmm2ResCopyOut(info, bmm2ResUb, mStart, dealRowCount, columnCount, actualColumnCount);
}

template <typename SFAT>
__aicore__ inline void
SFAVectorService<SFAT>::RowDivs(LocalTensor<float> dstUb, LocalTensor<float> src0Ub, LocalTensor<float> src1Ub,
                                uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t dtypeMask = FP32_REPEAT_ELEMENT_NUM;
    uint32_t dLoop = actualColumnCount / dtypeMask;
    uint32_t dRemain = actualColumnCount % dtypeMask;

    BinaryRepeatParams repeatParamsDiv;
    repeatParamsDiv.src0BlkStride = 1;
    repeatParamsDiv.src1BlkStride = 0;
    repeatParamsDiv.dstBlkStride = 1;
    repeatParamsDiv.src0RepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    repeatParamsDiv.src1RepStride = 1;
    repeatParamsDiv.dstRepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    uint32_t columnRepeatCount = dLoop;
    if (columnRepeatCount <= dealRowCount) {
        uint32_t offset = 0;
        for (uint32_t i = 0; i < dLoop; i++) {
            Div(dstUb[offset], src0Ub[offset], src1Ub, dtypeMask, dealRowCount, repeatParamsDiv);
            offset += dtypeMask;
        }
    } else {
        BinaryRepeatParams columnRepeatParams;
        columnRepeatParams.src0BlkStride = 1;
        columnRepeatParams.src1BlkStride = 0;
        columnRepeatParams.dstBlkStride = 1;
        columnRepeatParams.src0RepStride = 8;
        columnRepeatParams.src1RepStride = 0;
        columnRepeatParams.dstRepStride = 8;
        uint32_t offset = 0;
        for (uint32_t i = 0; i < dealRowCount; i++) {
            Div(dstUb[offset], src0Ub[offset], src1Ub[i * FP32_BLOCK_ELEMENT_NUM], dtypeMask, columnRepeatCount,
                columnRepeatParams);
            offset += columnCount;
        }
    }
    if (dRemain > 0) {
        Div(dstUb[dLoop * dtypeMask], src0Ub[dLoop * dtypeMask], src1Ub, dRemain, dealRowCount, repeatParamsDiv);
    }
}

template <typename SFAT>
__aicore__ inline void
SFAVectorService<SFAT>::RowMuls(LocalTensor<T> dstUb, LocalTensor<T> src0Ub, LocalTensor<T> src1Ub,
                                uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t repeatElementNum = FP32_REPEAT_ELEMENT_NUM;
    uint32_t blockElementNum = FP32_BLOCK_ELEMENT_NUM;

    if constexpr (std::is_same<T, half>::value) {
        repeatElementNum = FP32_REPEAT_ELEMENT_NUM * 2;
        blockElementNum = FP32_BLOCK_ELEMENT_NUM * 2;
    }

    uint32_t dLoop = actualColumnCount / repeatElementNum;
    uint32_t dRemain = actualColumnCount % repeatElementNum;
    if (columnCount < REPEATE_STRIDE_UP_BOUND * blockElementNum) {
        BinaryRepeatParams repeatParams;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstBlkStride = 1;
        repeatParams.src0RepStride = columnCount / blockElementNum;
        repeatParams.src1RepStride = 1;
        repeatParams.dstRepStride = columnCount / blockElementNum;

        if (dLoop <= dealRowCount) {
            uint32_t offset = 0;
            for (uint32_t i = 0; i < dLoop; i++) {
                Mul(dstUb[offset], src0Ub[offset], src1Ub, repeatElementNum, dealRowCount, repeatParams);
                offset += repeatElementNum;
            }
        } else {
            BinaryRepeatParams columnRepeatParams;
            columnRepeatParams.src0BlkStride = 1;
            columnRepeatParams.src1BlkStride = 0;
            columnRepeatParams.dstBlkStride = 1;
            columnRepeatParams.src0RepStride = 8;
            columnRepeatParams.src1RepStride = 0;
            columnRepeatParams.dstRepStride = 8;
            for (uint32_t i = 0; i < dealRowCount; i++) {
                Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum], repeatElementNum,
                    dLoop, columnRepeatParams);
            }
        }

        if (dRemain > 0) {
            Mul(dstUb[dLoop * repeatElementNum], src0Ub[dLoop * repeatElementNum], src1Ub, dRemain, dealRowCount,
                repeatParams);
        }
    } else {
        BinaryRepeatParams repeatParams;
        repeatParams.src0RepStride = 8;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1RepStride = 0;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstRepStride = 8;
        repeatParams.dstBlkStride = 1;
        for (uint32_t i = 0; i < dealRowCount; i++) {
            Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum], repeatElementNum, dLoop,
                repeatParams);
            if (dRemain > 0) {
                Mul(dstUb[i * columnCount + dLoop * repeatElementNum],
                    src0Ub[i * columnCount + dLoop * repeatElementNum], src1Ub[i * blockElementNum], dRemain, 1,
                    repeatParams);
            }
        }
    }
}


// FD lse（sum/max 两块）分片清零。照 arch35 的 AsuZeroPartialStat：
// 用**独立 TPipe + 独立 TBuf**（主流水此时已结束，UB 从 0 起算不会踩在用 buffer），
// 分片步长按 8 个 float 对齐（GlobalTensor 侧 32B 对齐的硬要求）。
template <typename SFAT>
__attribute__((noinline)) __aicore__ void SFAVectorService<SFAT>::AsuZeroLse(
    uint32_t aivIdx, uint32_t numCores, uint32_t level)
{
    if (level == 0U) {
        return;
    }
    // 32 位算术（A3 标量单元不做 64 位整除）
    const uint32_t lseTotal = static_cast<uint32_t>(constInfo.splitKVNum) *
                              static_cast<uint32_t>(constInfo.fdRowsTotal);
    if (lseTotal == 0U || numCores == 0U) {
        return;
    }
    constexpr uint32_t ROW_ALIGN = 8U;   // 8 个 float = 32B（GlobalTensor 侧硬要求）
    uint32_t per = (lseTotal + numCores - 1U) / numCores;
    per = ((per + ROW_ALIGN - 1U) / ROW_ALIGN) * ROW_ALIGN;
    const uint32_t beg = aivIdx * per;
    if (beg >= lseTotal) {
        return;
    }
    uint32_t cnt = lseTotal - beg;
    if (cnt > per) {
        cnt = per;
    }

    // 零源用主 phase 预先分配好的 lseZeroBuff_（不能在这里新开 TPipe：同 kernel 两个 TPipe 并存会崩）
    LocalTensor<float> z = lseZeroBuff_.Get<float>();
    Duplicate(z, 0.0f, 1024U);
    PipeBarrier<PIPE_ALL>();
    // level==1 只清 sum 块；level==2 只清 max 块；level>=3 两块都清
    const uint32_t wBeg = (level == 2U) ? 1U : 0U;
    const uint32_t wEnd = (level == 1U) ? 1U : 2U;
    constexpr uint32_t CHUNK = 1024U;
    GlobalTensor<float> lseSumGm = FdLseSumGm();
    GlobalTensor<float> lseMaxGm = FdLseMaxGm();
    for (uint32_t which = wBeg; which < wEnd; ++which) {
        const GlobalTensor<float> &gm = (which == 0U) ? lseSumGm : lseMaxGm;
        uint32_t done = 0U;
        while (done < cnt) {
            const uint32_t remain = cnt - done;
            const uint32_t n = (remain >= CHUNK) ? CHUNK : remain;
            // 分片已按 8 个 float 对齐 ⇒ 用普通 DataCopy（GM 侧 32B 对齐、长度 32B 整数倍）
            DataCopy(gm[beg + done], z, n);
            done += n;
        }
    }
    PipeBarrier<PIPE_ALL>();
}


// ─────────────────────────────────────────────────────────────────────────────
// phaseC：s2 切核后的多段 partial 合并。
// 前置条件（与 A3 融合算子 asu_fused4_chain.cpp:150-158 完全一致）：
//   调用方已做「PipeBarrier<PIPE_ALL> → SyncAll<false> → pipe->Reset()」，
//   随后用 InitPhaseCBuffers() 重新 InitBuffer、重新 AllocEventID()。
//   本函数**只 Get<> 已重新分配的 4 块专用 buffer**，不借用主 phase 的 tmpBuff1/outputBuff1。
//   oUb/accUb/outUb/wUb 各自独立，靠 buffer 本身隔离，不再手工切偏移。
// ─────────────────────────────────────────────────────────────────────────────
template <typename SFAT>
__attribute__((noinline)) __aicore__ void SFAVectorService<SFAT>::AsuPhaseCMerge(
    uint32_t aivIdx, uint32_t aivNum)
{
    if (constInfo.splitKVNum <= 1U || constInfo.fdRowsTotal == 0ULL) {
        return;
    }
    const uint32_t R = static_cast<uint32_t>(constInfo.gSize);
    const uint32_t D = static_cast<uint32_t>(constInfo.headDim);
    if (R == 0U || D == 0U) {
        return;
    }
    const uint32_t nSeg = constInfo.splitKVNum;
    const uint32_t wElems = (3U * nSeg + 2U) * R;
    // UB 预算守卫：pcWBuff_ 8KB = 2048 float；超出就早退（不应发生，gSize<=128 时最大 7168B）
    if (wElems > 2048U || D > 1024U) {
        return;
    }
    const uint32_t tokenNum = static_cast<uint32_t>(constInfo.fdRowsTotal) / R;

    LocalTensor<float> wUb = pcWBuff_.Get<float>();      // 权重区：max|sum|c|mAll|tmp
    LocalTensor<float> oUb = pcOBuff_.Get<float>();      // 一段 accum 行
    LocalTensor<float> accUb = pcAccBuff_.Get<float>();  // 累加行
    LocalTensor<OUT_T> outUb = pcOutBuff_.Get<OUT_T>();  // 输出行

    GlobalTensor<float> accumGm = FdAccumGm();
    GlobalTensor<float> lseSumGm = FdLseSumGm();
    GlobalTensor<float> lseMaxGm = FdLseMaxGm();

    SfaPhaseCMerge<OUT_T>(accumGm, lseSumGm, lseMaxGm, attentionOutGm,
                          oUb, accUb, outUb, wUb,
                          nSeg, static_cast<uint32_t>(constInfo.fdRowsTotal),
                          D, R, tokenNum, aivIdx, aivNum, 4U);
}

#endif
