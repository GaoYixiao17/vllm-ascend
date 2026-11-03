#ifndef asu_miss_pack_sfa_COMMON_H
#define asu_miss_pack_sfa_COMMON_H

#include "kernel_operator.h"
#include "adv_api/matmul_intf.h"
#include "adv_api/matrix/matmul/tiling.h"
#include "../asu_kv_core/asu_mtp_geometry.h"

using namespace AscendC;

// ── phaseC 总开关（kernel / vector 共用的唯一真源）─────────────────────────────
// host 侧 op_host/sfa_offload_opt_tiling.cpp 的 `kEnablePhaseC` 必须与本值一致。
// false ⇒ nSeg 恒 1，phaseC 的三段（lse 预清零 / SyncAll<false> / Reset+合并）以及
//         s2 切核全部在编译期消失，phaseB 与 fused_lookup_kvgather_sfa 的 phaseB 逐行等价。
// true  ⇒ 恢复 s2 切核 + phaseC 合并。
// 实测（A3/910_93、MTP3、fp16、head64、index128K、hit0.9、msprof Task Duration p50）：
//   关闭 phaseC 并对齐 FUSED 骨架后 B=1/3/8/12/16/32/64 = 82.8/88.9/155.6/186.0/267.7/540.2/982.6 µs，
//   相对上一版（139.3/152.3/241.8/252.9/366.4/731.4/1319.2）全线下降 26%~42%。
//   而同一 B=1 下 nSeg=1/2/4 = 124.0/134.9/139.8 µs（旧版）⇒ 切核在当时是负收益。
constexpr bool ASU_ENABLE_PHASE_C = true;

// ── phaseC merge 的**行组大小**（唯一真源，2026-10-31 P1）──────────────────────────
// merge 按全局 head 行切核后，每个 AIV 一次处理 PC_G_MAX 行。
//   phase_c.h 的 G_MAX 与 InitPhaseCBuffers 的四块字节数**都必须**由它派生，
//   否则 UB 分配与循环上界脱钩 ⇒ 越界（静默错值，不 Trap）。
// 取 8 的理由：P1 让 merge 用满 2*usedCoreNum 个 AIV（B=1/nSeg=4 时 32 个），
//   每 AIV 分到 fdRowsTotal/32 = 8 行（B=1/MTP3: 256/32），正好一组做完；
//   同时 UB 从 188,416B 降到 98,304B，给后续向量化留余量。
constexpr uint32_t PHASEC_G_MAX = 8U;

namespace sfa_compat {
constexpr uint32_t INIT_OUTPUT_TILE_ELEMS = 1024U;

template <typename T>
__aicore__ inline void InitOutput(const GlobalTensor<T> &dstGm, const uint64_t count, const T val)
{
    if ASCEND_IS_AIC {
        return;
    }
    if (count == 0UL) {
        return;
    }
    TPipe pipe;
    TBuf<TPosition::VECIN> tmpBuf;
    pipe.InitBuffer(tmpBuf, INIT_OUTPUT_TILE_ELEMS * sizeof(T));
    LocalTensor<T> ub = tmpBuf.Get<T>();
    Duplicate(ub, val, INIT_OUTPUT_TILE_ELEMS);
    PipeBarrier<PIPE_V>();
    uint64_t done = 0UL;
    while (done < count) {
        const uint64_t remain = count - done;
        const uint32_t n = static_cast<uint32_t>(remain >= INIT_OUTPUT_TILE_ELEMS ?
                                                 INIT_OUTPUT_TILE_ELEMS : remain);
        if (n == INIT_OUTPUT_TILE_ELEMS) {
            DataCopy(dstGm[done], ub, n);
        } else {
            DataCopyExtParams extParams;
            extParams.blockCount = 1U;
            extParams.blockLen = static_cast<uint32_t>(n * sizeof(T));
            extParams.srcStride = 0U;
            extParams.dstStride = 0U;
            DataCopyPad(dstGm[done], ub, extParams);
        }
        done += n;
    }
}
}

constexpr SoftmaxConfig SFA_SOFTMAX_FLASHV2_CFG_WITHOUT_BRC = {false, 0, 0, SoftmaxMode::SOFTMAX_OUTPUT_WITHOUT_BRC};

enum class SFA_LAYOUT
{
    BSND = 0,
    TND = 1,
    PA_BSND = 2,
};

// KVIN_T：外部 packed KV 行的元素类型（量化档 = int8_t，1B）。默认取 KV_T，
// 因此不带第 8 个实参的老实例化行为完全不变（kvQuant=false，所有 if constexpr 分支不实例化）。
// 注意：KV_T 必须恒为「反量化之后的 2B 类型」（cube/L1 与 MERGE_REC_* 的全部 sizeof(KV_T) 依赖它），
// 禁止把 KV_T 改成 1B 来"统一类型"。
template <typename Q_T, typename KV_T, typename OUT_T, const bool FLASH_DECODE = false,
	  SFA_LAYOUT LAYOUT_T = SFA_LAYOUT::BSND, SFA_LAYOUT KV_LAYOUT_T = SFA_LAYOUT::BSND,
          const int TEMPLATE_MODE = C_TEMPLATE, typename KVIN_T = KV_T, typename... Args>
struct SFAType {
    using queryType = Q_T;
    using kvType = KV_T;
    using kvInType = KVIN_T;
    using outputType = OUT_T;
    static constexpr bool kvQuant = (sizeof(KVIN_T) != sizeof(KV_T));
    static constexpr bool flashDecode = FLASH_DECODE;
    static constexpr SFA_LAYOUT layout = LAYOUT_T;
    static constexpr SFA_LAYOUT kvLayout = KV_LAYOUT_T;
    static constexpr int templateMode = TEMPLATE_MODE;
    static constexpr bool pageAttention = (KV_LAYOUT_T == SFA_LAYOUT::PA_BSND);
};

template <typename T> __aicore__ inline T SFAAlign(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd) - 1) / (rnd) * (rnd)));
}

template <typename T1, typename T2> __aicore__ inline T1 Min(T1 a, T2 b)
{
    return (a > b) ? (b) : (a);
}

template <typename T> __aicore__ inline size_t BlockAlign(size_t s)
{
    if constexpr (IsSameType<T, int4b_t>::value) {
        return (s + 63) / 64 * 64;
    }
    size_t n = (32 / sizeof(T));
    return (s + n - 1) / n * n;
}

struct RunInfo {
    uint32_t loop;
    uint32_t bIdx;
    uint32_t gIdx;
    uint32_t s1Idx;
    uint32_t s2Idx;
    uint32_t bn2IdxInCurCore;
    uint32_t curSInnerLoopTimes;
    uint64_t tndBIdxOffsetForQ;
    uint64_t tndBIdxOffsetForKV;
    uint64_t tensorAOffset;
    uint64_t tensorBOffset;
    uint64_t tensorARopeOffset;
    uint64_t tensorBRopeOffset;
    uint64_t attenOutOffset;
    uint64_t attenMaskOffset;
    uint64_t topKBaseOffset;
    uint32_t actualSingleProcessSInnerSize;
    uint32_t actualSingleProcessSInnerSizeAlign;
    bool isFirstSInnerLoop;
    bool isChangeBatch;
    uint32_t s2BatchOffset;
    uint32_t gSize;
    uint32_t s1Size;
    uint32_t s2Size;
    uint32_t mSize;
    uint32_t mSizeV;
    uint32_t mSizeVStart;
    uint32_t tndIsS2SplitCore;
    uint32_t tndCoreStartKVSplitPos;
    bool isBmm2Output;
    bool isValid = false;

    static constexpr uint32_t n2Idx = 0;
    uint64_t actS1Size = 1;
    uint64_t curActualSeqLenOri = 0ULL;

    uint32_t gS1Idx;
    uint64_t actS2Size = 1;
    uint32_t actMBaseSize;
    bool isLastS2Loop;
    int32_t nextTokensPerBatch = 0;
    int64_t threshold;
    uint32_t curTopKIdx = 0;
    uint64_t curOffsetInSparseBlock = 0;
};

struct ConstInfo {
    static constexpr uint32_t SFA_SYNC_MODE2 = 2;
    static constexpr uint32_t BUFFER_SIZE_BYTE_32B = 32;
    static constexpr uint32_t BUFFER_SIZE_BYTE_64B = 64;
    static constexpr uint32_t BUFFER_SIZE_BYTE_256B = 256;
    static constexpr uint32_t BUFFER_SIZE_BYTE_512B = 512;
    static constexpr uint32_t BUFFER_SIZE_BYTE_1K = 1024;
    static constexpr uint32_t BUFFER_SIZE_BYTE_2K = 2048;
    static constexpr uint32_t BUFFER_SIZE_BYTE_4K = 4096;
    static constexpr uint32_t BUFFER_SIZE_BYTE_8K = 8192;
    static constexpr uint32_t BUFFER_SIZE_BYTE_16K = 16384;
    static constexpr uint32_t BUFFER_SIZE_BYTE_32K = 32768;
    static constexpr float FLOAT_ZERO = 0;
    static constexpr float FLOAT_MAX = 3.402823466e+38F;

    uint32_t preLoadNum = 0U;
    uint32_t nBufferMBaseSize = 0U;
    uint32_t syncV1NupdateC2 = 0U;
    uint32_t syncV0C1 = 0U;
    uint32_t syncC1V1 = 0U;
    uint32_t syncV1C2 = 0U;
    uint32_t syncC2V2 = 0U;
    uint32_t syncC2V1 = 0U;

    uint32_t mmResUbSize = 0U;
    uint32_t vec1ResUbSize = 0U;
    uint32_t bmm2ResUbSize = 0U;
    uint64_t batchSize = 0ULL;
    uint64_t gSize = 0ULL;
    uint64_t qHeadNum = 0ULL;
    uint64_t kvHeadNum;
    uint64_t headDim;
    uint64_t headDimRope;
    // packed Q 的 head 行距（= headDim + headDimRope）。Q 是 [T, gSize, 576] 单平面打包，
    // 与 kvMergeGm_ 的「nope 平面 / rope 平面」两平面布局不同，禁止混用 headDim。
    uint64_t qRowStride = 0ULL;

    // ── FD（s2 切核）相关 ────────────────────────────────────────────────────────
    // segId：本核负责的 s2 段号（0..splitKVNum-1）；fdRowsTotal：FD partial 布局里每段的
    // 全局 head 行数（= T * gSize）。两者一起决定 accumOut / lse 的 [seg][row] 寻址。
    uint32_t segId = 0U;
    uint64_t fdRowsTotal = 0ULL;
    // host 下发的 cluster 总数（phaseC 按它分片；usedCoreNum 会被 InitCalcParamsEach 改小，不能用）
    uint32_t coreNumTotal = 0U;
    uint64_t kvSeqSize = 0ULL;
    uint64_t qSeqSize = 1ULL;
    int64_t kvCacheBlockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint32_t splitKVNum = 0U;
    SFA_LAYOUT outputLayout;
    uint32_t sparseMode = 0;
    int64_t preTokens = INT64_MAX;
    int64_t nextTokens = INT64_MAX;
    uint32_t attentionMode = 2;
    bool returnSoftmaxLse = false;
    bool needInit = false;

    uint32_t actualCombineLoopSize = 0U;
    uint64_t combineLseOffset = 0ULL;
    uint64_t combineAccumOutOffset = 0ULL;

    uint32_t actualLenDimsQ = 0U;
    uint32_t actualLenDimsKV = 0U;

    uint32_t s2Start = 0U;
    uint32_t s2End = 0U;

    uint32_t bN2Start = 0U;
    uint32_t bN2End = 0U;
    uint32_t gS1Start = 0U;
    uint32_t gS1End = 0U;

    uint32_t tndFDCoreArrLen = 0U;
    uint32_t coreStartKVSplitPos = 0U;

    uint32_t mBaseSize = 1ULL;
    uint32_t s2BaseSize = 1ULL;

    int64_t sparseBlockSize = 0;
    uint32_t sparseBlockCount = 0;

};

struct MSplitInfo {
    uint32_t nBufferIdx = 0U;
    uint32_t nBufferStartM = 0U;
    uint32_t nBufferDealM = 0U;
    uint32_t vecStartM = 0U;
    uint32_t vecDealM = 0U;
};

#endif
