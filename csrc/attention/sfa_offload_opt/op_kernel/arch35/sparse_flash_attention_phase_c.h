#ifndef SPARSE_FLASH_ATTENTION_PHASE_C_MLA_H
#define SPARSE_FLASH_ATTENTION_PHASE_C_MLA_H

#include "kernel_operator.h"
#include "sparse_flash_attention_common_arch35.h"
#include "util_regbase.h"

namespace BaseApi {

constexpr uint16_t PHASEC_D       = 512;
constexpr uint16_t PHASEC_DREP    = 64;
constexpr uint16_t PHASEC_DLOOPS  = PHASEC_D / PHASEC_DREP;
constexpr uint16_t PHASEC_ROWS    = 64;

template <SFA_LAYOUT L, typename CI>
__aicore__ inline int64_t PhaseCLseElems(const CI &ci)
{
    if constexpr (L == SFA_LAYOUT::TND) {
        return ci.s1Size * ci.gSize;
    } else {
        return static_cast<int64_t>(ci.bSize) * ci.s1Size * ci.gSize;
    }
}

template <SFA_LAYOUT L, typename CI>
__aicore__ inline int64_t PhaseCOutElems(const CI &ci)
{
    return PhaseCLseElems<L>(ci) * ci.dSizeV;
}

__aicore__ inline uint32_t PhaseCSegIdx(uint32_t aivIdx, int64_t gSize, uint32_t n)
{
    return SfaSegIdxOfN(aivIdx >> 1U, gSize, n);
}

template <SFA_LAYOUT L, typename CI>
__aicore__ inline __gm__ float *PhaseCOutPtr(__gm__ uint8_t *base, const CI &ci, int64_t elemOff, uint32_t n)
{
    const int64_t seg = static_cast<int64_t>(PhaseCSegIdx(ci.aivIdx, ci.gSize, n));
    return reinterpret_cast<__gm__ float *>(base) + seg * PhaseCOutElems<L>(ci) + elemOff;
}

template <SFA_LAYOUT L, typename CI>
__aicore__ inline __gm__ float *PhaseCMaxPtr(__gm__ uint8_t *base, const CI &ci, int64_t lseOff, uint32_t n)
{
    const int64_t seg = static_cast<int64_t>(PhaseCSegIdx(ci.aivIdx, ci.gSize, n));
    return reinterpret_cast<__gm__ float *>(base) + static_cast<int64_t>(n) * PhaseCOutElems<L>(ci) +
           seg * PhaseCLseElems<L>(ci) + lseOff;
}

template <SFA_LAYOUT L, typename CI>
__aicore__ inline __gm__ float *PhaseCSumPtr(__gm__ uint8_t *base, const CI &ci, int64_t lseOff, uint32_t n)
{
    return PhaseCMaxPtr<L>(base, ci, lseOff, n) + static_cast<int64_t>(n) * PhaseCLseElems<L>(ci);
}

template <uint32_t nSeg>
__simd_vf__ inline void PhaseCWeightVF(__ubuf__ float *mUb, __ubuf__ float *sUb,
                                       __ubuf__ float *cUb, __ubuf__ float *denUb)
{
    using namespace MicroAPI;
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> vMax;
    RegTensor<float> vM;
    RegTensor<float> vT;
    RegTensor<float> vS;
    RegTensor<float> vDen;
    RegTensor<float> vTiny;

    LoadAlign<float, LoadDist::DIST_NORM>(vMax, mUb);
    for (uint16_t i = 1; i < nSeg; ++i) {
        LoadAlign<float, LoadDist::DIST_NORM>(vM, mUb + i * PHASEC_ROWS);
        Max(vMax, vMax, vM, pregAll);
    }
    Duplicate(vDen, 0.0f);
    for (uint16_t i = 0; i < nSeg; ++i) {
        LoadAlign<float, LoadDist::DIST_NORM>(vS, sUb + i * PHASEC_ROWS);
#if (SFA_PHASEC_DIAG_WMODE == 2)
        Duplicate(vT, 1.0f);
#elif (SFA_PHASEC_DIAG_WMODE == 1)
        Duplicate(vT, 1.0f);
        Mul(vT, vT, vS, pregAll);
#else
        LoadAlign<float, LoadDist::DIST_NORM>(vM, mUb + i * PHASEC_ROWS);
        Sub(vT, vM, vMax, pregAll);
        Exp(vT, vT, pregAll);
        Mul(vT, vT, vS, pregAll);
#endif
        StoreAlign<float, StoreDist::DIST_NORM_B32>(cUb + i * PHASEC_ROWS, vT, pregAll);
        Add(vDen, vDen, vT, pregAll);
    }

    Duplicate(vTiny, 1e-30f);
    Max(vDen, vDen, vTiny, pregAll);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(denUb, vDen, pregAll);
}

template <uint32_t nSeg>
__simd_vf__ inline void PhaseCAccumVF(__ubuf__ float *oUb, __ubuf__ float *cUb, __ubuf__ float *denUb,
                                      __ubuf__ float *accUb, const uint16_t rows, const uint16_t oStride)
{

    static_assert((nSeg == 1) || (nSeg == 2) || (nSeg == 4), "phaseC 只支持 N in {1,2,4}");
    using namespace MicroAPI;
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> vC0;
    RegTensor<float> vC1;
    RegTensor<float> vC2;
    RegTensor<float> vC3;
    RegTensor<float> vDen;
    RegTensor<float> vA;
    RegTensor<float> vB;

    if constexpr (nSeg < 4) {
        for (uint16_t r = 0; r < rows; ++r) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(vC0, cUb + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(vDen, denUb + r);
            if constexpr (nSeg == 2) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(vC1, cUb + PHASEC_ROWS + r);
            }
            for (uint16_t j = 0; j < PHASEC_DLOOPS; ++j) {
                const uint16_t off = j * PHASEC_DREP;
                LoadAlign<float, LoadDist::DIST_NORM>(vA, oUb + r * PHASEC_D + off);
                Mul(vA, vA, vC0, pregAll);
                if constexpr (nSeg == 2) {
                    LoadAlign<float, LoadDist::DIST_NORM>(vB, oUb + (oStride + r) * PHASEC_D + off);
                    Mul(vB, vB, vC1, pregAll);
                    Add(vA, vA, vB, pregAll);
                }
                Div(vA, vA, vDen, pregAll);
                StoreAlign<float, StoreDist::DIST_NORM_B32>(accUb + r * PHASEC_D + off, vA, pregAll);
            }
        }
        return;
    }

    for (uint16_t r = 0; r < rows; ++r) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(vC0, cUb + r);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(vC1, cUb + PHASEC_ROWS + r);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(vC2, cUb + 2 * PHASEC_ROWS + r);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(vC3, cUb + 3 * PHASEC_ROWS + r);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(vDen, denUb + r);
        for (uint16_t j = 0; j < PHASEC_DLOOPS; ++j) {
            const uint16_t off = j * PHASEC_DREP;
            LoadAlign<float, LoadDist::DIST_NORM>(vA, oUb + r * PHASEC_D + off);
            Mul(vA, vA, vC0, pregAll);
            LoadAlign<float, LoadDist::DIST_NORM>(vB, oUb + (oStride + r) * PHASEC_D + off);
            Mul(vB, vB, vC1, pregAll);
            Add(vA, vA, vB, pregAll);
            LoadAlign<float, LoadDist::DIST_NORM>(vB, oUb + (2 * oStride + r) * PHASEC_D + off);
            Mul(vB, vB, vC2, pregAll);
            Add(vA, vA, vB, pregAll);
            LoadAlign<float, LoadDist::DIST_NORM>(vB, oUb + (3 * oStride + r) * PHASEC_D + off);
            Mul(vB, vB, vC3, pregAll);
            Add(vA, vA, vB, pregAll);
            Div(vA, vA, vDen, pregAll);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(accUb + r * PHASEC_D + off, vA, pregAll);
        }
    }
}

template <typename OUT_T, SFA_LAYOUT L, uint32_t N, typename CI>

__aicore__ inline void PhaseCMerge(__gm__ uint8_t *wsBase, const GlobalTensor<OUT_T> &outGm, const CI &ci,
                                   uint32_t aivNumIn)
{
    if (wsBase == nullptr) {
        return;
    }
    const int64_t lseElems = PhaseCLseElems<L>(ci);
    const int64_t outElems = lseElems * ci.dSizeV;
    const uint32_t aivNum = (aivNumIn != 0U) ? aivNumIn
                                             : (CV_RATIO * static_cast<uint32_t>(GetBlockNum()));
    const uint32_t aivIdx = ci.aivIdx;

    TPipe pcPipe;
    LocalTensor<OUT_T> dbgT;
    TBuf<TPosition::VECCALC> dbgBuf;
#if (SFA_PHASEC_DIAG_DUMP == 1)
    if ((aivIdx == 0U) && (ci.subBlockIdx == 0U)) {
        pcPipe.InitBuffer(dbgBuf, 64);
        dbgT = dbgBuf.Get<OUT_T>();
        dbgT.SetValue(0, static_cast<OUT_T>(100));
        dbgT.SetValue(1, static_cast<OUT_T>(aivIdx));
        dbgT.SetValue(2, static_cast<OUT_T>(aivNum));
        dbgT.SetValue(3, static_cast<OUT_T>(lseElems));
        dbgT.SetValue(4, static_cast<OUT_T>(ci.bN2Start));
        dbgT.SetValue(5, static_cast<OUT_T>(ci.bN2End));
        dbgT.SetValue(6, static_cast<OUT_T>(ci.s1Size));
        dbgT.SetValue(7, static_cast<OUT_T>(ci.bSize));
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams dpe;
        dpe.blockCount = 1;
        dpe.blockLen = static_cast<uint32_t>(8 * sizeof(OUT_T));
        dpe.srcStride = 0;
        dpe.dstStride = 0;
        DataCopyPad(outGm[0], dbgT, dpe);
        PipeBarrier<PIPE_ALL>();
    }
#endif

    if (lseElems <= 0) {
        return;
    }
    if ((aivNum == 0U) || (aivIdx >= aivNum)) {
        return;
    }

    constexpr int64_t PHASEC_ROW_ALIGN = 8;
    int64_t perAiv = (lseElems + static_cast<int64_t>(aivNum) - 1) / static_cast<int64_t>(aivNum);
    perAiv = (perAiv + PHASEC_ROW_ALIGN - 1) / PHASEC_ROW_ALIGN * PHASEC_ROW_ALIGN;
    const int64_t r0 = static_cast<int64_t>(aivIdx) * perAiv;
    if (r0 >= lseElems) {
        return;
    }
    int64_t myRows = lseElems - r0;
    if (myRows > perAiv) {
        myRows = perAiv;
    }

    __gm__ float *pO   = reinterpret_cast<__gm__ float *>(wsBase);
    __gm__ float *pMax = pO + N * outElems;
    __gm__ float *pSum = pMax + N * lseElems;

    uint32_t chunk = PHASEC_ROWS;
    if (myRows < static_cast<int64_t>(chunk)) {
        chunk = static_cast<uint32_t>(myRows);
    }

    TBuf<TPosition::VECCALC> oBuf;
    TBuf<TPosition::VECCALC> accBuf;
    TBuf<TPosition::VECCALC> outBuf;
    TBuf<TPosition::VECCALC> mBuf;
    TBuf<TPosition::VECCALC> sBuf;
    TBuf<TPosition::VECCALC> cBuf;
    TBuf<TPosition::VECCALC> denBuf;
    pcPipe.InitBuffer(oBuf, static_cast<uint32_t>(N) * chunk * PHASEC_D * sizeof(float));
    pcPipe.InitBuffer(accBuf, chunk * PHASEC_D * sizeof(float));
    pcPipe.InitBuffer(outBuf, chunk * PHASEC_D * sizeof(OUT_T));
    pcPipe.InitBuffer(mBuf, static_cast<uint32_t>(N) * PHASEC_ROWS * sizeof(float));
    pcPipe.InitBuffer(sBuf, static_cast<uint32_t>(N) * PHASEC_ROWS * sizeof(float));
    pcPipe.InitBuffer(cBuf, static_cast<uint32_t>(N) * PHASEC_ROWS * sizeof(float));
    pcPipe.InitBuffer(denBuf, PHASEC_ROWS * sizeof(float));

    LocalTensor<float> oT   = oBuf.Get<float>();
    LocalTensor<float> accT = accBuf.Get<float>();
    LocalTensor<OUT_T> outT = outBuf.Get<OUT_T>();
    LocalTensor<float> mT   = mBuf.Get<float>();
    LocalTensor<float> sT   = sBuf.Get<float>();
    LocalTensor<float> cT   = cBuf.Get<float>();
    LocalTensor<float> denT = denBuf.Get<float>();

    GlobalTensor<float> maxGm;
    GlobalTensor<float> sumGm;
    maxGm.SetGlobalBuffer(pMax);
    sumGm.SetGlobalBuffer(pSum);

    DataCopyPadExtParams<float> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;

    for (int64_t done = 0; done < myRows; done += static_cast<int64_t>(chunk)) {
        int64_t rows = myRows - done;
        if (rows > static_cast<int64_t>(chunk)) {
            rows = static_cast<int64_t>(chunk);
        }
        const uint16_t rn = static_cast<uint16_t>(rows);
        const int64_t base = r0 + done;

        DataCopyExtParams sp;
        sp.blockCount = 1;
        sp.blockLen = static_cast<uint32_t>(rows * 4);
        sp.srcStride = 0;
        sp.dstStride = 0;
        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
            DataCopyPad(mT[static_cast<int64_t>(i) * PHASEC_ROWS],
                        maxGm[static_cast<int64_t>(i) * lseElems + base], sp, padParams);
            DataCopyPad(sT[static_cast<int64_t>(i) * PHASEC_ROWS],
                        sumGm[static_cast<int64_t>(i) * lseElems + base], sp, padParams);
        }

        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
            GlobalTensor<float> g;
            g.SetGlobalBuffer(pO + static_cast<int64_t>(i) * outElems + base * ci.dSizeV);
            DataCopy(oT[static_cast<int64_t>(i) * chunk * PHASEC_D], g, static_cast<uint32_t>(rows * ci.dSizeV));
        }
        PipeBarrier<PIPE_ALL>();

        PhaseCWeightVF<N>((__ubuf__ float *)mT.GetPhyAddr(), (__ubuf__ float *)sT.GetPhyAddr(),
                                     (__ubuf__ float *)cT.GetPhyAddr(), (__ubuf__ float *)denT.GetPhyAddr());
        PipeBarrier<PIPE_V>();
        PhaseCAccumVF<N>((__ubuf__ float *)oT.GetPhyAddr(), (__ubuf__ float *)cT.GetPhyAddr(),
                                    (__ubuf__ float *)denT.GetPhyAddr(), (__ubuf__ float *)accT.GetPhyAddr(),
                                    rn, static_cast<uint16_t>(chunk));
        PipeBarrier<PIPE_V>();

        // bf16 输出必须 CAST_RINT（就近偶舍入），否则有系统性偏置；fp16 保持 CAST_ROUND 以逐位不变
        if constexpr (IsSameType<OUT_T, bfloat16_t>::value) {
            Cast(outT, accT, RoundMode::CAST_RINT, static_cast<uint32_t>(rows * ci.dSizeV));
        } else {
            Cast(outT, accT, RoundMode::CAST_ROUND, static_cast<uint32_t>(rows * ci.dSizeV));
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams op;
        op.blockCount = static_cast<uint16_t>(rows);
        op.blockLen = static_cast<uint32_t>(ci.dSizeV * sizeof(OUT_T));
        op.srcStride = 0;
        op.dstStride = static_cast<uint32_t>(ci.attentionOutStride);
        DataCopyPad(outGm[base * ci.dSizeV], outT, op);
        PipeBarrier<PIPE_ALL>();
    }

#if (SFA_PHASEC_DIAG_DUMP == 1)

    if ((ci.aivIdx == 0U) && (ci.subBlockIdx == 0U)) {
        dbgT.SetValue(0, static_cast<OUT_T>(200));
        dbgT.SetValue(1, static_cast<OUT_T>(myRows));
        dbgT.SetValue(2, static_cast<OUT_T>(sT.GetValue(0)));
        dbgT.SetValue(3, static_cast<OUT_T>(cT.GetValue(0)));
        dbgT.SetValue(4, static_cast<OUT_T>(chunk));
        dbgT.SetValue(5, static_cast<OUT_T>(aivNum));
        dbgT.SetValue(6, static_cast<OUT_T>(lseElems));
        dbgT.SetValue(7, static_cast<OUT_T>(ci.subBlockIdx));
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams dp;
        dp.blockCount = 1;
        dp.blockLen = static_cast<uint32_t>(8 * sizeof(OUT_T));
        dp.srcStride = 0;
        dp.dstStride = 0;
        DataCopyPad(outGm[0], dbgT, dp);
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

}
#endif
