#ifndef asu_miss_pack_sfa_PHASE_C_H
#define asu_miss_pack_sfa_PHASE_C_H

#include "kernel_operator.h"

// ─────────────────────────────────────────────────────────────────────────────
// arch22（Ascend910_93）的 phaseC：把 s2 切核后各段的 partial 结果合并。
//
// 布局（全部 fp32，行 = 全局 head 行 = token*gSize + head）：
//   accumGm : [seg][row][dSize]      （Bmm2FDDataCopyOut 写的 fp32 部分结果）
//   sumGm   : [seg][row]             （段内 softmax 的 Σexp，lseSumFdGm）
//   maxGm   : [seg][row]             （段内 softmax 的 max，lseMaxFdGm）
// 合并公式（与 arch35 的 PhaseCMerge 逐步一致）：
//   mAll = max_n max_n
//   c_n  = exp(max_n - mAll) * sum_n
//   den  = max(Σ c_n, 1e-30)
//   out[row][:] = Σ_n accum_n[row][:] * c_n / den
//
// 注意：arch35 用 VF/MicroAPI（__simd_vf__）写，arch22 没有，这里用经典 intrinsics。
// 这里只处理 AIV；按 token 分片（每个 AIV 领若干 token），token 内 gSize 行串行。
// 656/672 与这里无关：本函数只碰 headDim(=512) 宽的 partial / 输出。
// ─────────────────────────────────────────────────────────────────────────────
template <typename OUT_T>
__aicore__ inline void SfaPhaseCMerge(const GlobalTensor<float> &accumGm,
                                      const GlobalTensor<float> &sumGm,
                                      const GlobalTensor<float> &maxGm,
                                      GlobalTensor<OUT_T> &outGm,
                                      const LocalTensor<float> &oUb,
                                      const LocalTensor<float> &accUb,
                                      const LocalTensor<OUT_T> &outUb,
                                      const LocalTensor<float> &wUb,
                                      uint32_t nSeg, uint32_t rowsTotal, uint32_t dSize,
                                      uint32_t rowsPerTok, uint32_t tokenNum,
                                      uint32_t aivIdx, uint32_t aivNum, uint32_t pcStage)
{
    // 【临时·诊断】分级开关：0=直接返回 1=只搬 lse(GM→UB) 2=+权重 3=+accum 读/合并(不写输出) 4=全量
    if (pcStage == 0U) {
        return;
    }
    if (nSeg <= 1U || rowsPerTok == 0U || dSize == 0U || tokenNum == 0U) {
        return;
    }
    // wUb 分区（单位 float）：max nSeg*R | sum nSeg*R | c nSeg*R | mAll R | tmp R
    const uint32_t R = rowsPerTok;
    LocalTensor<float> maxUb = wUb;
    LocalTensor<float> sumUb = wUb[nSeg * R];
    LocalTensor<float> cUb   = wUb[2U * nSeg * R];
    LocalTensor<float> mAllUb = wUb[3U * nSeg * R];
    LocalTensor<float> tmpUb = wUb[3U * nSeg * R + R];

    for (uint32_t tok = aivIdx; tok < tokenNum; tok += aivNum) {
        const uint64_t rowBase = static_cast<uint64_t>(tok) * static_cast<uint64_t>(R);

        // 1) 把 nSeg 段的 max / sum（R 个连续 float）搬进 UB
        for (uint32_t n = 0; n < nSeg; ++n) {
            const uint64_t off = static_cast<uint64_t>(n) * rowsTotal + rowBase;
            DataCopy(maxUb[n * R], maxGm[off], R);
            DataCopy(sumUb[n * R], sumGm[off], R);
        }
            PipeBarrier<PIPE_ALL>();

        if (pcStage == 1U) {
            continue;
        }

        // 2) mAll = max_n max_n
        Muls(mAllUb, maxUb, 1.0f, R);
        PipeBarrier<PIPE_V>();
        for (uint32_t n = 1U; n < nSeg; ++n) {
            Max(mAllUb, mAllUb, maxUb[n * R], R);
            PipeBarrier<PIPE_V>();
        }
        // 3) c_n = exp(max_n - mAll) * sum_n
        for (uint32_t n = 0U; n < nSeg; ++n) {
            Sub(tmpUb, maxUb[n * R], mAllUb, R);
            PipeBarrier<PIPE_V>();
            Exp(tmpUb, tmpUb, R);
            PipeBarrier<PIPE_V>();
            Mul(cUb[n * R], tmpUb, sumUb[n * R], R);
            PipeBarrier<PIPE_V>();
        }
        // 4) den = Σ c_n（不 clamp：clamp 成 1e-30 后 1/den 会溢出成 inf，0*inf = NaN）
        Muls(tmpUb, cUb, 1.0f, R);
        PipeBarrier<PIPE_V>();
        for (uint32_t n = 1U; n < nSeg; ++n) {
            Add(tmpUb, tmpUb, cUb[n * R], R);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();

        if (pcStage == 2U) {
            continue;
        }

        // 5) 逐行合并（R 行；每行 dSize 个 fp32）
        for (uint32_t r = 0U; r < R; ++r) {
            const float den = tmpUb.GetValue(r);
            if (den <= 1e-20f) {   // 该行所有段都空（lse 预清零后 c_n 恒 0）：输出 0，避免 0/0 与 0*inf
                Duplicate(accUb, 0.0f, dSize);
                PipeBarrier<PIPE_V>();
            } else {
                bool first = true;
                for (uint32_t n = 0U; n < nSeg; ++n) {
                    const float c = cUb.GetValue(n * R + r);
                    const uint64_t off = (static_cast<uint64_t>(n) * rowsTotal + rowBase + r) *
                                         static_cast<uint64_t>(dSize);
                    DataCopy(oUb, accumGm[off], dSize);
            PipeBarrier<PIPE_ALL>();
                    Muls(oUb, oUb, c, dSize);
                    PipeBarrier<PIPE_V>();
                    if (first) {
                        Adds(accUb, oUb, 0.0f, dSize);
                        PipeBarrier<PIPE_V>();
                        first = false;
                    } else {
                        Add(accUb, accUb, oUb, dSize);
                        PipeBarrier<PIPE_V>();
                    }
                    // 本行下一次读 GM 前，确保上一轮 MTE3 已把 UB 读完
            PipeBarrier<PIPE_ALL>();
                }
                Muls(accUb, accUb, 1.0f / den, dSize);
                PipeBarrier<PIPE_V>();
            }
            if (pcStage == 3U) {
                continue;
            }
            if constexpr (sizeof(OUT_T) == sizeof(bfloat16_t)) {
                Cast(outUb, accUb, AscendC::RoundMode::CAST_RINT, dSize);
            } else {
                Cast(outUb, accUb, AscendC::RoundMode::CAST_ROUND, dSize);
            }
            PipeBarrier<PIPE_V>();
            PipeBarrier<PIPE_ALL>();
            DataCopy(outGm[(rowBase + r) * static_cast<uint64_t>(dSize)], outUb, dSize);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

#endif
