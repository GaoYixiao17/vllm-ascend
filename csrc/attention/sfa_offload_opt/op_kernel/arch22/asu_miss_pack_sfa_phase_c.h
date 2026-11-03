#ifndef asu_miss_pack_sfa_PHASE_C_H
#define asu_miss_pack_sfa_PHASE_C_H

#include "kernel_operator.h"

// ─────────────────────────────────────────────────────────────────────────────
// arch22（Ascend910_93）的 phaseC：把 s2 切核后各段的 partial 结果合并。
//
// 布局（全部 fp32，行 = 全局 head 行 = token*gSize + head）：
//   accumGm : [seg][row][dSize]   （Bmm2FDDataCopyOut 写的 fp32 部分结果）
//   sumGm   : [seg][row]          （段内 softmax 的 Σexp，lseSumFdGm）
//   maxGm   : [seg][row]          （段内 softmax 的 max，lseMaxFdGm）
// 合并公式（与 arch35 的 PhaseCMerge、以及本文件旧实现逐步一致）：
//   mAll = max_n max_n ；c_n = exp(max_n - mAll) * sum_n ；den = Σ c_n
//   out[row][:] = Σ_n accum_n[row][:] * c_n / den        （den<=1e-20 ⇒ 输出 0）
//
// ★ 2026-10-31 重写（性能）。旧实现两处结构性浪费，导致 B=1 时 nSeg=4 反比 nSeg=1 慢 10%：
//   1) 按 **token** 切分：`tok = aivIdx; tok < tokenNum; tok += aivNum`，而 tokenNum 只有
//      rowsTotal/gSize（B=1/MTP3 = 4）⇒ 16 个核里只有 4 个干活。现改为按**全局 head 行**切分。
//   2) 逐行、逐段插 `PipeBarrier<PIPE_ALL>`：每核约 640 次全流水排空，且每次只搬 2KB 就排空
//      ⇒ GM→UB 零重叠。现改为 **4-ring 缓冲 + MTE2/V/MTE3 全事件握手**，本文件内**零 PIPE_ALL**。
//
// 同步设计（用户指定：MTE2↔V↔MTE3 都必须 SetFlag/WaitFlag，不要 PIPE_ALL）：
//   · MTE2 → V ：`MTE2_V`，每个 ring 槽 + lse 各一个 id
//   · V → MTE2 ：`V_MTE2`，每个 ring 槽一个 id（槽归还后 MTE2 才能覆写）
//   · V → MTE3 ：`V_MTE3`，输出行组就绪
//   · MTE3 → V ：`MTE3_V`，输出行组归还
//   · V → S    ：`V_S`，c/den 算完后标量才能读
//   · S → V    ：`S_V`，标量系数取好后向量才能用
//   （`S_V`/`V_S` 在 CANN 9.1.0 的 `HardEventAiv` 里存在，dav_c220 的 sync 实现已支持。）
//
// 事件 id：arch22 无 TEventID 成员，全部用字面量；phaseC 在 `pipe->Reset()` 之后执行，
//   主 phase 的 flag 已全部成对 Wait 完毕，下列编号在本 phase 内互斥且唯一。
// ─────────────────────────────────────────────────────────────────────────────
static constexpr uint32_t PC_RING = 4U;   // 4-ring：nSeg=4 时四段可同时在飞

// MTE2 → V：ring 槽 0..3 用 0..3，lse 用 4
#define PC_EV_M2V(b)      (static_cast<int32_t>(b))          /* 0..3 */
#define PC_EV_LSE         (4)
// V → MTE2：ring 槽 0..3 用 0..3
#define PC_EV_V2M2(b)     (static_cast<int32_t>(b))
// 其余各 1 个 id
#define PC_EV_V2M3        (0)
#define PC_EV_M3V         (0)
#define PC_EV_V2S         (0)
#define PC_EV_S2V         (0)

template <typename OUT_T>
__aicore__ inline void SfaPhaseCMerge(const GlobalTensor<float> &accumGm,
                                      const GlobalTensor<float> &sumGm,
                                      const GlobalTensor<float> &maxGm,
                                      GlobalTensor<OUT_T> &outGm,
                                      const LocalTensor<float> &stUb,     // (3*nSeg+2)*GA 个 float
                                      const LocalTensor<float> &accUb,    // G_MAX*dSize
                                      const LocalTensor<float> &ringUb,   // PC_RING*G_MAX*dSize
                                      const LocalTensor<OUT_T> &outUb,    // G_MAX*dSize
                                      uint32_t nSeg, uint32_t rowsTotal, uint32_t dSize,
                                      uint32_t aivIdx, uint32_t aivNum)
{
    constexpr uint32_t G_MAX   = PHASEC_G_MAX;   // 行组上限（= 8，唯一真源在 common.h）
    constexpr uint32_t GA      = 16U;            // lse / 系数区按 16 float(64B) 对齐
    constexpr uint32_t kSegMax = 8U;
    constexpr uint32_t LANES   = 64U;            // 一个 vector repeat 的 fp32 lane 数
    constexpr uint32_t W_STRIDE = G_MAX * 8U;    // 每段系数广播区：G_MAX 行 × 8 lane

    if (nSeg < 2U || nSeg > kSegMax || rowsTotal == 0U || dSize == 0U || aivNum == 0U) {
        return;
    }
    if (dSize > 512U) {          // UB 按 dSize=512 分配（ring 4*G_MAX*512*4B = 64KB）
        return;
    }

    // ── 按全局 head 行切分（乘法优先，避免 64 位除法）──
    // P1：aivNum = 2*usedCoreNum（两个 subblock 都参与），B=1/nSeg=4 时 32 个 AIV 各 8 行。
    const uint32_t rowBeg =
        static_cast<uint32_t>(static_cast<uint64_t>(rowsTotal) * aivIdx / aivNum);
    const uint32_t rowEnd =
        static_cast<uint32_t>(static_cast<uint64_t>(rowsTotal) * (aivIdx + 1U) / aivNum);
    if (rowBeg >= rowEnd) {
        return;
    }

    // stUb 分区（float）：
    //   max nSeg*GA | sum nSeg*GA | c nSeg*GA | mAll GA | tmp GA | invDen GA
    //   | wUb nSeg*W_STRIDE（c_n 的 Brcb 广播） | invUb W_STRIDE（1/den 的 Brcb 广播）
    LocalTensor<float> maxUb    = stUb;
    LocalTensor<float> sumUb    = stUb[nSeg * GA];
    LocalTensor<float> cUb      = stUb[2U * nSeg * GA];
    LocalTensor<float> mAllUb   = stUb[3U * nSeg * GA];
    LocalTensor<float> tmpUb    = stUb[3U * nSeg * GA + GA];
    LocalTensor<float> invDenUb = stUb[3U * nSeg * GA + 2U * GA];
    LocalTensor<float> wUb      = invDenUb[GA];
    LocalTensor<float> invUb    = wUb[nSeg * W_STRIDE];
    // 需求上界静态核账（kSegMax=8, GA=16, G_MAX=8）：(3*8+2)*16 + 8*64 + 64 = 992 float < 2048（8KB）
    static_assert((3U * kSegMax + 2U) * GA + kSegMax * W_STRIDE + W_STRIDE <= 2048U,
                  "phaseC 统计区超出 pcWBuff_(8KB = 2048 float)");

    const int64_t slotStride = static_cast<int64_t>(G_MAX) * static_cast<int64_t>(dSize);

    float invDen[G_MAX];
    bool  zeroRow[G_MAX];
    uint32_t pendSlot[PC_RING];

    bool m3Pending = false;

    for (uint32_t r0 = rowBeg; r0 < rowEnd; r0 += G_MAX) {
        const uint32_t g = ((rowEnd - r0) < G_MAX) ? (rowEnd - r0) : G_MAX;

        // ── 1) lse 预取（2*nSeg 小块，每块 g 个 float）→ MTE2_V ──
        for (uint32_t n = 0U; n < nSeg; ++n) {
            const uint64_t off = static_cast<uint64_t>(n) * rowsTotal + r0;
            DataCopyExtParams lp;
            lp.blockCount = 1U;
            lp.blockLen   = g * static_cast<uint32_t>(sizeof(float));
            lp.srcStride  = 0U;
            lp.dstStride  = 0U;
            DataCopyPadExtParams<float> lpp;
            lpp.isPad        = false;
            lpp.leftPadding  = 0U;
            lpp.rightPadding = 0U;
            lpp.paddingValue = 0.0f;
            DataCopyPad(maxUb[n * GA], maxGm[off], lp, lpp);
            DataCopyPad(sumUb[n * GA], sumGm[off], lp, lpp);
        }
        SetFlag<AscendC::HardEvent::MTE2_V>(PC_EV_LSE);

        // ── 2) 4-ring 灌满：前 min(nSeg, RING) 段一次压进 MTE2，每槽独立 SetFlag ──
        const uint32_t preload = (nSeg < PC_RING) ? nSeg : PC_RING;
        for (uint32_t s = 0U; s < preload; ++s) {
            const uint64_t off = (static_cast<uint64_t>(s) * rowsTotal + r0) * dSize;
            DataCopy(ringUb[static_cast<int64_t>(s) * slotStride], accumGm[off], g * dSize);
            SetFlag<AscendC::HardEvent::MTE2_V>(PC_EV_M2V(s));
        }

        // ── 3) 权重：mAll / c_n / den（g 个 float 上，与旧实现逐条同序）──
        WaitFlag<AscendC::HardEvent::MTE2_V>(PC_EV_LSE);
        Muls(mAllUb, maxUb, 1.0f, g);
        PipeBarrier<PIPE_V>();
        for (uint32_t n = 1U; n < nSeg; ++n) {
            Max(mAllUb, mAllUb, maxUb[n * GA], g);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t n = 0U; n < nSeg; ++n) {
            Sub(tmpUb, maxUb[n * GA], mAllUb, g);
            PipeBarrier<PIPE_V>();
            Exp(tmpUb, tmpUb, g);
            PipeBarrier<PIPE_V>();
            Mul(cUb[n * GA], tmpUb, sumUb[n * GA], g);
            PipeBarrier<PIPE_V>();
        }
        Muls(tmpUb, cUb, 1.0f, g);        // den = c_0（拷贝）
        PipeBarrier<PIPE_V>();
        for (uint32_t n = 1U; n < nSeg; ++n) {
            Add(tmpUb, tmpUb, cUb[n * GA], g);
            PipeBarrier<PIPE_V>();
        }

        // ── 4) V → S：只取 den（c_n **不再走标量** —— P4 把它交给 Brcb 直接广播）──
        //    原实现这里是 64 次 cUb.GetValue()（nSeg*g），每次都要 V 排空，是 merge 里最脏的串行点。
        SetFlag<AscendC::HardEvent::V_S>(PC_EV_V2S);
        WaitFlag<AscendC::HardEvent::V_S>(PC_EV_V2S);
        bool anyZero = false;
        for (uint32_t r = 0U; r < g; ++r) {
            const float den = tmpUb.GetValue(r);
            const bool zr   = (den <= 1e-20f);      // ★ 1e-20 语义保持不变：整行输出精确 0
            zeroRow[r] = zr;
            anyZero    = anyZero || zr;
            // 标量除法**保留**：向量 Reciprocal 不保证与标量 1/x 逐位一致，而它直接乘进输出。
            invDen[r] = zr ? 0.0f : (1.0f / den);
            invDenUb.SetValue(r, invDen[r]);
        }
        SetFlag<AscendC::HardEvent::S_V>(PC_EV_S2V);
        WaitFlag<AscendC::HardEvent::S_V>(PC_EV_S2V);

        // ── 5) 系数广播：c_n（每段 G_MAX 行）与 1/den（1 份）──
        //    Brcb(dst, src, repeatTimes, {1,8})：每个 repeat 读 src 的 8 个 float（32B），
        //    铺成 dst 的 8 个 block（每 block 8 lane 同值）。
        //    消费侧配 src1BlkStride=0 + src1RepStride=1，就得到"每行乘自己的标量"，
        //    一条 Mul/Add 吃 g 行 × 64 列（等价 arch35 的 LoadDist::DIST_BRC_B32）。
        for (uint32_t n = 0U; n < nSeg; ++n) {
            Brcb(wUb[n * W_STRIDE], cUb[n * GA], (g + 7U) / 8U, {1, 8});
        }
        Brcb(invUb, invDenUb, (g + 7U) / 8U, {1, 8});
        PipeBarrier<PIPE_V>();

        // ── 6) 4-ring 消费 + 段累加（P3：行组向量化）───────────────────────────────
        //    改动核心：原来"每段 × 每行"各发 Muls+Add 并各插一个 PIPE_V
        //    （4 段 × 16 行 × 2 条 = 128 条指令 + 128 次排空）；现在"每段 × 每 64 列"一条，
        //    g 行靠 repeatTimes 一次吃完，每段只排空 2 次。
        //    ★ 段累加顺序必须是 s=0,1,2,3（fp32 非结合，改成并行树会破位精确）。
        BinaryRepeatParams rp;      // 给 "数据 × 广播系数"：src1 每个 block 都是同一个标量
        rp.dstBlkStride  = 1U;
        rp.src0BlkStride = 1U;
        rp.src1BlkStride = 0U;                                   // 同一 repeat 内 8 个 block 读同一行系数
        rp.dstRepStride  = static_cast<uint8_t>(dSize / 8U);     // 一行 = dSize/8 个 32B block
        rp.src0RepStride = static_cast<uint8_t>(dSize / 8U);
        rp.src1RepStride = 1U;                                   // 换行时系数前进 1 个 block

        BinaryRepeatParams rpAdd;   // 给 "数据 + 数据"：两边都要按行跨步（不能复用 rp！）
        rpAdd.dstBlkStride  = 1U;
        rpAdd.src0BlkStride = 1U;
        rpAdd.src1BlkStride = 1U;
        rpAdd.dstRepStride  = static_cast<uint8_t>(dSize / 8U);
        rpAdd.src0RepStride = static_cast<uint8_t>(dSize / 8U);
        rpAdd.src1RepStride = static_cast<uint8_t>(dSize / 8U);

        const uint32_t colChunks = dSize / LANES;                // dSize=512 ⇒ 8 个列块
        uint32_t nPend = 0U;
        for (uint32_t s = 0U; s < nSeg; ++s) {
            const uint32_t b = s % PC_RING;
            const int64_t  bBase = static_cast<int64_t>(b) * slotStride;
            WaitFlag<AscendC::HardEvent::MTE2_V>(PC_EV_M2V(b));      // 本槽数据就绪

            // ① 本段全部列块乘权重（就地）
            for (uint32_t j = 0U; j < colChunks; ++j) {
                const int64_t off = bBase + static_cast<int64_t>(j) * LANES;
                Mul(ringUb[off], ringUb[off], wUb[s * W_STRIDE],
                    static_cast<uint64_t>(LANES), static_cast<uint8_t>(g), rp);
            }
            PipeBarrier<PIPE_V>();

            // ② 累加到 acc（首段用 Adds 打底：保留旧实现的 -0 → +0 行为）
            if (s == 0U) {
                Adds(accUb, ringUb[bBase], 0.0f, static_cast<int32_t>(g * dSize));
            } else {
                for (uint32_t j = 0U; j < colChunks; ++j) {
                    const int64_t off = static_cast<int64_t>(j) * LANES;
                    Add(accUb[off], accUb[off], ringUb[bBase + off],
                        static_cast<uint64_t>(LANES), static_cast<uint8_t>(g), rpAdd);
                }
            }
            PipeBarrier<PIPE_V>();

            SetFlag<AscendC::HardEvent::V_MTE2>(PC_EV_V2M2(b));       // 本槽归还
            pendSlot[nPend++] = b;

            const uint32_t nxt = s + PC_RING;
            if (nxt < nSeg) {                                        // 补灌同槽（nSeg<=4 时是死代码）
                WaitFlag<AscendC::HardEvent::V_MTE2>(PC_EV_V2M2(b));
                --nPend;                                             // 该槽已回收
                const uint64_t off = (static_cast<uint64_t>(nxt) * rowsTotal + r0) * dSize;
                DataCopy(ringUb[bBase], accumGm[off], g * dSize);
                SetFlag<AscendC::HardEvent::MTE2_V>(PC_EV_M2V(b));
            }
        }
        for (uint32_t i = 0U; i < nPend; ++i) {                       // 归还令牌成对回收
            WaitFlag<AscendC::HardEvent::V_MTE2>(PC_EV_V2M2(pendSlot[i]));
        }

        // ── 7) 归一化（P3：行组一次乘完）+ Cast + 整组一次写出（V → MTE3 → V） ──
        if (m3Pending) {
            WaitFlag<AscendC::HardEvent::MTE3_V>(PC_EV_M3V);          // 上一组 MTE3 已读完 outUb
            m3Pending = false;
        }
        // 全空行必须输出**精确 0**（-0 会 Cast 成 0x8000，破坏位精确）⇒ 保留 Duplicate，
        // 但收进 anyZero 罕见路径：正常输入恒 false，等于零成本（原来无条件 16 次标量分支 + 16 次排空）。
        if (anyZero) {
            for (uint32_t r = 0U; r < g; ++r) {
                if (zeroRow[r]) {
                    Duplicate(accUb[static_cast<int64_t>(r) * dSize], 0.0f, dSize);
                }
            }
            PipeBarrier<PIPE_V>();
        }
        // 每行乘 1/den：一条 Mul 吃 g 行 × 64 列（原来 16 条 Muls + 16 次排空）
        for (uint32_t j = 0U; j < colChunks; ++j) {
            const int64_t off = static_cast<int64_t>(j) * LANES;
            Mul(accUb[off], accUb[off], invUb,
                static_cast<uint64_t>(LANES), static_cast<uint8_t>(g), rp);
        }
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(OUT_T) == sizeof(bfloat16_t)) {
            Cast(outUb, accUb, AscendC::RoundMode::CAST_RINT, g * dSize);
        } else {
            Cast(outUb, accUb, AscendC::RoundMode::CAST_ROUND, g * dSize);
        }
        SetFlag<AscendC::HardEvent::V_MTE3>(PC_EV_V2M3);
        WaitFlag<AscendC::HardEvent::V_MTE3>(PC_EV_V2M3);
        DataCopy(outGm[static_cast<uint64_t>(r0) * dSize], outUb, g * dSize);
        SetFlag<AscendC::HardEvent::MTE3_V>(PC_EV_M3V);
        m3Pending = true;
    }

    if (m3Pending) {
        WaitFlag<AscendC::HardEvent::MTE3_V>(PC_EV_M3V);              // 尾部回收
    }
}

#endif
