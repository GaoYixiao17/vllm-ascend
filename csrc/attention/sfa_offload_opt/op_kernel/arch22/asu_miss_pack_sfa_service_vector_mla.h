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

// ── int8 反量化第 ④ 段（scale 广播乘）的几何方案，仅用于 bisect，定版后删掉分支 ──
//   2 = 每组 1 条、repeat=行数（4 条/槽）    ← 首选（手册 Mul 页样例同构）
//   1 = 每行 1 条、repeat=组数（16 条/槽）   ← 次选
//   0 = 每行每组 1 条（64 条/槽）            ← 历史写法，回退对照
#ifndef KVQ_MUL_MODE
#define KVQ_MUL_MODE 2
#endif
// ── int8 scale gather（staging 每行抠 32B）的取法，同样只用于 bisect ──
//   1 = 一条高维 DataCopy，srcStride=21（照抄 C8，按"步长"语义）
//   2 = 一条高维 DataCopy，srcStride=20（按"间隔/gap"语义）
//   0 = 逐行 16 条（历史写法，回退对照）
#ifndef KVQ_SCALE_GATHER
#define KVQ_SCALE_GATHER 2
#endif
// ── 性能解剖探针（每次只开一个，测完即还原）────────────────────────────
//   1 = 跳过 MergeKv 开头的 oq 重搬（8KB + MTE2_S 排空）
//   2 = 跳过 miss 行回填 host 池
#ifndef KVQ_PROBE
#define KVQ_PROBE 0
#endif
// ── hit 游程合批（blockCount=N 连续 DMA）。⚠ 实测 B=64 反而 +146µs（1441 vs 1295）：
//   mte2 并非"每条固定成本"主导——大块搬运破坏 MTE2/V 重叠节奏，且 peek 的逐行 int16
//   标量读让 scalar +127。**保持关闭（0）**；对合批（blockCount=2）已是甜点。仅留档。
#ifndef KVQ_RUNBATCH
#define KVQ_RUNBATCH 0
#endif
// ── P7 性能探针（已测完）：1 = 全部 miss 行无条件走普通 DataCopy。
//   实测（2026-11-02，B=64 卡1）：wall 1293.3/1289.8 vs p34 1253.7/1252.4（更慢 ~40µs），
//   aiv_mte2 923.0 vs Pad 版 894.2（反而更高）⇒ 普通 DataCopy 对 16B 对齐源址没有任何
//   性能优势（硬件按对齐边界处理，并不更快）。与 P6 合并终裁：Pad/plain 指令变体
//   与 mte2 差距无关，672B 短 burst 固定成本是唯一成因。保持 0（生产走 Pad 版）。
#ifndef KVQ_COPYALL
#define KVQ_COPYALL 0
#endif
// ── P8 行宽实验：1 = dest 行宽 672→1024B（hit=100% 下测 DMA 字节经济性；数值不改语义，
//   pad 区不消费；host 测试器需同步 ROW_DST=1024）。测完还原 0。
#ifndef KVQ_ROW1024
#define KVQ_ROW1024 0
#endif
// ── oq 越界定位（哨兵法）：1 = 在 oq 行（8KB）前后各放一段魔数，MergeKv 读侧校验 ──
//   哨兵区直接用 srcBlkRowBuff_ 的头尾（它紧邻 asuSrcAuxBuff_ 之后分配）。
//   更直接：魔数写进 asuSrcTokRowUb_ 的首尾 16 项（重搬后立即写，读前校验）——
//   但这会把"踩 oq"与"踩哨兵"混在一起。改为：用 GM 比对（DbgDump 在 host 侧做）。
#ifndef KVQ_OQSENTRY
#define KVQ_OQSENTRY 0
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

    // ── route 窗口注入：**每个 token 行 preload 之前**调用一次（仅 AIV）──────────────
    // base/len 单位 = topk 项。调用方（kernel 的 AsuUpdateRouteWin）算出的
    //   base = s2Beg * s2BaseSize / sparseBlockSize、len = (s2End - s2Beg) * s2BaseSize / sparseBlockSize。
    // len<=0（本核分管段为空，如 topk 段数 < nSeg）兜底为 1 个 s2BaseSize，保证搬运算合法；
    //   这种 token 的 s2LoopTimes=0 ⇒ 不会进 MergeKv，兜底的窗口内容不会被消费。
    __aicore__ inline void AsuSetRouteWin(int64_t base, int64_t len)
    {
        if (len <= 0) {
            base = 0;
            len  = static_cast<int64_t>(constInfo.s2BaseSize);
        }
        // ★ 防呆：asuSlotRowUb_ **没有 GM 回退路径**（AsuResolveFromV 直接 GetValue），
        //   窗口算错会静默读到窗口外的垃圾 ⇒ 不变量一律 Trap，绝不让它静默错。
        //   ① base 必须偶数：AsuResolveS2Pair 用 int32 视图按 rowIdx0>>1 读 pair；
        //   ② base 必须 16 项对齐：**同时**保证 GM 源基址与 UB 目标基址（asuSlotRowUb_[base]）
        //      的 32B 对齐（int16 16 项 = 32B、int32 8 项 = 32B）—— 这是 DataCopy 的硬约束；
        //   ③ 窗口必须落在 membership 一行（2048 项）之内。
        if (unlikely((base & 1) != 0 || (base % 16) != 0 ||
                     len > static_cast<int64_t>(ASU_ROUTE_ROW_ELM) ||
                     base + len > static_cast<int64_t>(ASU_ROUTE_ROW_ELM))) {
            AscendC::Trap();
            return;
        }
        winBase_ = static_cast<uint32_t>(base);
        winLen_  = static_cast<uint32_t>(len);
        winEnd_  = winBase_ + winLen_;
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

    // ── host 写回：把「当前 token 那一行 KV（656B）」从 dest 槽池复制到 host 池 ────────
    // 【与 A5 对齐】逐条复刻 arch35/sparse_flash_attention_service_vector_mla.h:523-587 的
    //   AsuCommitCurrentKv，调用位置也与 A5 一致（AsuPreloadSlotMissRow 第一句、subblock0 守卫内）。
    // 【功能】host 池此前在 arch22 上只读（只 SetGlobalBuffer、从不写）；补上这条通路后
    //   A3 与 A5 一样具备「读写闭环」：dest 槽池里当前 token 的行 → host 池的分页槽位。
    // 【H1 前提】asuHostRows_ = b1QSeqSize = s1Size = TND 下 query 维度 0（= 总 token 行数），
    //   且 tokenRow ∈ [0, T)。若该前提失效（换 BSND 或 kvHeadNum>1），门禁会**静默跳过**，
    //   不越界也不崩 —— 表现是「host 内容命中 0/N」，测试以命中计数为判据。
    // 【门禁】静默返回：!asuHostOn_ || !asuHostPrimary_ || row >= asuHostRows_
    //                   || membership[ctrl+15] != 0x5A57 || membership[ctrl+13] == 0
    //         契约违约一律 Trap：ctrl+9 != 0 / token 超表宽 / page 越界 / stride 与 tiling 不符
    //                   / slot 越界 / srcRow < 0
    // 【同步】纯 MTE2→MTE3，无 vector 参与，故不需要 PipeBarrier<PIPE_V>；
    //   --cce-auto-sync=off 下必须成对手写 SetFlag/WaitFlag。所有 return 都在 SetFlag 之前，
    //   不会遗留悬挂 flag。
    // 【仅 KVQ】非量化档的 dest 行是 576×2B=1152B、没有 656B host 行语义 ⇒ 整体 constexpr 掉。
    __aicore__ inline void AsuCommitCurrentKv(const RunInfo &info, int64_t row)
    {
        if constexpr (KVQ) {
            if (!asuHostOn_ || !asuHostPrimary_ || row >= asuHostRows_ ||
                GetSubBlockIdx() != 0 || info.s2Idx != 0 || info.gS1Idx % constInfo.gSize != 0) {
                return;
            }
            const int64_t ctrl = row * asuMemberStride_ + asuCtrlOff_;
            // host 侧已强校验 member_row_stride >= control_offset + 16 ⇒ ctrl+15 恒在行内
            if (asuSlotOutGm_.GetValue(ctrl + 15) != ASU_HOST_KV_MARKER ||
                asuSlotOutGm_.GetValue(ctrl + 13) == 0) {
                return;
            }
            if (asuSlotOutGm_.GetValue(ctrl + ASU_HOST_ERR_CTRL) != 0) {
                AscendC::Trap();
                return;
            }
            const uint32_t tokLo = static_cast<uint16_t>(asuSlotOutGm_.GetValue(ctrl + 11));
            const uint32_t tokHi = static_cast<uint16_t>(asuSlotOutGm_.GetValue(ctrl + 12));
            const uint32_t token = tokLo | (tokHi << 16U);
            if (static_cast<int64_t>(token) / asuHostBs_ >= asuHostCols_) {
                AscendC::Trap();
                return;
            }
            const int64_t page = static_cast<int64_t>(asuSrcBtGm_.GetValue(
                static_cast<uint64_t>(row) * static_cast<uint64_t>(asuHostCols_) +
                static_cast<uint64_t>(token / static_cast<uint32_t>(asuHostBs_))));
            if (page < 0 || page >= asuHostBlocks_) {
                AscendC::Trap();
                return;
            }
            const int64_t stride = static_cast<int64_t>(asuSlotOutGm_.GetValue(ctrl + 6));
            if (stride <= 0 || stride > 32766) {
                // 读侧按 tiling 派生的 asuSegLen_ 寻址；写侧若用 ctrl+6 就会地址分叉
                AscendC::Trap();
                return;
            }
            const int64_t slot = static_cast<int64_t>(asuSlotOutGm_.GetValue(ctrl + 14));
            if (slot < 0 || slot >= stride) {
                AscendC::Trap();
                return;
            }
            const int64_t srcRow =
                static_cast<int64_t>(asuSlotOutGm_.GetValue(ctrl + 4)) * stride + slot;
            if (srcRow < 0 || srcRow + stride - slot > asuDstRows_) {
                AscendC::Trap();
                return;
            }
            const int64_t hostRow = page * asuHostBs_ +
                                    static_cast<int64_t>(token % static_cast<uint32_t>(asuHostBs_));

            DataCopyExtParams cp;
            cp.blockCount = 1U;
            cp.blockLen   = static_cast<uint32_t>(ASU_HOST_ROW_BYTES);   // Pad 版按字节
            cp.srcStride  = 0U;
            cp.dstStride  = 0U;
            DataCopyPadExtParams<KVIN_T> pp;
            pp.isPad        = false;
            pp.leftPadding  = 0U;
            pp.rightPadding = 0U;
            pp.paddingValue = static_cast<KVIN_T>(0);
            // MTE2：dest 池第 srcRow 行（672B 行宽、恒 32B 对齐）→ UB，只取前 656B
            DataCopyPad(asuCommitUb_, keyGm_[MulInRow(srcRow)], cp, pp);
            SetFlag<AscendC::HardEvent::MTE2_MTE3>(ASU_COMMIT_M2M3_ID);
            WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ASU_COMMIT_M2M3_ID);
            // MTE3：UB → host 池第 hostRow 行（656B 行宽，奇行只有 16B 对齐 ⇒ 必须 Pad 版）
            DataCopyPad(asuHostKvGm_[hostRow * static_cast<int64_t>(ASU_HOST_ROW_BYTES)],
                        asuCommitUb_, cp);
            SetFlag<AscendC::HardEvent::MTE3_MTE2>(ASU_COMMIT_M3M2_ID);
            WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ASU_COMMIT_M3M2_ID);
        }
    }

    // ── 单条窗口搬运：CNT 是**编译期常量** ────────────────────────────────────────
    //   为什么必须常量：count 一旦是运行期变量，编译器无法把 2048 项展开成固定的 burst
    //   序列，会退化成逐 32B 的循环搬运（实测 aiv_mte2 717.6 → 759.3 µs，+41.7 µs，
    //   正是窗口化回退的主体）。CNT == 整行时 dst 用**无偏移的整行视图** ⇒ 与窗口化之前
    //   的 `DataCopy(asuSlotRowUb_, gm, 2048)` 逐指令一致（base 由档位判据 + Trap 保证为 0）。
    template <uint32_t CNT, typename ElmT>
    __aicore__ inline void AsuCopyWinRow(const LocalTensor<ElmT> &dstRow,
                                        const GlobalTensor<ElmT> &srcGm, uint32_t base)
    {
        static_assert(CNT == ASU_ROUTE_ROW_ELM || (ASU_ROUTE_ROW_ELM % CNT) == 0U,
                      "窗口档位必须是整行宽度的 1/2^k");
        static_assert((CNT * sizeof(ElmT)) % 32U == 0U,
                      "DataCopy 的 count 必须 32B 对齐（int16 16 项 / int32 8 项）");
        if constexpr (CNT == ASU_ROUTE_ROW_ELM) {
            DataCopy(dstRow, srcGm, CNT);
        } else {
            DataCopy(dstRow[static_cast<int32_t>(base)], srcGm, CNT);
        }
    }

    // 档位：0=整行、1=1/2 行、2=1/4 行、3=其他（走 default 变量臂）。
    //   ★ 不做成员：AsuSetRouteWin 在 nSeg=1 时根本不调用（kernel_mla.h 的早退路径），
    //     做成成员就会有"忘了初始化/忘了刷新"这类状态陈旧面。这里每次现算，只 2 次比较。
    __aicore__ inline uint32_t AsuRouteWinTier() const
    {
        if (winBase_ == 0U && winLen_ == ASU_ROUTE_ROW_ELM) { return 0U; }
        if (winLen_ == ASU_ROUTE_WIN_HALF)                  { return 1U; }
        if (winLen_ == ASU_ROUTE_WIN_QUARTER)               { return 2U; }
        return 3U;
    }

    // 预取 token 行：membership 的 route 区（2048 项 int16）+ offload_query（2048 项 int32）。
    // tokenRow = 全局 token 行号（TND 下 = prefixQ + s1InBatch）。
    // ★ noinline：本函数每个 token 行只调一次，但里面有「整行窗口 / 分段窗口」两条
    //   DataCopy 路径。若被内联进 ProcessBalance 的主循环，两份搬运代码会一起挤进热区，
    //   把 MergeKv 的 pair 循环顶出寄存器预算（实测每 pair 多 ~2 cycle ⇒ B=64 多 15.5 µs
    //   的 aiv_scalar）。隔离出来既不影响功能，也让热区回到窗口化之前的尺寸。
    __attribute__((noinline)) __aicore__ void AsuPreloadSlotMissRow(int64_t tokenRow)
    {
        // ★ 与 A5 一致：只在 subblock0 上提交。
        //   arch22 的调用点（kernel:998）只判 ASCEND_IS_AIV、不判 subblock，两个 AIV 都会
        //   进到这里；不加守卫会每 token 行写两次（数据幂等，但多耗 MTE3 带宽、Trap 也翻倍）。
        if constexpr (KVQ) {
            if (GetSubBlockIdx() == 0) {
                // Current KV is committed by its owning MergeKv split after dynamic geometry validation.
            }
        }
        // ★ 窗口化：只搬本核 seg 覆盖的 [winBase_, winBase_+winLen_) 段。
        //   nSeg=1 时 winBase_=0 / winLen_=2048 ⇒ 与窗口化前逐字节等价。
        //   切 4 核时 4 个核各搬 512 项（原来每个核都搬全量 2048 项，4× 冗余）。
        //
        // ★★ 窗**落到 UB 的 [winBase_]**（不是 UB[0]）——这是本实现的要点：
        //   UB 下标空间 ≡ 全局 topk 下标，于是读侧（AsuResolveS2Pair / AsuSrcOffsetFromRow /
        //   MergeKv）可以**完全不知道窗口存在**，恢复成窗口化之前的写法（零减法、零双端比较），
        //   内层 pair 循环里一次都不碰 winBase_/winLen_。
        //   代价侧为零：UB 本来按 ASU_ROUTE_ROW_ELM(2048) 项足额分配、从未随窗口缩容
        //   （slotMissBuff_ = 2048×2B、asuSrcAuxBuff_ = 2048×4B），窗口化省的自始至终只是
        //   GM→UB 的搬运带宽，不是 UB 地址空间。
        //   UB 目标基址的 32B 对齐由 AsuSetRouteWin 的 Trap②（base % 16 == 0）保证。
        //
        // ★★ 整行窗口（nSeg=1）必须走**编译期常量**的 DataCopy：count 一旦是运行期变量，
        //   编译器就无法把它展开成固定的 burst 序列，2048 项会退化成逐 32B 的循环搬运
        //   （实测 B=64 的 aiv_mte2 从 717.6 → 759.3 µs，+41.7 µs，正是总回退的主体）。
        //   这个分支每个 token 行只判一次，不在内层循环里。
        const uint64_t rowBase =
            (asuRouteOn_
                 ? (static_cast<uint64_t>(tokenRow) * static_cast<uint64_t>(asuMemberStride_) +
                    static_cast<uint64_t>(asuCtrlOff_) -
                    static_cast<uint64_t>(ASU_ROUTE_ROW_ELM))
                 : (static_cast<uint64_t>(tokenRow) * static_cast<uint64_t>(ASU_ROUTE_ROW_ELM))) +
            static_cast<uint64_t>(winBase_);
        // ★ 三档常量分派（按**值**分档）+ default 变量臂；每 token 行判一次。
        const uint32_t winTier = AsuRouteWinTier();
        if (winTier == 0U) {
            AsuCopyWinRow<ASU_ROUTE_ROW_ELM>(asuSlotRowUb_, asuSlotOutGm_[rowBase], 0U);
        } else if (winTier == 1U) {
            AsuCopyWinRow<ASU_ROUTE_WIN_HALF>(asuSlotRowUb_, asuSlotOutGm_[rowBase], winBase_);
        } else if (winTier == 2U) {
            AsuCopyWinRow<ASU_ROUTE_WIN_QUARTER>(asuSlotRowUb_, asuSlotOutGm_[rowBase], winBase_);
        } else {
            // ★★ default 臂**不可删**：s2BaseSize = min(512, KV 池行数)，KV 池 < 512 行时
            //    s2BaseSize = kvLen（384/300/256…）⇒ winLen_ 落在三档之外。漏掉它就会
            //    「按错的长度搬」，而 asuSlotRowUb_ 没有 GM 回退（AsuResolveFromV 直接
            //    GetValue）⇒ 静默数值错、不 Trap。此行与窗口化之前的原码逐字符相同。
            DataCopy(asuSlotRowUb_[static_cast<int32_t>(winBase_)], asuSlotOutGm_[rowBase], winLen_);
        }

        asuAuxOn_ = (asuSrcTblW_ != 0);
        if (asuAuxOn_) {
            const uint64_t srcRowBase = static_cast<uint64_t>(tokenRow) *
                                            static_cast<uint64_t>(ASU_ROUTE_ROW_ELM) +
                                        static_cast<uint64_t>(winBase_);
            if (winTier == 0U) {
                AsuCopyWinRow<ASU_ROUTE_ROW_ELM>(asuSrcTokRowUb_, asuTokPosGm_[srcRowBase], 0U);
            } else if (winTier == 1U) {
                AsuCopyWinRow<ASU_ROUTE_WIN_HALF>(asuSrcTokRowUb_, asuTokPosGm_[srcRowBase], winBase_);
            } else if (winTier == 2U) {
                AsuCopyWinRow<ASU_ROUTE_WIN_QUARTER>(asuSrcTokRowUb_, asuTokPosGm_[srcRowBase], winBase_);
            } else {
                DataCopy(asuSrcTokRowUb_[static_cast<int32_t>(winBase_)], asuTokPosGm_[srcRowBase],
                         winLen_);
            }
        }

        // ── host_block_table 整行预取（与 FUSED vector:71-83 同款）──────────────────
        //   之后 AsuSrcOffsetFromRow 的 physBlock 直接读 UB，省掉每 miss 一次 GM 标量读。
        //   表宽超过槽容量（1024 项）时置 false，AsuSrcOffsetFromRow 自动回退 GM 直读。
        blkRowPreloaded_ = false;
        auxTokenRow_     = tokenRow;
        if (asuAuxOn_ && asuSrcTblW_ > 0 &&
            asuSrcTblW_ <= static_cast<int64_t>(SRC_BLK_ROW_MAX_ELEMS)) {
            DataCopyExtParams blkRowParams;
            blkRowParams.blockCount = 1U;
            blkRowParams.srcStride  = 0U;
            blkRowParams.dstStride  = 0U;
            blkRowParams.blockLen   = static_cast<uint32_t>(asuSrcTblW_) *
                                      static_cast<uint32_t>(sizeof(int32_t));
            DataCopyPadExtParams<int32_t> blkRowPad;
            DataCopyPad(srcBlkRowUb_,
                        asuSrcBtGm_[static_cast<uint64_t>(tokenRow) *
                                    static_cast<uint64_t>(asuSrcTblW_)],
                        blkRowParams, blkRowPad);
            blkRowPreloaded_ = true;
        }

        // 一次 MTE2→S 同步覆盖上面三条搬运（slot 行 / token 行 / block_table 行）
        SetFlag<AscendC::HardEvent::MTE2_S>(5);
        WaitFlag<AscendC::HardEvent::MTE2_S>(5);
        winTokenRow_ = tokenRow;   // 窗口与 token 行绑定；MergeKv 用它与当前 tokenRow 对账
        if (asuRouteOn_) {
            AsuEncodeRouteRow();
        }
    }

    // route 区就地三态编码（逐条对齐 arch35 的 AsuEncodeRouteRow）：
    //   e >= 1  → e-1               （已装填，读 dest 池第 e-1 槽）
    //   e == 0  → -segLen-2         （读源，不回写）
    //   e <= -1 → e-1               （读源，回写 dest 池第 -e-1 槽）
    // 与 arch35 的 Maxs/Mins/Mul/Adds 序列数学等价，但只占一块 scratch（UB 预算紧张）。
    // ── 就地三态编码（每 token 行一次，noinline 同 AsuPreloadSlotMissRow 的理由）────
    __attribute__((noinline)) __aicore__ void AsuEncodeRouteRow()
    {
        const int16_t nSlot = static_cast<int16_t>(-asuSegLen_ - 2);
        // ★★ 长度 = 整行 TOPK（**编译期常量**），不随窗口缩；视图**回到 base=0**。
        //   ① 绝不能"[winBase_] 视图 + 2048 长度"：asuSlotRowUb_ 正好 2048 项 = 4096B，
        //      从 base>0 起算 2048 项会越界写 1~3KB，静默改坏紧邻的 UB buffer。
        //   ② 常量长度让 7 条指令展开成固定 repeat 序列；变量长度（winLen_）即使 nSeg=1 时
        //      等于 2048 也无法折叠（成员变量 + 本函数 noinline）⇒ 每条多一次运行期
        //      repeat/尾块计算。这是 B=64 仍比窗口化之前差 ~1.6% 的主项，本改动就是消它。
        //   ③ 代价：nSeg>1 时窗外的上一 token 残留也会被再编码一次（每代 −1 漂移）。
        //      窗外数据只在 MergeKv 的 O(1) 防呆失效时才会被消费，正常配置永不读 ⇒
        //      窗内结果逐位不变（若某配置 md5 变了，说明窗外真被消费了，是真 bug）。
        //   scratch = outputBuff2（4KB）**恰好**装下 2048 项 int16，不多不少。
        static_assert(ASU_ROUTE_ROW_ELM * sizeof(int16_t) <= ConstInfo::BUFFER_SIZE_BYTE_4K,
                      "encode scratch must hold one full int16 route row");
        LocalTensor<int16_t> scratch = outputBuff2.template Get<int16_t>();   // Vec0 相位独占
        LocalTensor<int16_t> row = asuSlotRowUb_;                             // base=0，整行
        // scratch = clamp(e,-1,1)^2  （即 e==0 ? 0 : 1）
        Maxs(scratch, row, static_cast<int16_t>(-1), ASU_ROUTE_ROW_ELM);
        PipeBarrier<PIPE_V>();
        Mins(scratch, scratch, static_cast<int16_t>(1), ASU_ROUTE_ROW_ELM);
        PipeBarrier<PIPE_V>();
        Mul(scratch, scratch, scratch, ASU_ROUTE_ROW_ELM);
        PipeBarrier<PIPE_V>();
        // scratch = (1 - clamp^2) * nSlot  =  (e==0 ? nSlot : 0)
        // 原序列 Muls(-1)+Adds(1)+Muls(nSlot) 三条 ⇒ 合并成 Muls(-nSlot)+Adds(nSlot) 两条
        Muls(scratch, scratch, static_cast<int16_t>(-nSlot), ASU_ROUTE_ROW_ELM);
        PipeBarrier<PIPE_V>();
        Adds(scratch, scratch, nSlot, ASU_ROUTE_ROW_ELM);
        PipeBarrier<PIPE_V>();
        // out = (e-1) + (e==0)*nSlot
        Adds(row, row, static_cast<int16_t>(-1), ASU_ROUTE_ROW_ELM);
        PipeBarrier<PIPE_V>();
        Add(row, row, scratch, ASU_ROUTE_ROW_ELM);
        PipeBarrier<PIPE_V>();
        // ★ 这里必须是 PIPE_ALL 而不是 PIPE_V：编码结果随后由**标量单元**在 MergeKv 里
        //   （asuSlotRowUb_.GetValue）读取，需要 V→S 跨流水同步；PIPE_V 只保证 V 链内部顺序，
        //   换成 PIPE_V 会让标量读到编码前的旧值（静默数值错、且两轮结果不同）。
        //   本函数每个 token 行只调一次，PIPE_ALL 的开销摊到整个 token 上可忽略。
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
    // KVQ：把 staging 里的 rows 行原始 672B 行反量化进当前 slot 的 planar 记录区。
    __aicore__ inline void KvqDequantChunk(int64_t rows, int64_t slot, int64_t baseRow,
                                           LocalTensor<KVIN_T> &stage);
    // KVQ：miss 行写回的入队 / 批量发出（去掉逐行 MTE2 排空）
    __aicore__ inline void KvqQueueWriteBack(int64_t stageRow, int32_t slot, int64_t b);
    __aicore__ inline void KvqFlushWriteBack(LocalTensor<KVIN_T> &stage, int64_t b);
    // ── KVQ 三阶段流水线（详见 KVQ_RING_SLOTS 处注释）────────────────────────────
    //   第 k 槽：stage(k%KVQ_STAGES) --反量化--> 环槽(k%KVQ_RING_SLOTS) --出向--> GM
    __aicore__ inline LocalTensor<KVIN_T> KvqStageUb(int64_t b);
    __aicore__ inline uint32_t KvqEvM2v(int64_t b) const;
    __aicore__ inline uint32_t KvqEvVm2(int64_t b) const;
    __aicore__ inline int64_t KvqRing(int64_t idx) const;
    __aicore__ inline void KvqPipeInit();
    __aicore__ inline void KvqSealSlot(int64_t rows, int64_t gmRow, const RunInfo &runInfo);
    __aicore__ inline void KvqDequantSlot(int64_t k);
    __aicore__ inline void KvqOutSlot(int64_t k, const RunInfo &runInfo);
    __aicore__ inline void KvqPipeTail(const RunInfo &runInfo);

    // phaseC：s2 切核后的多段 partial 合并（内核尾部调用，AIV 侧，subblock0 执行）
    __attribute__((noinline)) __aicore__ void AsuPhaseCMerge(uint32_t aivIdx, uint32_t aivNum);
    // phaseC 专用 buffer 的重新分配（必须在 pipe->Reset() 之后调用；不新开 TPipe）
    __aicore__ inline void InitPhaseCBuffers(TPipe *pipe);
    // FD lse 两块的分片清零（必须复用已有 pipe；sfa_compat::InitOutput 会新开 TPipe，本路径不该用）
    __attribute__((noinline)) __aicore__ void AsuZeroLse(uint32_t aivIdx, uint32_t numCores,
                                                            uint32_t level);
    // FD lse 的**就地**补零：只清本核的 [segId][rowBegInSeg, +rows) 两块（sum/max）。
    // 与 AsuZeroLse 的区别：不按 core 序号切全片 —— 那正是"必须全片屏障①"的来源。
    // 只在"本 s2 段无工作"的冷路径调用（生产 KV ≥ 64K 时恒不触发）。
    __attribute__((noinline)) __aicore__ void AsuZeroLseRows(uint32_t rowBegInSeg, uint32_t rows);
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
#if (KVQ_ROW1024 == 1)
    // 【P8 实验】dest 行宽 672 → 1024B（32 对齐经济尺寸），只影响 int8 档。
    //   行内有效内容仍在前 656B（nope512+rope128+scale16），[656,1024) 为 pad 不消费。
    //   staging 联动 16→12 行/槽（3×12×1024=36,864B 恰好放进 inputBuff1 [36,864,73,728)）。
    static constexpr uint32_t KVQ_DST_ROW_BYTES = 1024U;
#else
    static constexpr uint32_t KVQ_DST_ROW_BYTES = 672U;
#endif
    static constexpr uint32_t KVQ_GROUP_ELM     = 128U;   // 每 128 个 nope 元素一组 scale
#if (KVQ_ROW1024 == 1)
    static constexpr uint32_t KVQ_STAGE_ROWS    = 12U;   // P8：1024B 行宽的容量适配
#else
    static constexpr uint32_t KVQ_STAGE_ROWS    = MERGE_SLOT_TOKENS;
#endif
    static constexpr uint32_t KVQ_STAGE_BYTES   = KVQ_STAGE_ROWS * KVQ_DST_ROW_BYTES;

    // ── KVQ 三阶段流水线（MTE2 → V → MTE3）─────────────────────────────────────────
    //   ① MTE2 把 16 行 672B 原始行搬进 stage[b]（b = 槽号 % KVQ_STAGES）
    //   ② V    从 stage[b] 反量化到环槽 r（r = 槽号 % KVQ_RING_SLOTS，planar 记录区）
    //   ③ MTE3 把环槽 r 搬到 kvMergeGm_（+ miss 行从 stage[b] 回填 host 池）
    //   每两级之间一对 SetFlag/WaitFlag，且 Wait **滞后一格**：
    //     封第 k 槽时 → 只发 ①(k)；做 ②(k-1)；出 ③(k-2)。
    //   ⇒ ①(k) 的 DMA 与 ②(k-1) 的向量链真正并发，而不是"整条 pipe 排空三次"。
    //   ★ 深度选择（UB 只能从 inputBuff1 内部腾，见 InitBuffers）：
    //     stage 3 深 ⇒ 复用 stage[b] 的那一槽（b+3）与 V(b) 相隔 2 次封槽 ⇒ Wait 天然满足、零停顿；
    //     环槽 2 深 ⇒ ③(k) 在 ②(k) 之后一格才发、再隔 2 格才被 ②(k+2) 覆写 ⇒ 也零停顿。
    //     3*10,752 + 2*18,432 = 69,120B ≤ inputBuff1 的 73,728B ✓（1 深/4 深组合反而放不下）
    static constexpr uint32_t KVQ_RING_SLOTS    = 2U;
    static constexpr uint32_t KVQ_STAGES        = 3U;
    static constexpr uint32_t KVQ_EV_M2M3_BASE = 3U;  // 0/1/2 belong to other copy paths.
    static constexpr uint32_t KVQ_STAGE_ELM     = KVQ_STAGE_BYTES / sizeof(KV_T);   // 5,376
    // stage[1] / stage[2] 落在 inputBuff1 内：KVQ 只用前 KVQ_RING_SLOTS 个环槽，
    //   nope 面 [KVQ_RING_SLOTS*16*512, MERGE_PLANE_ROPE_BASE) 这段本来闲置（16,384B）。
    static constexpr uint32_t KVQ_STAGE1_OFF =
        KVQ_RING_SLOTS * MERGE_SLOT_TOKENS * MERGE_REC_KV_ELEMS;                    // 16,384
    static constexpr uint32_t KVQ_STAGE2_OFF = KVQ_STAGE1_OFF + KVQ_STAGE_ELM;      // 21,760
    // rope 面基址 = MERGE_RING_SLOTS*16*512（该常量下面才定义，这里先按同式展开，避免声明顺序问题）
    // P8（1024B/12 行）：三槽字节区间 [36,864, 73,728) —— rope 面之后的原交错环槽 2/3 区，
    //   int8（r∈{0,1} planar）从不触及；fp16 保持原断言。
#if (KVQ_ROW1024 == 1)
    static_assert(36864U + 3U * KVQ_STAGE_BYTES <= 73728U,
                  "P8 staging [36864,73728) must hold three 12-row x 1024B stages");
#else
    static_assert(KVQ_STAGE1_OFF + 3 * KVQ_STAGE_ELM <=
                      MERGE_RING_SLOTS * MERGE_SLOT_TOKENS * MERGE_REC_KV_ELEMS,
                  "int8 staging[0..2] must stay inside the unused nope-plane tail of inputBuff1");
#endif
    // ── 流水线专用 event id（arch22 每个 pipe 对各有 0..7，逐对本文件已占用情况见下）──
    //   MTE2_V  已占 {0}=CopyOutMrgeResult(f16 尾)、{2}=SYNC_INPUT_BUF1_FLAG ⇒ 流水取 {1,3,4}
    //   V_MTE2  已占 {2,3}=输入 ping-pong、{4,5}=输出 ping-pong、{6}=合并区别名夹子 ⇒ 取 {0,1,7}
    //   V_MTE3  已占 {0,3,4,5}（含 f16 补零与输出 ping-pong）        ⇒ 流水取 {1,2}
    //   MTE3_MTE2 已占 {0,1}=环槽(f16)、{4}=host 写回中转             ⇒ 流水取 {5,6,7}
    //   MTE3_V   已占 {4,5}=输出 ping-pong、{0}=f16 补零            ⇒ 流水环槽回收取 {2,3}
    //   （b→id 用查表：MTE2_V 的空闲 id 是 {1,3,4}，不是连续的 —— 2 被输入缓冲占着）
    static constexpr uint32_t KVQ_EV_VM2_BASE  = 0U;    // +b → 0,1,7（见 KvqEvVm2）
    static constexpr uint32_t KVQ_EV_VM3_BASE  = 1U;    // +r → 1,2
    static constexpr uint32_t KVQ_EV_M3M2_BASE = 5U;    // +b → 5,6,7
    // ★ 环槽回收必须用 MTE3_V 而不是 MTE3_MTE2：环槽 r 的下一个写者是 **V**（反量化），
    //   而 MTE3_MTE2 只挡 MTE2，挡不住 V —— 用错事件类型会让 V 覆写还在出向的环槽（实测 B=12/16 直接垃圾）。
    static constexpr uint32_t KVQ_EV_M3V_BASE  = 2U;    // +r → 2,3
    static_assert(!KVQ || sizeof(KVIN_T) == 1U, "packed KV source row assumes 1-byte element");
    static_assert(!KVQ || KVQ_NOPE_BYTES + KVQ_ROPE_BYTES + KVQ_SCALE_BYTES == KVQ_SRC_ROW_BYTES,
                  "656B source row = 512 nope + 128 rope + 16 scale");
    static_assert(!KVQ || (KVQ_DST_ROW_BYTES % 32U) == 0U, "672B dest row must stay 32B aligned");
    static_assert(!KVQ || KVQ_ROPE_BYTES == MERGE_REC_ROPE_ELEMS * sizeof(KV_T),
                  "rope segment must be 64 x sizeof(KV_T) bytes");

    // ── KVQ：记录区改成 **planar**（nope 面 + rope 面），这是"一条 Mul 走完全部行"的前提 ────
    //   一条 `Mul` 的每个 repeat 前进**固定**步长。要让一个 repeat 吃满一组 128 元素
    //   （8 个 block）并且整行能被 8 block 切整，行距（block 数）必须是 8 的整数倍：
    //     交错 576 元素 = 1152B = 36 block，36 / 8 = 4.5 ✗ ⇒ 只能逐行逐组 = 64 条 Mul
    //     planar nope 512 元素 = 1024B = 32 block，32 / 8 = 4 ✓ ⇒ 1 条 Mul
    //   ⚠ 注意：576 元素 = 1152B **本来就已经 32B 对齐**（36 block）。问题不是"对齐"，
    //     而是"按 128 元素一组去切分切不整"。672 是 int8 staging 的**字节**行距，与这里无关。
    //   总量严格不变（一个字节都不多）：32768 + 4096 = 36864 = MERGE_RING_SLOTS * MERGE_SLOT_REC_ELEMS
    //   ⇒ inputBuff1 的 InitBuffer 尺寸与"兼作 mm1/mm2 ping-pong"的 static_assert 都不受影响。
    static constexpr uint32_t MERGE_PLANE_NOPE_ELEMS =
        MERGE_RING_SLOTS * MERGE_SLOT_TOKENS * MERGE_REC_KV_ELEMS;                     // 32768
    static constexpr uint32_t MERGE_PLANE_ROPE_BASE  = MERGE_PLANE_NOPE_ELEMS;         // 32768
    static constexpr uint32_t MERGE_PLANE_ROPE_ELEMS =
        MERGE_RING_SLOTS * MERGE_SLOT_TOKENS * MERGE_REC_ROPE_ELEMS;                   // 4096
    static_assert(MERGE_PLANE_NOPE_ELEMS + MERGE_PLANE_ROPE_ELEMS ==
                      MERGE_RING_SLOTS * MERGE_SLOT_REC_ELEMS,
                  "planar split must reuse exactly the same UB total");
    // 面内行距（单位 32B DataBlock）：nope 32 / rope 4
    static constexpr uint16_t MERGE_PLANE_NOPE_REP_BLK =
        static_cast<uint16_t>((MERGE_REC_KV_ELEMS * sizeof(KV_T)) / 32U);              // 32
    static constexpr uint16_t MERGE_PLANE_ROPE_REP_BLK =
        static_cast<uint16_t>((MERGE_REC_ROPE_ELEMS * sizeof(KV_T)) / 32U);            // 4

    // ── offload 路由编码（与 arch35 / 友商 C8 同语义）────────────────────────────
    // membership 的每个 int16 e：e>=1 命中且槽号 = e-1；e<=-1 读源并装填到 -e-1；e==0 读源不写回。
    // 编码后（AsuEncodeRouteRow 就地转换）三态：>=0 = dest 槽号；-1 = Skip；<=-2 = 源行偏移。
    static constexpr int32_t  ASU_ENC_NULL        = -1;
    static constexpr int16_t  ASU_HOST_KV_MARKER  = 0x5A57;
    static constexpr int32_t  ASU_HOST_ERR_CTRL   = 9;
    // ── route 行宽 / 窗口三档的**唯一真源** = asu_kv_core::TOPK（2048）────────────────
    //   host 侧 topk 与 sparseBlockCount 同值；membership 每 token 行的 route 区、
    //   slotMissBuff_/asuSrcAuxBuff_ 的足额分配、encode 的整行长度全部由它派生。
    //   （符号已由 ../asu_miss_pack_sfa_common.h 传递包含，本文件的 asu_kv_core::MTP_FACTOR 同理。）
    static constexpr uint32_t ASU_ROUTE_ROW_ELM     = asu_kv_core::TOPK;
    // 窗口长（单位 topk 项）在 s2BaseSize=512 下只可能是整行 / 半行 / 1/4 行：
    //   nSeg=1 ⇒ 4 窗 = 2048；nSeg=2 ⇒ 2 窗 = 1024（S=3 时末段 512）；nSeg=4 ⇒ 1 窗 = 512。
    // ★ 必须按**值**分档，不能按 nSeg 分：nSeg=2 & S=3 时 seg0=1024、seg1=512 混在同一批次里。
    static constexpr uint32_t ASU_ROUTE_WIN_HALF    = ASU_ROUTE_ROW_ELM / 2U;   // 1024
    static constexpr uint32_t ASU_ROUTE_WIN_QUARTER = ASU_ROUTE_ROW_ELM / 4U;   // 512
    // 钉死 2048：它同时是 UB 容量（slotMissBuff_ 4096B）与 encode 写入长度，
    // 而 encode 的 scratch（outputBuff2）固定 4KB、不随 TOPK 变 ⇒ 改 TOPK 会写穿 scratch。
    static_assert(ASU_ROUTE_ROW_ELM == 2048U,
                  "改 asu_kv_core::TOPK 必须同步复核 host topk/sparseBlockCount 契约与 outputBuff2 容量");
    static_assert(ASU_ROUTE_WIN_QUARTER * 4U == ASU_ROUTE_ROW_ELM,
                  "三档必须整除整行，否则档位永远命不中 ⇒ 静默退化成 default 变量臂（性能退化）");
    static constexpr uint32_t ASU_HOST_ROW_BYTES  = 656U;

    // ── host 写回（与 A5 同名同义，见 AsuCommitCurrentKv）───────────────────────
    static constexpr uint32_t ASU_HOST_COMMIT_UB  = 1024U;   // 只搬 656B，留 32B 对齐余量
    // event id 用**字面量**：arch22 全文件没有 TEventID 成员，且 GetTPipePtr()->AllocEventID<>()
    // 在本文件的分配池里会返回 0，与 CopyOutMrgeResult 的 MTE2_MTE3(0) 撞车。
    //   MTE2_MTE3 已占 {0}=CopyOutMrgeResult、{2}=WriteBackMiss  ⇒ 取 1
    //   MTE3_MTE2 已占 {0,1,2,3}=MergeKv 的 4 槽 ring            ⇒ 取 4
    static constexpr uint32_t ASU_COMMIT_M2M3_ID  = 1U;
    static constexpr uint32_t ASU_COMMIT_M3M2_ID  = 4U;
    static_assert(ASU_HOST_ROW_BYTES == KVQ_SRC_ROW_BYTES, "host pool row must be the 656B source row");
    static_assert(ASU_HOST_ROW_BYTES <= ASU_HOST_COMMIT_UB, "commit UB must hold one host row");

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
    GlobalTensor<int8_t>  asuHostKvGm_;      // host 池裸地址（读写均走它：读=miss 源见 asuSrcKeyGm_，写=AsuCommitCurrentKv）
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

    // ── route 窗口（每核只搬本核 seg 覆盖的那几个窗）──────────────────────────────
    // 窗长 = perSeg * s2BaseSize（单位 = **topk 项**，不是字节也不是 s2 项）。
    //   切 4 核 ⇒ perSeg=1 ⇒ 512 项；切 2 核 ⇒ perSeg=2 ⇒ 1024 项；不切 ⇒ perSeg=4 ⇒ 2048 项。
    // nSeg=1（不切）时 winBase_=0 / winLen_=2048 ⇒ 与窗口化前**逐字节等价**（位精确回归的锚点）。
    // ★ 这三个量**只允许出现在 token 行粒度**的位置（AsuSetRouteWin / preload / encode /
    //   MergeKv 的 O(1) 防呆）。热路径（AsuResolveS2Pair / AsuSrcOffsetFromRow /
    //   MergeKv 的 pair 循环体）必须用全局下标、一次都不引用它们 —— 这是 nSeg=1 不退化的前提。
    // ★★ winLen_ 的定位（`e1ee9b92` 之后）：它不再是任何搬运/编码的**主**长度来源 ——
    //   preload 走 `AsuCopyWinRow<CNT>` 三档编译期常量、encode 恒用整行 ASU_ROUTE_ROW_ELM。
    //   它只剩四个用途：① AsuRouteWinTier() 的**值**分档判据；② default 变量臂的 count
    //   （s2BaseSize<512 的短 KV 配置）；③ 推导 winEnd_；④ **nSeg=1 时的唯一来源** ——
    //   kernel 侧 AsuUpdateRouteWin 在该档直接早退、AsuSetRouteWin 根本不被调用，
    //   所以 winBase_/winLen_/winEnd_ 只能靠这里的成员初值。**不要以"没被赋值"为由删掉它。**
    uint32_t winBase_     = 0U;
    uint32_t winLen_      = ASU_ROUTE_ROW_ELM;
    uint32_t winEnd_      = ASU_ROUTE_ROW_ELM;   // = winBase_ + winLen_（半开上界，供防呆直接比较）
    int64_t  winTokenRow_ = -1;      // 窗口所属 token 行，用于 MergeKv 的防呆校验

    // host 写回中转（KVQ 专享，1KB）。只在主 phase 使用；phaseC 的 pipe->Reset() 会把
    // 这块 buffer 一并还池，故 phaseC 之后不得再引用 asuCommitUb_。
    TBuf<> asuCommitBuff_;
    LocalTensor<KVIN_T> asuCommitUb_;

    // ── KVQ 专用：原始行暂存（每槽 16 行 × 672B = 10,752B）×KVQ_STAGES 深 ──────
    //   stage[0] = kvqStageBuff_（独立 TBuf）；stage[1..2] 复用 inputBuff1 的闲置尾部
    //   （int8 只用 KVQ_RING_SLOTS 个环槽，nope 面尾部 16,384B 本来空着）。
    // ── KVQ 专用：原始行暂存（每槽 16 行 × 672B = 10,752B）×KVQ_STAGES 深 ──────
    //   stage[0..2] 全部落 inputBuff1 的 nope 面尾部（int8 只用 KVQ_RING_SLOTS=2 个
    //   环槽，nope 面 [16,384, 32,768) 共 32,768B 闲置，三个 10,752B 连续排满 32,256B）。
    //   不新开 kvqStageBuff_ TBuf ⇒ 主 phase UB 190,976→180,224B（余 16,384B）。
    //   ★ 2026-11-02 实测：该移位七档 7/7 PASS 且 dmax 与基线逐位相同（含 B=7 边界档）。
    //   ★ 腾出的余量**暂不使用**：方案 U（oq 双行 ping-pong 删重搬）实验矩阵证明
    //     A/C 版（删重搬）在"每核 ≥2 个 token 行"档（B≥7）确定性 FAIL（dmax≈4.4e-3，
    //     两卡复现），且 FD 哨兵探针证明 oq 读值本身全对 —— 根因未定位，风险未消。
    //     在定位前重搬是必要成本（~49.6µs），保留。
    LocalTensor<KVIN_T> kvqStageExt_[KVQ_STAGES];     // [0..2]=inputBuff1 nope 面尾部
    TBuf<> kvqTmpBuff_;                               // 反量化中间量：512×fp32(2KB) + 512×half(1KB)
    LocalTensor<float> kvqF32Ub_;
    LocalTensor<half> kvqHalfUb_;
    DataCopyExtParams kvqTailSrcParams_;
    DataCopyPadExtParams<KVIN_T> kvqTailSrcPadParams_;
    DataCopyParams kvqHitParams_;                     // dest 672B：blockLen = 21（32B 单位）
    DataCopyExtParams kvqSrcParams_;                  // host 656B：blockLen = 656（字节）
    DataCopyPadExtParams<KVIN_T> kvqSrcPadParams_;    // rightPadding = 16

    int64_t asuDstRowBytes_ = 672;
    int64_t asuDstRows_ = 0;
    // ── KVQ 流水线记账（每个 MergeKv 生命周期内有效）──────────────────────────────
    int64_t kvqSlotRows_[KVQ_RING_SLOTS]  = {0, 0};   // 环槽 r 的行数（封槽时写入）
    int64_t kvqSlotGmRow_[KVQ_RING_SLOTS] = {0, 0};   // 环槽 r 在 kvMergeGm_ 里的起始行
    // 当前正在填充的 stage：每槽只在 kqStageWait 那一处更新一次。
    // ★ 不允许在逐行的 CopyInKv 里现算（LocalTensor 按值拷贝 + int64 取模在 6k 行/核上
    //   实测把 aiv_scalar 抬高 ~130µs，正好吃掉流水省下的一半）。
    LocalTensor<KVIN_T> kvqFillUb_;
    int64_t kvqFillB_ = 0;
    int64_t kvqSealCnt_ = 0;                          // 已封槽数（= mergeMte3Idx）
    int64_t kvqDeqCnt_  = 0;                          // 已发反量化的槽数
    int64_t kvqOutCnt_  = 0;                          // 已发出向的槽数

    // ── KVQ：miss 行「写回批量化」队列（每 stage ≤ MERGE_SLOT_TOKENS 条）────────────
    //   原先 WriteBackMiss 每行一次 `SetFlag+WaitFlag MTE2_MTE3` ⇒ 每写回一行就把 MTE2 流水
    //   整体排空一次（hit=0.9 时约 1.6 次/槽，实测这是 aiv_mte2 偏高的主因之一）。
    //   ★★ 必须**按 stage 分桶**：反量化滞后一格，若只用一个队列，入队(槽 k) 与
    //      出队(槽 k-1) 会错配 → stage 行号指到别的 stage 上，静默写错 host 池。
    int32_t kvqWbStage_[KVQ_STAGES][MERGE_SLOT_TOKENS];
    int32_t kvqWbSlot_[KVQ_STAGES][MERGE_SLOT_TOKENS];
    int32_t kvqWbCnt_[KVQ_STAGES] = {0, 0, 0};

    // ⛔ 曾加过「staging 拆 2×8 行半区 + 半区 0 提前反量化」的状态机（p16），实测 B=64 更差
    //   （1661 → 1782，+7%），已删除。教训：把 V 工作插进 pair 循环会打断 MTE2 发射流。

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
    // KVQ 记录区 planar 基址（元素单位）：nope 面第 slot 槽第 0 行 / rope 面第 slot 槽第 0 行
    __aicore__ inline int64_t KvqNopeBase(int64_t slot) {
        return slot * static_cast<int64_t>(MERGE_SLOT_TOKENS) * static_cast<int64_t>(MERGE_REC_KV_ELEMS);
    }
    __aicore__ inline int64_t KvqRopeBase(int64_t slot) {
        return static_cast<int64_t>(MERGE_PLANE_ROPE_BASE) +
               slot * static_cast<int64_t>(MERGE_SLOT_TOKENS) * static_cast<int64_t>(MERGE_REC_ROPE_ELEMS);
    }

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

    // ── host_block_table 整行 UB 预取（与 FUSED vector:298-300 / :363-364 同款）──
    //   原先我方改成「每 miss 一次 asuSrcBtGm_.GetValue()」的 GM 直读，hit=0.9、topk=2048 时
    //   ~200 次串行 GM 标量读/token，且延迟完全暴露在标量单元上（不被任何流水掩盖）。
    //   恢复 UB 预取后这些读变成 UB 标量读。前提：表宽 <= SRC_BLK_ROW_MAX_ELEMS，否则回退 GM。
    //   UB 账：FP16 档 176,128 + 4,096 = 180,224 / 196,608（余 16,384）；
    //          INT8 档 190,976 + 4,096 = 195,072（余 1,536，紧但可编过）。
    static constexpr uint32_t SRC_BLK_ROW_MAX_ELEMS = 1024U;
    TBuf<> srcBlkRowBuff_;
    LocalTensor<int32_t> srcBlkRowUb_;
    bool     blkRowPreloaded_ = false;
    int32_t  auxPoolEntry_    = -1;
    int64_t  auxTokenRow_     = -1;

    // ── phaseC 专用 buffer：pipe->Reset() 之后重新 InitBuffer 的独立一套 ──
    //    照 A3 融合算子（asu_fused4_chain.cpp:150-158 / LI 变体 :99-102）的规范：
    //    SyncAll → Reset → 新 phase 重新 InitBuffer，绝不借用主 phase 已分配的 buffer。
    TBuf<> pcWBuff_;          // 8KB：统计区 max|sum|c|mAll|tmp（(3*nSeg+2)*GA 个 float）
    TBuf<> pcAccBuff_;        // 32KB：累加行组 G_MAX(16) * headDim(512) 个 float
    TBuf<> pcOBuff_;          // 64KB：段行组**双缓冲** 2 * G_MAX * headDim 个 float
    TBuf<> pcOutBuff_;        // 16KB：输出行组 G_MAX * headDim 个 OUT_T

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
        // UB 预算（实算）：主 phase 合计 190,976B / 196,608B，余 5,632B
        //（含本块 10,752 + kvqTmp 3,072 + host 写回中转 1,024）。
        // stage[0..2] 不再开独立 TBuf：全部三块放 inputBuff1 的 nope 面尾部
        //（绑定在 InitBuffers 末尾 kvMergUb_ 就绪后），腾出 10,752B 留作 UB 余量。
        // stage[1..2] 不新开 TBuf：KVQ 只占 inputBuff1 里 KVQ_RING_SLOTS 个环槽，
        // nope 面 [KVQ_STAGE1_OFF, MERGE_PLANE_ROPE_BASE) 这 16,384B 闲置，正好放两个 stage。
        // ★ 别名安全性：这段本来就落在 mm1/mm2 ping-pong 区内，而现有代码的环槽早已覆盖整个
        //   inputBuff1 ⇒ 没有引入新的别名风险；跨 loop 的 MTE2↔V 顺序仍由 kernel 侧
        //   `V_MTE2(SYNC_MERGE_ALIAS_FLAG)` 夹子保证（MergeKv 退出前还会把 MTE3 全排空）。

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

        // host swap 656B/行：源行首只 16B 对齐（656 = 20.5 × 32B）⇒ 只能 DataCopyPad（字节粒度）。
        // ★★ 但 **blockLen 必须取 32B 的整数倍**：实测 blockLen=656（20.5 块）时，
        //   这条未对齐 DMA 会拖垮**整条 GM 通道**，连 AIC 的 mte2/fixpipe 一起被拉高：
        //     blockLen=656 + rightPad=16 → wall 1649.0 / aic_mte2 1035.4 / aic_fixpipe 955.6
        //     blockLen=672 + rightPad=0  → wall 1606.3 / aic_mte2  793.6 / aic_fixpipe 733.9
        //   （aic_mac 两次都是 244~245，AIC 的代码、字节数、指令数**完全没变**，
        //     纯粹是"每次 load 都现等"的延迟被这条非整块 DMA 放大。）
        //   代价：每行多读 [656,672) 这 16B —— 落在 staging 的 pad 区（反量化/scale 都不读它），
        //   所以数值完全等价（7 档 dmax 与基线逐位相同）。⚠ 副作用：最后一行会越界读 16B，
        //   依赖 host swap 区尾部有 ≥16B 余量（与 c8 的取法一致；若后续出现越界报错，改为对
        //   末行回退 blockLen=656 即可）。
        kvqSrcParams_.blockCount = 1U;
        kvqSrcParams_.blockLen   = static_cast<uint32_t>(KVQ_DST_ROW_BYTES);   // 672 = 21 × 32B
        kvqSrcParams_.srcStride  = 0U;
        kvqSrcParams_.dstStride  = 0U;
        kvqSrcPadParams_.isPad        = true;
        kvqSrcPadParams_.leftPadding  = 0U;
        kvqSrcPadParams_.rightPadding = 0U;   // 不再补零：多读的 16B 已在 pad 区
        kvqSrcPadParams_.paddingValue = static_cast<KVIN_T>(0);
        // The framework's hot/Host rows are 656B. Keep p34's 672B staging,
        // but never read past the last mapped Host row or overwrite a hot row.
        kvqTailSrcParams_ = kvqSrcParams_;
        kvqTailSrcParams_.blockLen = KVQ_SRC_ROW_BYTES;
        kvqTailSrcPadParams_ = kvqSrcPadParams_;
        kvqTailSrcPadParams_.rightPadding = KVQ_DST_ROW_BYTES - KVQ_SRC_ROW_BYTES;


        // host 写回中转：1024B（只搬 656B）。1KB = 32×32 ⇒ 不会因尾部不足 32B 再补一块。
        // 加这块后主 phase UB = 190,976B / 196,608B，余 5,632B。
        pipe->InitBuffer(asuCommitBuff_, ASU_HOST_COMMIT_UB);
        asuCommitUb_ = asuCommitBuff_.Get<KVIN_T>();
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
    // ★★ 保持 8KB 单行，勿扩：G1 实验（2026-11-02）证明仅把本块扩到 16KB（读写仍恒走
    //   Ub1、选址/重搬全部不动）就会让 B≥7 确定性 FAIL（dmax≈4.4e-3）。病因是 UB 池
    //   布局推移（srcBlkRowBuff_ 起址 +8KB）触发两 AIV subblock 的跨行覆写竞争——
    //   两个 subblock 的 TPipe 从同一物理 UB 分配、srcBlkRowUb_ 同址，"每核 ≥2 个
    //   token 行"时 sub1 的下一行 preload 会覆写 sub0 正在读的 host_block_table 行。
    //   p31/p32 布局下该竞争不发生；任何改动本块尺寸或其后 buffer 尺寸的行为
    //   都必须重测 B6/B7 边界档。详见 reports/HANDOFF_20261102_PLAN_U.md §四。
    pipe->InitBuffer(asuSrcAuxBuff_, ASU_ROUTE_ROW_ELM * static_cast<uint32_t>(sizeof(int32_t)));
    asuSrcTokRowUb_ = asuSrcAuxBuff_.Get<int32_t>();

    // host_block_table 整行预取槽（与 FUSED vector:363-364 同款）
    pipe->InitBuffer(srcBlkRowBuff_, SRC_BLK_ROW_MAX_ELEMS * static_cast<uint32_t>(sizeof(int32_t)));
    srcBlkRowUb_ = srcBlkRowBuff_.Get<int32_t>();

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

    if constexpr (KVQ) {
        // stage[1] / stage[2]：借用 nope 面尾部（见 KVQ_STAGE1_OFF 处注释）。
        // 索引按 1B 元素给，避免 half→int8 的 ReinterpretCast 在偏移上出歧义。
#if (KVQ_ROW1024 == 1)
        // P8：三槽放 rope 面之后的 [36,864B, 73,728)（字节偏移直接按 1B 元素给）
        kvqStageExt_[0] = inputBuff1.Get<KVIN_T>()[36864U];
        kvqStageExt_[1] = inputBuff1.Get<KVIN_T>()[36864U + KVQ_STAGE_BYTES];
        kvqStageExt_[2] = inputBuff1.Get<KVIN_T>()[36864U + 2U * KVQ_STAGE_BYTES];
#else
        kvqStageExt_[0] = inputBuff1.Get<KVIN_T>()[static_cast<uint32_t>(KVQ_STAGE1_OFF * sizeof(KV_T))];
        kvqStageExt_[1] = inputBuff1.Get<KVIN_T>()[static_cast<uint32_t>((KVQ_STAGE1_OFF + KVQ_STAGE_ELM) * sizeof(KV_T))];
        kvqStageExt_[2] = inputBuff1.Get<KVIN_T>()[static_cast<uint32_t>((KVQ_STAGE1_OFF + 2 * KVQ_STAGE_ELM) * sizeof(KV_T))];
#endif
    }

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
    constexpr uint32_t PC_W_BYTES   = 8192U;    // 统计区：(3*nSeg+2)*GA 个 fp32（nSeg<=8,GA=16 ⇒ 1,664B）
    // ★ 三块的字节数都从 PHASEC_G_MAX 派生（`asu_miss_pack_sfa_common.h` 是唯一真源）。
    //   P1 把 G_MAX 从 16 降到 8（merge 宽度 ×2，每 AIV 8 行），三块同步减半：
    //     累加行组 16*512*4=32768 → 8*512*4=16384；4-ring 131072 → 65536；输出 16384 → 8192。
    constexpr uint32_t PC_ACC_BYTES = PHASEC_G_MAX * 512U * static_cast<uint32_t>(sizeof(float));
    constexpr uint32_t PC_O_BYTES   = 4U * PC_ACC_BYTES;                         // 4-ring
    constexpr uint32_t PC_OUT_BYTES = PHASEC_G_MAX * 512U * 2U;                  // 输出按 2B 算
    // 合计 98,304B / 196,608B（phaseC 在 pipe->Reset() 之后独占 UB，余 98,304B）
    pipe->InitBuffer(pcWBuff_, PC_W_BYTES);
    pipe->InitBuffer(pcAccBuff_, PC_ACC_BYTES);
    pipe->InitBuffer(pcOBuff_, PC_O_BYTES);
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
    // 【P4】int8 摘除合并区别名夹子 ⇒ id=6 不再成对使用，两侧同门控（否则 Free 挂死）
    if (!KVQ || constInfo.splitKVNum <= 1U) {
        SetFlag<AscendC::HardEvent::V_MTE2>(SYNC_MERGE_ALIAS_FLAG);
    }
}

template <typename SFAT> __aicore__ inline void SFAVectorService<SFAT>::FreeEventID()
{
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF1_PONG_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_FLAG);
    WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_INPUT_BUF2_PONG_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF1_FLAG);
    WaitFlag<AscendC::HardEvent::MTE3_V>(SYNC_OUTPUT_BUF2_FLAG);
    // 【P4】同 AllocEventID：int8 侧不再置位
    if (!KVQ || constInfo.splitKVNum <= 1U) {
        WaitFlag<AscendC::HardEvent::V_MTE2>(SYNC_MERGE_ALIAS_FLAG);
    }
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
    } else if (constInfo.splitKVNum > 1U) {
        // ── P2-b：本段这一行没有任何有效 KV（actualSingleProcessSInnerSize == 0）──
        //   旧方案靠"整片 AsuZeroLse 预清零"保证 sum=max=0；现在由**即将写这块的同一个
        //   AIV subblock** 就地写 0 —— 同核同 subblock 同区间，程序序，无竞态。
        //   冷路径（生产 KV ≥ 64K 恒不触发），PIPE_ALL 足够，不引入新 event id。
        //   ★ 必须同时写 sum 与 max：只清 sum 而 max 留脏值时，merge 的
        //     mAll = max(脏 max, ...) 会把 exp(max_n - mAll) 打成 0 ⇒ 整行输出 0；
        //     脏 max 若是 NaN/inf 则整行 NaN。
        LocalTensor<float> z = lseZeroBuff_.Get<float>();      // 4KB = 1024 float
        const uint32_t zCap = 1024U;
        const uint32_t zRows = (rows > zCap) ? zCap : rows;
        Duplicate(z, 0.0f, zRows);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t off = 0U; off < rows; off += zRows) {
            const uint32_t n = ((rows - off) < zRows) ? (rows - off) : zRows;
            DataCopyExtParams pz;
            pz.blockCount = 1U;
            pz.blockLen   = n * static_cast<uint32_t>(sizeof(float));
            pz.srcStride  = 0U;
            pz.dstStride  = 0U;
            DataCopyPad(lseSumFdGm[rowBase + off], z, pz);
            DataCopyPad(lseMaxFdGm[rowBase + off], z, pz);
        }
        PipeBarrier<PIPE_ALL>();
    }
    // 非空段：上面 if 已写真实值；空段：由 P2-b 或 AsuZeroLseRows 写 0 ⇒ 合并时 c_n=0。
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
    // ★ UB 按全局下标布局 ⇒ 直接 GetValue(rowIdx)，与窗口化之前一致。
    //   上界 ASU_ROUTE_ROW_ELM 是编译期常量（不是 winBase_/winLen_）⇒ 这里不产生任何
    //   跨迭代活值；"rowIdx 落在窗内"由 MergeKv 的 O(1) 防呆在进内层循环之前保证。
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
    // ★ 优先读预取到 UB 的 block_table 行（与 FUSED vector:1074-1078 同款）：
    //   省掉每 miss 一次 GM 标量读；表太宽（> 1024 项）或 token 行与预取不符时回退 GM 直读。
    // ★ 必须用三目：只有「未预取 / token 行不匹配」时才发 GM 标量读。
    //   写成「先无条件读 gBlock 再 if/else」会每次多一次 GM 标量读（约 200+ cycle 延迟），
    //   实测让 fp16 的 B=64 从 1046 退到 1103（−5%）。
    const int32_t physBlock =
        (blkRowPreloaded_ && tokenRow == auxTokenRow_)
            ? srcBlkRowUb_.GetValue(static_cast<uint32_t>(blk))
            : asuSrcBtGm_.GetValue(static_cast<uint64_t>(tokenRow) *
                                       static_cast<uint64_t>(asuSrcTblW_) +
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
    // ★ 与 FUSED（vector:1034-1041）一致：用 int32 视图一次读两个 int16，UB 标量读减半。
    //   topk=2048 ⇒ 1024 对 ⇒ 每 token 省 1024 次标量读。asuSlotRow32Ub_ 是 asuSlotRowUb_ 的
    //   int32 重解释视图，AsuEncodeRouteRow 的原地编码对它同样可见。
    // ★★ UB 按**全局下标**布局（preload 把窗搬到 [winBase_, winEnd_)）⇒ 这里直接用 rowIdx0，
    //   与窗口化之前逐字相同：零减法、不引用 winBase_。这是本函数在 B=64 下被调 26 万次
    //   仍然不退化的唯一原因 —— 窗口状态一旦进入这个函数体，就会变成热循环里的跨迭代活值。
    int16_t v0;
    int16_t v1;
    if (likely((static_cast<uint32_t>(rowIdx0) & 1U) == 0U)) {
        const int32_t q = asuSlotRow32Ub_.GetValue(static_cast<uint32_t>(rowIdx0) >> 1U);
        v0 = static_cast<int16_t>(q);
        v1 = static_cast<int16_t>(q >> 16);
    } else {
        v0 = asuSlotRowUb_.GetValue(static_cast<uint32_t>(rowIdx0));
        v1 = asuSlotRowUb_.GetValue(static_cast<uint32_t>(rowIdx0 + 1));
    }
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
        DataCopyPad(keyGm_[MulInRow(dstOff)], kvqStageExt_[0][stageOff], p);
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

    if constexpr (KVQ) {
        // 量化档：先按 1B 行整体搬进 staging（672B/行），反量化留到流水第 ② 段一次做。
        // stage 指针在进入本槽时已算好（kvqFillUb_），逐行路径里零成本。
        // ★ 记录区偏移（recBase）这里**不算**：int8 的 dest 是 staging 行号 × 672B，
        //   与 planar 记录区无关；原先每行都白算一次 MulRec + 两次乘（标量是瓶颈）。
        LocalTensor<KVIN_T> &stage = kvqFillUb_;
        const int64_t stageOff = (mte2Size - mte3Size) * static_cast<int64_t>(KVQ_DST_ROW_BYTES);
        if (keyOffset >= 0) {
            // Hit：dest 池行宽 672B，32B 对齐 ⇒ DataCopy（blockLen 以 32B 计，21 块）
            if (asuDstRowBytes_ == KVQ_SRC_ROW_BYTES) {
                DataCopyPad(stage[stageOff], keyGm_[MulInRow(keyOffset)], kvqTailSrcParams_, kvqTailSrcPadParams_);
            } else {
                DataCopy(stage[stageOff], keyGm_[MulInRow(keyOffset)], kvqHitParams_);
            }
        } else {
            // Miss：host swap 行宽 656B（源行首仅 16B 对齐）⇒ 必须 DataCopyPad（字节粒度）。
            //   blockLen 用 672（21 × 32B）而不是 656：见 InitBuffers 里的实测记录，
            //   非 32B 整数倍的 DMA 会把 AIC 的 mte2/fixpipe 一起拖高 240µs。
            //   ★【P6 已试并回退 · 2026-11-02】偶 srcOff（srcOff×656 是 32 的倍数）时用
            //     普通 DataCopy(21 blk=672B) 替代 Pad 版、尾部 16B 落 pad 区不消费——
            //     数值正确（九档位精确）但 wall 1275/1284 vs p34 的 1254/1252（零收益
            //     略负）。⇒ Pad 版指令开销不是 mte2 差距的成因，672B 短 burst 的每条
            //     固定成本才是。勿再试。
            const int64_t srcOff = -static_cast<int64_t>(keyOffset) - 2;
#if (KVQ_COPYALL == 1)
            // 【P7 性能探针 · 2026-11-02】全部 miss 行无条件走普通 DataCopy（21 blk）。
            //   奇 srcOff 行的源地址仅 16B 对齐——本指令以 32B block 编码源址，
            //   数值必然错误（预期），只测 wall / aiv_mte2_time：若全量替换后 mte2
            //   显著下降 ⇒ Pad 版有隐藏成本（与 P6 结论矛盾，需复检）；若持平 ⇒
            //   铁证 672B 短 burst 固定成本是唯一成因。测完即还原。
            DataCopy(stage[stageOff], asuSrcKeyGm_[MulSrcRow(srcOff)], kvqHitParams_);
#else
            if (srcOff + 1 < asuHostBlocks_ * asuHostBs_) {
                DataCopyPad(stage[stageOff], asuSrcKeyGm_[MulSrcRow(srcOff)],
                            kvqSrcParams_, kvqSrcPadParams_);
            } else {
                DataCopyPad(stage[stageOff], asuSrcKeyGm_[MulSrcRow(srcOff)],
                            kvqTailSrcParams_, kvqTailSrcPadParams_);
            }
#endif
        }
        const int64_t kvqStageRow = mte2Size - mte3Size;
        mte2Size += 1;
        if (slot >= 0) {
            // 不在这里写回：入队，等本槽反量化完（MTE2_V 已全等）后由 CopyOutMrgeResult 连发。
            // 原先 WriteBackMiss 每行一次 `SetFlag+WaitFlag MTE2_MTE3`，等于每行把 MTE2 排空一次。
            // 批量写回：逐行入队，本槽反量化完（MTE2_V 已全等）后一次性连发。
            // 原先每行一次 WriteBackMiss ⇒ 每行把 MTE2 整条排空一次（miss 行占 10%，实测 −1.8%）。
            KvqQueueWriteBack(kvqStageRow, slot, kvqFillB_);
        }
        return;
    }
    if constexpr (!KVQ) {
        const int64_t recBase = static_cast<int64_t>(mergeMte3Idx % MERGE_RING_SLOTS) *
                                    static_cast<int64_t>(MERGE_SLOT_REC_ELEMS) +
                                MulRec(mte2Size - mte3Size);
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
            // 非量化档的 host 池行宽 = (headDim + headDimRope) 个元素 = 1152B，与 dest 行**同宽**。
            // 两处必须与 hit 分支一致，否则 miss 行整体错位：
            //   ① blockLen 必须含 rope（此前只写 headDim 的 1024B ⇒ rope 段根本没搬进来）
            //   ② 寻址必须用 MulRec（x576 元素）而不是 MulHd（x512 元素，那是"按 headDim 排布"的语义）
            intriParams.blockLen =
                static_cast<uint32_t>((constInfo.headDim + constInfo.headDimRope) * sizeof(KV_T));
            DataCopyPad(kvMergUb_[recBase], asuSrcKeyGm_[MulRec(srcOff)], intriParams, padParams);
        }
        mte2Size += 1;
        if (slot >= 0) {
            WriteBackMiss(recBase, recBase, slot, bIdx);
        }
    }
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::KvqQueueWriteBack(int64_t stageRow, int32_t slot, int64_t b)
{
    if (slot < 0 || static_cast<int64_t>(slot) >= hitSegLen_) {
        return;
    }
    if (kvqWbCnt_[b] >= static_cast<int32_t>(KVQ_STAGE_ROWS)) {
        return;   // stage 只有 16 行、flush 判据保证不会超；兜一层防越界
    }
    kvqWbStage_[b][kvqWbCnt_[b]] = static_cast<int32_t>(stageRow);
    kvqWbSlot_[b][kvqWbCnt_[b]]  = slot;
    ++kvqWbCnt_[b];
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::KvqFlushWriteBack(LocalTensor<KVIN_T> &stage, int64_t b)
{
#if (KVQ_PROBE == 2)
    kvqWbCnt_[b] = 0;   // PROBE2: 不回填 host 池（数值会错，只看性能）
    return;
#endif
    if (kvqWbCnt_[b] <= 0) {
        return;
    }
    // 调用前置条件：本槽的 MTE2_V 已经等过（stage 已落定），所以这里不再等待。
    DataCopyExtParams p;
    p.blockCount = 1U;
    p.srcStride  = 0U;
    p.dstStride  = 0U;
    p.blockLen   = static_cast<uint32_t>(asuDstRowBytes_);
    for (int32_t i = 0; i < kvqWbCnt_[b]; ++i) {
        DataCopyPad(keyGm_[MulInRow(hitSegBase_ + static_cast<int64_t>(kvqWbSlot_[b][i]))],
                    stage[static_cast<int64_t>(kvqWbStage_[b][i]) *
                          static_cast<int64_t>(KVQ_DST_ROW_BYTES)],
                    p);
    }
    kvqWbCnt_[b] = 0;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::CopyInKv(int64_t &mte2Size, int64_t mte3Size, int64_t mergeMte3Idx,
                                                        int64_t ko0, int64_t ko1,
                                                        int32_t slot0, int32_t slot1)
{
    // ── 非量化档：两个位置「同源且都有效」且**源位置相邻**时，合成一条 blockCount=2 的搬运 ──
    //   与 FUSED（vector:1216-1270）同款，但多加一条 diff 上限：
    //   FUSED 的 topk 是连续的（相邻两项源位置差 ~1），stride 很小；
    //   我方的 offload_query 是**稀疏 topk**，相邻两项的源位置可能相差几百行，
    //   blockCount=2 + 巨大 srcStride 会退化成极慢的 strided 访问（实测 B=1 从 124→320µs）。
    //   故只在 diff 小（同一 sparse block 内相邻）时才合批，其余走逐行连续搬。
    constexpr int64_t kPairCopyMaxDiff = 2;
    // ── 量化档：两个位置都 hit 且 dest 槽号相邻时，合成一条 blockCount=2 的搬运 ──
    //   为什么覆盖率高：membership 的槽号在 identity 布局下就是 topk 项自己的下标
    //   （mkcase 的 slot_of_q = arange），所以相邻两项都 hit 时 diff 恒为 1
    //   ⇒ hit=0.9 时约 81% 的 pair 能合。原先 int8 恒走逐行单搬，MTE2 指令数是
    //   fp16 的 2 倍，而搬运量只有 fp16 的 58%（实测 B=64 的 aiv_mte2 1468 vs 786）。
    //   diff 上限沿用 fp16 的 kPairCopyMaxDiff：srcStride 是 uint16（32B 单位），
    //   留上限既防溢出，也避免稀疏 topk 下的大 stride 退化成慢速 strided 访问。
    //   hit 行的 slot 为 -1，本就不写回 host 池，故合批不需要 WriteBackMiss。
    if constexpr (KVQ) {
        if (ko0 >= 0 && ko1 >= 0) {
            const int64_t diff = (ko0 > ko1) ? (ko0 - ko1) : (ko1 - ko0);
            constexpr int64_t kRowBlk =
                static_cast<int64_t>(KVQ_DST_ROW_BYTES) >> 5;   // 672B = 21 x 32B
            if (diff >= 1 && diff <= kPairCopyMaxDiff) {
                LocalTensor<KVIN_T> &stage = kvqFillUb_;
                const int64_t stageOff =
                    (mte2Size - mte3Size) * static_cast<int64_t>(KVQ_DST_ROW_BYTES);
                const int64_t start = (ko0 <= ko1) ? ko0 : ko1;
                DataCopyParams pairParams;
                pairParams.blockCount = 2U;
                pairParams.blockLen   = static_cast<uint16_t>(kRowBlk);
                pairParams.srcStride  = static_cast<uint16_t>((diff - 1) * kRowBlk);
                pairParams.dstStride  = 0U;
                if (asuDstRowBytes_ == KVQ_SRC_ROW_BYTES) {
                    DataCopyExtParams packed = kvqTailSrcParams_;
                    packed.blockCount = 2U;
                    packed.srcStride = static_cast<uint32_t>((diff - 1) * asuDstRowBytes_);
                    DataCopyPad(stage[stageOff], keyGm_[MulInRow(start)], packed, kvqTailSrcPadParams_);
                } else {
                    DataCopy(stage[stageOff], keyGm_[MulInRow(start)], pairParams);
                }
                mte2Size += 2;
                return;
            }
        }
    }
    if constexpr (!KVQ) {
        const bool k0Valid = (ko0 != static_cast<int64_t>(ASU_ENC_NULL));
        const bool k1Valid = (ko1 != static_cast<int64_t>(ASU_ENC_NULL));
        if (k0Valid && k1Valid && ((ko0 >= 0) == (ko1 >= 0))) {
            const int64_t s0 = (ko0 >= 0) ? ko0 : (-ko0 - 2);
            const int64_t s1 = (ko1 >= 0) ? ko1 : (-ko1 - 2);
            const int64_t diff = (s0 > s1) ? (s0 - s1) : (s1 - s0);
            if (diff >= 1 && diff <= kPairCopyMaxDiff) {
                const int64_t srcStrideB = MulRec(diff - 1) * static_cast<int64_t>(sizeof(KV_T));
                if (srcStrideB < static_cast<int64_t>(0x7FFFFFFF)) {
                    const int64_t start = (s0 <= s1) ? s0 : s1;
                    const int64_t recBase =
                        static_cast<int64_t>(mergeMte3Idx % MERGE_RING_SLOTS) *
                            static_cast<int64_t>(MERGE_SLOT_REC_ELEMS) +
                        MulRec(mte2Size - mte3Size);
                    DataCopyExtParams p;
                    p.blockCount = 2U;
                    p.blockLen   = static_cast<uint32_t>(
                        (constInfo.headDim + constInfo.headDimRope) * sizeof(KV_T));
                    p.srcStride  = static_cast<uint32_t>(srcStrideB);
                    p.dstStride  = 0U;
                    DataCopyPadExtParams<KV_T> padParams;
                    if (ko0 >= 0) {
                        DataCopyPad(kvMergUb_[recBase], keyGm_[MulRec(start)], p, padParams);
                    } else {
                        DataCopyPad(kvMergUb_[recBase], asuSrcKeyGm_[MulRec(start)], p, padParams);
                    }
                    mte2Size += 2;
                    if (ko0 < 0) {
                        // 两条都是 miss：合批后 UB 里按源偏移升序排列，回写时 slot 要与记录槽对齐
                        const bool z0First = (s0 <= s1);
                        const int64_t recNext = recBase + static_cast<int64_t>(MERGE_REC_ELEMS);
                        WriteBackMiss(recBase, recBase, z0First ? slot0 : slot1, 0U);
                        WriteBackMiss(recNext, recNext, z0First ? slot1 : slot0, 0U);
                    }
                    return;
                }
            }
        }
    }
    // 【暂缓】int8 hit 合批（P3）已试过 blockCount=2 的 DataCopy 版本：
    //   B=1（nSeg=4）PASS，但 B=8/B=16（nSeg=1）FAIL dmax≈5e-3，补了 WriteBackMiss
    //   两次写回后仍 FAIL ⇒ 不是漏写回，是合批搬运本身在某档不一致，需再定位。
    //   先回退，保留 P0（整行 Cast + 删 barrier，已实测 B=64 −25.4%）。
    const uint32_t bIdx = 0U;
    CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, ko0, slot0, bIdx);
    CopyInSingleKv(mte2Size, mte3Size, mergeMte3Idx, ko1, slot1, bIdx);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::CopyOutMrgeResult(int64_t mte2Size, int64_t mte3Size,
                                                                 int64_t s2GmStartOffset, int64_t mergeMte3Idx,
                                                                 const RunInfo &runInfo)
{
    // ★ int8（KVQ）不再走这里：出向由三阶段流水线的 KvqOutSlot 负责，
    //   「MTE2 全等 → V → V_MTE3 全等 → 出向」那段串行代码已整体删除。
    //   下面保留 fp16 分支（与改造前逐字节一致）。
    if constexpr (KVQ) {
        (void)mte2Size; (void)mte3Size; (void)s2GmStartOffset; (void)mergeMte3Idx; (void)runInfo;
        return;
    }
    if (mte2Size <= mte3Size) {
        return;
    }
    // 非量化档：出向 DataCopyPad 直接读 kvMergUb_（由 MTE2 写），必须等 MTE2 全等。
    SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = mte2Size - mte3Size;
    dataCopyParams.blockLen = constInfo.headDim * sizeof(KV_T);
    dataCopyParams.dstStride = 0;

    dataCopyParams.srcStride = MERGE_UB_KV_GAP_BLK;
    DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 +
                           MulHd(s2GmStartOffset + mte3Size)],
                kvMergUb_[mergeMte3Idx % MERGE_RING_SLOTS * MERGE_SLOT_REC_ELEMS], dataCopyParams);

    dataCopyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
    dataCopyParams.srcStride = MERGE_UB_ROPE_GAP_BLK;
    DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 + 512 * 512 +
                           MulHdr(s2GmStartOffset + mte3Size)],
                ropeMergUb_[mergeMte3Idx % MERGE_RING_SLOTS * MERGE_SLOT_REC_ELEMS], dataCopyParams);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::KvqDequantChunk(int64_t rows, int64_t slot, int64_t baseRow,
                                                               LocalTensor<KVIN_T> &stage)
{
    if (rows <= 0) {
        return;
    }
    // ⚠ 本函数**不再**自己做 MTE2_V 全等：调用方负责对"本 chunk 的 MTE2 已完成"打标/等待。
    //   这样调用方才能把本 chunk 的反量化排到**下一 chunk 的 MTE2 发出之后**，形成 MTE2/V 重叠。
    //     · 半区 0：staged 达到 8 行时 SetFlag，达到 10 行（下一半区首对已发出）时再 Wait+反量化
    //     · 尾块  ：CopyOutMrgeResult 里补一次全等
    // planar 两个面的基址（元素单位）。行距单位一律 32B DataBlock：
    //   nope 面行距 = 512 元素 × 2B / 32 = 32 block（= 4 组 × 8 block，**能被 8 切整**）
    //   rope 面行距 =  64 元素 × 2B / 32 =  4 block
    //   staging 行距 = 672B / 32 = 21 block
    const int64_t nopeBase = KvqNopeBase(slot) + baseRow * static_cast<int64_t>(MERGE_REC_KV_ELEMS);
    const int64_t ropeBase = KvqRopeBase(slot) + baseRow * static_cast<int64_t>(MERGE_REC_ROPE_ELEMS);
    const int64_t srcRowB  = baseRow * static_cast<int64_t>(KVQ_DST_ROW_BYTES);
    constexpr uint16_t kNopeRep = MERGE_PLANE_NOPE_REP_BLK;   // 32
    constexpr uint16_t kRopeRep = MERGE_PLANE_ROPE_REP_BLK;   // 4
    constexpr uint16_t kSrcRep  = static_cast<uint16_t>(KVQ_DST_ROW_BYTES / 32U);   // 21
    // 单条 Cast repeat 的宽度：手册「数据类型转换的 mask 会按输入/输出中 sizeof 较大者筛选」
    //   ⇒ int8→half 时 mask 按 half 计，128 half = 256B 输出 / 128B 输入（正好一个满 repeat），
    //   所以 512 元素 = 4 条 Cast，repeatTimes 走**行**维。
    constexpr uint64_t kCastLen = 128U;
    constexpr uint8_t  kSegs    = static_cast<uint8_t>(KVQ_NOPE_BYTES / kCastLen);   // 512/128 = 4
    constexpr uint32_t kGroups  = KVQ_NOPE_BYTES / KVQ_GROUP_ELM;                    // 4
    const uint8_t rTimes = static_cast<uint8_t>(rows);

    if constexpr (!IsSameType<KV_T, bfloat16_t>::value) {
        // scale 广播缓冲 = 每行 kGroups 个 32B block（planar 下压到 4 块/行）。outputBuff2 4KB
        // ⇒ rows 必须 ≤ MERGE_SLOT_TOKENS(16)。staging 只有 16 槽、flush 判据保证不会超，
        // 这里显式兜一层：越界会写穿 outputBuff2（紧邻其它 buffer）。
        if (unlikely(rows > static_cast<int64_t>(KVQ_STAGE_ROWS))) {
            AscendC::Trap();
            return;
        }

        // ── ① int8 → half：**4 条 Cast 覆盖 rows 行 × 512 元素**，落到 nope 面 ──────────
        //   一个 repeat 内 8 个 DataBlock 连续（=128 half），相邻 repeat 跳一个面内行距 32 block。
        for (uint8_t g = 0; g < kSegs; ++g) {
            Cast(kvMergUb_[nopeBase + static_cast<int64_t>(g) * static_cast<int64_t>(kCastLen)],
                 stage[srcRowB + static_cast<int64_t>(g) * static_cast<int64_t>(kCastLen)],
                 AscendC::RoundMode::CAST_NONE, kCastLen, rTimes,
                 {1, 1, kNopeRep, kSrcRep});
        }

        // ── ② rope 段原样搬（staging 里已是 half，不经反量化），落到 rope 面 ──────────
        //   一条 Adds(+0) 覆盖 rows 行：mask=64 half（=128B = 4 个 block），
        //   dst 行距 4 block（rope 面行距）、src 行距 21 block。
        {
            const LocalTensor<KV_T> ropeSrc =
                stage[srcRowB + static_cast<int64_t>(KVQ_NOPE_BYTES)].template ReinterpretCast<KV_T>();
            Adds(kvMergUb_[ropeBase], ropeSrc,
                 static_cast<KV_T>(0), static_cast<uint64_t>(KVQ_ROPE_BYTES / sizeof(KV_T)),
                 rTimes, {1, 1, kRopeRep, kSrcRep});
        }
        // ★ 整个 batch 只发 1 条 barrier：① 的 Cast 结果要等它之后才能被 ④ 的 Mul 读。
        PipeBarrier<PIPE_V>();

        // ── ③ scale 全向量链路：收集 → Cast → Brcb（**零标量读 staging**）──────────
        //   gather：staging 每行 [640,672) 恰为 1 个 32B block（8×fp32，前 4 个有效），
        //           先按 rows 条逐行搬（见下方红线），收集成连续 rows×32B。
        //   Brcb  ：每 repeat 读 8 个元素填 8 个 DataBlock，一个元素复制满一个 32B block；
        //           dstRepStride = **4**（< 每 repeat 写出的 8 块）⇒ 后一个 repeat 覆盖前一个的
        //           后 4 块，最终只保留 4 个有效块/行：block `4r+g` = s_{r,g} 的 16 份副本。
        //           ⚠ 这个"覆盖写"是友商 C8 在 arch22 上的既有做法
        //             （sfa_offload_c8_service_vector_mla.h:1046 `Brcb(..., dealRow, {1, 4})`）。
        //           为什么要 4 块/行：④ 的 `src1RepStride` 必须等于"每行的 block 数"，
        //           一个 repeat 消费 1 个 scale block ⇒ 4 组对应 4 块/行。
        LocalTensor<float> scaleSrcF  = stage.template ReinterpretCast<float>();
        LocalTensor<float> scaleTmpF  = kvqF32Ub_;    // 512 float = 2KB ≥ rows×8 = 128 float
        LocalTensor<half>  scaleTmpH  = kvqHalfUb_;   // 512 half  = 1KB ≥ rows×8 = 128 half
        LocalTensor<half>  antiScaleH = outputBuff2.template Get<half>();   // 4KB ≥ rows×4×32B
        constexpr uint32_t kScaleFloatIdx = KVQ_SCALE_OFF / sizeof(float);   // 640/4 = 160
        // gather：staging 每行 [640,672) 恰为 1 个 32B block（8×fp32，前 4 个有效），
        //   收集成连续 rows×32B。**一条** UB→UB 高维 DataCopy 即可：
        //   官方 data_path 表明确「UB→UB 的 DataCopy 由 PIPE_V 执行」，所以只需 PipeBarrier<PIPE_V>，
        //   不用 MTE 事件（.../basic_api/data_move_guide/overview/data_path.html）；
        //   高维切分的 blockCount/blockLen/srcStride/dstStride 单位都是 32B DataBlock
        //   （.../data_move/DataCopy_UBToUB_highdim_split.html）。
        //   基线 C8 就是这么取的（sfa_offload_c8_service_vector_mla.h:1037-1044，
        //   blockCount=rows / blockLen=1 / srcStride=672/32=21），比逐行 16 条省 15 条标量发射。
        DataCopyParams scaleParams;
        scaleParams.blockCount = static_cast<uint16_t>(rows);
        scaleParams.blockLen   = 1U;
#if (KVQ_SCALE_GATHER == 1)
        scaleParams.srcStride  = static_cast<uint16_t>(KVQ_DST_ROW_BYTES / 32U);        // 21：按"步长"语义
#else
        scaleParams.srcStride  = static_cast<uint16_t>(KVQ_DST_ROW_BYTES / 32U - 1U);   // 20：按"间隔"语义
#endif
        scaleParams.dstStride  = 0U;
#if (KVQ_SCALE_GATHER == 0)
        // 历史写法（逐行 16 条），仅作回退对照
        for (int64_t r = 0; r < rows; ++r) {
            DataCopyParams one = scaleParams;
            one.blockCount = 1U;
            one.srcStride  = 0U;
            DataCopy(scaleTmpF[static_cast<int64_t>(r) * 8],
                     scaleSrcF[srcRowB / static_cast<int64_t>(sizeof(float)) + kScaleFloatIdx +
                               static_cast<int64_t>(r) *
                                   (static_cast<int64_t>(KVQ_DST_ROW_BYTES) / 4)],
                     one);
        }
#else
        DataCopy(scaleTmpF,
                 scaleSrcF[srcRowB / static_cast<int64_t>(sizeof(float)) + kScaleFloatIdx],
                 scaleParams);
#endif
        PipeBarrier<PIPE_V>();
        Cast(scaleTmpH, scaleTmpF, AscendC::RoundMode::CAST_NONE,
             static_cast<uint64_t>(rows) * 8U);
        PipeBarrier<PIPE_V>();
#if (KVQ_MUL_MODE == 0)
        Brcb(antiScaleH, scaleTmpH, rTimes, {1, 8});   // 8 块/行（旧表，mode0 专用）
#else
        Brcb(antiScaleH, scaleTmpH, rTimes, {1, 4});   // 4 块/行、行主序（同 C8 :1046）
#endif
        PipeBarrier<PIPE_V>();
        // ── ④ 广播乘（scale 逐组广播）──────────────────────────────────────────────
        // ★★ 官方手册结论（此前"half 双目多 repeat 不成立"的判断是**错的**，不要再据此绕路）：
        //   · `Mul` 页自带样例就是多 repeat 且每 repeat 跨 8 个 DataBlock：
        //       `Mul(dst, src0, src1, mask=128, repeatTimes=4, {1,1,1,8,8,8})`
        //     （https://asc.gitcode.com/api/SIMD-API/basic_api/memory_vector_compute/basic_arithmetic/Mul.html）
        //   · 参数单位**一律 32B DataBlock**；repeat 内 8 块由 blkStride 决定、repeat 间由 repStride 决定
        //     （.../SIMD_compute/high_dim_split.html）；repeatTime ∈ [0,255]，half 的 mask ≤ 128。
        //   · 广播：`src1BlkStride=0` ⇒「源操作数始终复用第一个 DataBlock」
        //     ⇒ 配合 `src1RepStride=1` 正好是"每 repeat 换一个 scale block、repeat 内 8 块同一个 scale"。
        //   · 真红线只有一条：跨 repeat 时「前序 dst 与后序 src/dst 重叠」不受支持
        //     （.../general_description_and_constraints.html）。这里每个 repeat 只碰自己那一行的
        //     8 个 block，互不重叠 ⇒ 就地乘（dst==src0）合法。
        //   以前四次失败的签名（dmax 2.5e-2）是 **repStride 填了行距 32 去覆盖"一行的 4 个组"**：
        //   组间距是 8 block，跳 32 就跑到别的行去了。mode1/mode2 分别给出两种正确几何。
#if (KVQ_MUL_MODE == 2)
        // kGroups 条指令覆盖本槽全部 rows 行：一条 = 一个组的 16 行（repeat 前进 1 行 = 32 block）
        for (uint32_t g = 0U; g < kGroups; ++g) {
            const int64_t off = nopeBase + static_cast<int64_t>(g) * static_cast<int64_t>(KVQ_GROUP_ELM);
            Mul(kvMergUb_[off], kvMergUb_[off],
                antiScaleH[static_cast<int64_t>(g) * 16],
                static_cast<uint64_t>(KVQ_GROUP_ELM), static_cast<uint8_t>(rTimes),
                {1, 1, 0,
                 static_cast<uint8_t>(MERGE_PLANE_NOPE_REP_BLK),     // dstRep = 行距 32 block
                 static_cast<uint8_t>(MERGE_PLANE_NOPE_REP_BLK),     // src0Rep = 同上
                 // src1Rep = 每行前进 **kGroups 个 block**：Brcb{1,4} 是行主序 4 块/行，
                  //   第 i 行第 g 组的 scale 落在 block (4i+g) ⇒ 步长必须是 4，不是 1。
                 static_cast<uint8_t>(kGroups)});
        }
#elif (KVQ_MUL_MODE == 1)
        // rows 条指令，每条覆盖本行的 4 个组（repeat 前进 1 组 = 8 block）
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t off = nopeBase + r * static_cast<int64_t>(MERGE_REC_KV_ELEMS);
            Mul(kvMergUb_[off], kvMergUb_[off], antiScaleH[r * 4 * 16],
                static_cast<uint64_t>(KVQ_GROUP_ELM), static_cast<uint8_t>(kGroups),
                {1, 1, 0,
                 static_cast<uint8_t>(KVQ_GROUP_ELM * static_cast<uint32_t>(sizeof(KV_T)) / 32U),   // 8
                 static_cast<uint8_t>(KVQ_GROUP_ELM * static_cast<uint32_t>(sizeof(KV_T)) / 32U),
                 1});
        }
#else
        // mode0 = 历史写法（64 条/槽，每条 1 个 repeat），仅作回退对照
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t rec = nopeBase + r * static_cast<int64_t>(MERGE_REC_KV_ELEMS);
            for (uint32_t g = 0U; g < kGroups; ++g) {
                Mul(kvMergUb_[rec + static_cast<int64_t>(g) * static_cast<int64_t>(KVQ_GROUP_ELM)],
                    kvMergUb_[rec + static_cast<int64_t>(g) * static_cast<int64_t>(KVQ_GROUP_ELM)],
                    antiScaleH[(static_cast<int64_t>(r) * 8 + static_cast<int64_t>(g)) * 16],
                    static_cast<uint64_t>(KVQ_GROUP_ELM), static_cast<uint8_t>(1),
                    {1, 1, 0, 1, 1, 1});
            }
        }
#endif
        PipeBarrier<PIPE_V>();
    } else {
        // bf16 档：arch22 的 Muls / Mul 不支持 bfloat16，保留 f32 路径（含标量读 scale）
        const LocalTensor<float> kvqSrcF32 = stage.template ReinterpretCast<float>();
        SetFlag<AscendC::HardEvent::MTE2_S>(6);
        WaitFlag<AscendC::HardEvent::MTE2_S>(6);
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t rec     = nopeBase + r * static_cast<int64_t>(MERGE_REC_KV_ELEMS);
            const int64_t rrec    = ropeBase + r * static_cast<int64_t>(MERGE_REC_ROPE_ELEMS);
            const int64_t srcByte = srcRowB + r * static_cast<int64_t>(KVQ_DST_ROW_BYTES);
            Cast(kvqHalfUb_, stage[srcByte], AscendC::RoundMode::CAST_NONE,
                 static_cast<uint64_t>(KVQ_NOPE_BYTES));
            PipeBarrier<PIPE_V>();
            Cast(kvqF32Ub_, kvqHalfUb_, AscendC::RoundMode::CAST_NONE,
                 static_cast<uint64_t>(KVQ_NOPE_BYTES));
            PipeBarrier<PIPE_V>();
            for (uint32_t j = 0U; j < KVQ_NOPE_BYTES / KVQ_GROUP_ELM; ++j) {
                const float scale = kvqSrcF32.GetValue(
                    (srcByte + static_cast<int64_t>(KVQ_SCALE_OFF)) / 4 + static_cast<int64_t>(j));
                Muls(kvqF32Ub_[static_cast<int64_t>(j * KVQ_GROUP_ELM)],
                     kvqF32Ub_[static_cast<int64_t>(j * KVQ_GROUP_ELM)], scale,
                     static_cast<uint64_t>(KVQ_GROUP_ELM));
            }
            PipeBarrier<PIPE_V>();
            Cast(kvMergUb_[rec], kvqF32Ub_, AscendC::RoundMode::CAST_RINT,
                 static_cast<uint64_t>(KVQ_NOPE_BYTES));
            PipeBarrier<PIPE_V>();
            const LocalTensor<KV_T> ropeSrc =
                stage[srcRowB + r * static_cast<int64_t>(KVQ_DST_ROW_BYTES) +
                            static_cast<int64_t>(KVQ_NOPE_BYTES)]
                    .template ReinterpretCast<KV_T>();
            DataCopyParams ropeP;
            ropeP.blockCount = 1U;
            ropeP.blockLen   = static_cast<uint16_t>(KVQ_ROPE_BYTES / 32U);   // 128B = 4 block
            ropeP.srcStride  = 0U;
            ropeP.dstStride  = 0U;
            DataCopy(kvMergUb_[rrec], ropeSrc, ropeP);
            PipeBarrier<PIPE_V>();
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// KVQ 三阶段流水线（MTE2 → V → MTE3）
//
//   为什么要重排：改造前每个 16 行槽在 CopyOutMrgeResult 里做三次「整条 pipe 排空」
//     SetFlag+WaitFlag<MTE2_V>  → 全等 #1（staging 落定）
//     SetFlag+WaitFlag<V_MTE3>  → 全等 #2（反量化落定）
//     SetFlag+WaitFlag<MTE2_MTE3> → 全等 #3（出向可发）
//   而且下一槽的 MTE2 必须等上面全做完才发出（staging 只有一份）⇒ 四深环退化成深度 1。
//   实测量化证据：AIV 四条 pipe 之和 2543.2 / aiv_total 1577.1 = 重叠率 38.0%
//   （友商 C8 是 2828.0 / 1259.3 = 55.5%，但我们每条 pipe 都更便宜）。
//
//   现在：stage 3 深 + 环槽 2 深，封第 k 槽时
//     ① 只发 SetFlag<MTE2_V>(k)           ← 不 Wait
//     ② 反量化第 k-1 槽（stage 已落定一格，Wait 恒满足）
//     ③ 出向第 k-2 槽（V_MTE3 已 set 一格，Wait 恒满足）
//   ⇒ MTE2(k) 的 DMA 与 V(k-1) 的向量链并发；V(k-1) 与 MTE3(k-2) 并发。
//   ★ 深度是算出来的，不是拍的（UB 只有 inputBuff1 内部可腾）：
//     stage 3 深 ⇒ stage[b] 被 b+3 复用，与 ②(b) 相隔 2 次封槽 ⇒ 零停顿；
//     环槽 2 深 ⇒ ③(k) 落后 ②(k) 一格、再隔 2 格才被 ②(k+2) 覆写 ⇒ 零停顿。
//     3×10,752 + 2×18,432 = 69,120 ≤ 73,728（stage 2 深 / 环槽 3 深是 76,800，放不下）。
// ─────────────────────────────────────────────────────────────────────────────
template <typename SFAT>
__aicore__ inline LocalTensor<typename SFAVectorService<SFAT>::KVIN_T>
SFAVectorService<SFAT>::KvqStageUb(int64_t b)
{
    return kvqStageExt_[b];
}

template <typename SFAT>
__aicore__ inline uint32_t SFAVectorService<SFAT>::KvqEvM2v(int64_t b) const
{
    // MTE2_V 的空闲 id 是 {1,3,4} 而不是连续段：2 被 SYNC_INPUT_BUF1_FLAG 占着
    return (b == 0) ? 1U : ((b == 1) ? 3U : 4U);
}

template <typename SFAT>
__aicore__ inline uint32_t SFAVectorService<SFAT>::KvqEvVm2(int64_t b) const
{
    // V_MTE2 的空闲 id 只有 {0,1,7}（2/3/4/5 被输入输出 ping-pong 占、6 是合并区别名夹子）
    return (b < 2) ? static_cast<uint32_t>(KVQ_EV_VM2_BASE + b) : 7U;
}

template <typename SFAT>
__aicore__ inline int64_t SFAVectorService<SFAT>::KvqRing(int64_t idx) const
{
    return idx % static_cast<int64_t>(KVQ_RING_SLOTS);
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::KvqPipeInit()
{
    kvqSealCnt_ = 0;
    kvqDeqCnt_  = 0;
    kvqOutCnt_  = 0;
    for (uint32_t b = 0U; b < KVQ_STAGES; ++b) {
        kvqWbCnt_[b] = 0;
    }
    for (int64_t r = 0; r < static_cast<int64_t>(KVQ_RING_SLOTS); ++r) {
        kvqSlotRows_[r]  = 0;
        kvqSlotGmRow_[r] = 0;
    }
    kvqFillB_  = 0;
    kvqFillUb_ = kvqStageExt_[0];
    // stage 的「可用」信号：每次调用都预置并在末尾收掉（只挡 MTE2，不阻塞标量/V，代价≈0）
    for (uint32_t b = 0U; b < KVQ_STAGES; ++b) {
        SetFlag<AscendC::HardEvent::V_MTE2>(KvqEvVm2(static_cast<int64_t>(b)));
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(KVQ_EV_M3M2_BASE + b);
    }
    // ⛔⛔ S4''（环槽出向信号跨调用常驻，配平不变量"每 id 未收信号恒 1"）在**干净卡 1** 上
    //   依然挂死（rc=124，3 个编译轮次、清了 atc_data 全部复现）⇒ 不是污染问题，是真实缺陷。
    //   差异只剩：FreeEventID 里的 KVQ drain 段 + MergeKv 末尾少收 2 条 MTE3_V。
    //   结论：本平台上**跨调用保留未收的 MTE3_V 信号会让下一次 launch 挂死**（机制未明，
    //   疑与 TPipe/系统对该 id 段的内部使用有关）。**不要再尝试任何形式的跨调用常驻。**
    for (uint32_t r = 0U; r < KVQ_RING_SLOTS; ++r) {
        SetFlag<AscendC::HardEvent::MTE3_V>(KVQ_EV_M3V_BASE + r);
    }
}

// 封槽：rows 行已全部搬进 stage[sealCnt % KVQ_STAGES]，推进流水一格
template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::KvqSealSlot(int64_t rows, int64_t gmRow,
                                                           const RunInfo &runInfo)
{
    if (rows <= 0) {
        // MergeKv acquired this stage before resolving the selected routes.
        // An all-padding stage launches no dequant/writeback work to return
        // these credits. Restore both so reacquisition and final drain finish.
        const int64_t b = kvqSealCnt_ % static_cast<int64_t>(KVQ_STAGES);
        SetFlag<AscendC::HardEvent::V_MTE2>(KvqEvVm2(b));
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(KVQ_EV_M3M2_BASE + b);
        return;
    }
    const int64_t k = kvqSealCnt_;
    const int64_t b = k % static_cast<int64_t>(KVQ_STAGES);
    const int64_t r = KvqRing(k);
    // ① 本槽最后一条 MTE2 已发出 —— 只打标，不等（关键：改造前这里紧跟一条 WaitFlag）
    SetFlag<AscendC::HardEvent::MTE2_V>(KvqEvM2v(b));
    // ③ 出向 k-2 槽（落后两格，V_MTE3 已在一格前 set）。**必须在写新槽元数据之前**：
    //    环槽 2 深 ⇒ (k-2)%2 == k%2，新元数据会覆盖掉正在出向那一槽的行数/GM 行号。
    if (kvqOutCnt_ < k - 1) {
        KvqOutSlot(kvqOutCnt_, runInfo);
        ++kvqOutCnt_;
    }
    // ② 反量化 k-1 槽（落后一格）
    //   （P5 曾把它移到 kqStageWait 处延迟执行，实测零收益，已回退到封槽点。）
    if (kvqDeqCnt_ < k) {
        KvqDequantSlot(kvqDeqCnt_);
        ++kvqDeqCnt_;
    }
    // ④ 登记新槽
    kvqSlotRows_[r]  = rows;
    kvqSlotGmRow_[r] = gmRow;
    ++kvqSealCnt_;
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::KvqDequantSlot(int64_t k)
{
    const int64_t b = k % static_cast<int64_t>(KVQ_STAGES);
    const int64_t r = KvqRing(k);
    LocalTensor<KVIN_T> stage = KvqStageUb(b);
    // ② 等本槽 MTE2 落定（一格前已打标 ⇒ 正常零停顿）
    WaitFlag<AscendC::HardEvent::MTE2_V>(KvqEvM2v(b));
    // 环槽 r 的上一次出向（③(k-2)）必须完成 —— V 等 MTE3（不能用 MTE3_MTE2，那只挡 MTE2）
    WaitFlag<AscendC::HardEvent::MTE3_V>(KVQ_EV_M3V_BASE + r);
#if (ASU_KVQ_DBG >= 2)
    // 诊断档：不反量化（V 不参与），但仍要维持 flag 配平
    kvqWbCnt_[b] = 0;
    SetFlag<AscendC::HardEvent::MTE2_MTE3>(KVQ_EV_M2M3_BASE);
    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(KVQ_EV_M2M3_BASE);
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(KVQ_EV_M3M2_BASE + b);
#else
    // miss 行回填 host 池（读 stage；MTE2 已等）
    // MTE2_V only orders the vector consumer; writeback runs on MTE3.
    // Give MTE3 its own dependency on the sealed stage's input DMA.
    SetFlag<AscendC::HardEvent::MTE2_MTE3>(KVQ_EV_M2M3_BASE);
    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(KVQ_EV_M2M3_BASE);
    KvqFlushWriteBack(stage, b);
    // stage 的行在回填 MTE3 读完之前不得被下一次 MTE2 覆写
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(KVQ_EV_M3M2_BASE + b);
    KvqDequantChunk(kvqSlotRows_[r], r, 0, stage);
#endif
    // stage 已读完（V 是最后一个读者）＋ 环槽反量化完成
    SetFlag<AscendC::HardEvent::V_MTE2>(KvqEvVm2(b));
    SetFlag<AscendC::HardEvent::V_MTE3>(KVQ_EV_VM3_BASE + (r & 1));
}

template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::KvqOutSlot(int64_t k, const RunInfo &runInfo)
{
    const int64_t r = KvqRing(k);
    WaitFlag<AscendC::HardEvent::V_MTE3>(KVQ_EV_VM3_BASE + (r & 1));
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = static_cast<uint32_t>(kvqSlotRows_[r]);
    dataCopyParams.blockLen   = constInfo.headDim * sizeof(KV_T);
    dataCopyParams.srcStride  = 0;   // planar：面内 rows 行连续
    dataCopyParams.dstStride  = 0;
    const int64_t gmRow = kvqSlotGmRow_[r];
    DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 + MulHd(gmRow)],
                kvMergUb_[KvqNopeBase(r)], dataCopyParams);
    dataCopyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
    DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 + 512 * 512 +
                           MulHdr(gmRow)],
                kvMergUb_[KvqRopeBase(r)], dataCopyParams);
    // 环槽 r 归还（下一次 ②(k+KVQ_RING_SLOTS) 的 V 会等它）
    SetFlag<AscendC::HardEvent::MTE3_V>(KVQ_EV_M3V_BASE + r);
}

// 收尾：把剩下所有已封槽反量化 + 出向（顺序不变，保证 gmRow 递增）
template <typename SFAT>
__aicore__ inline void SFAVectorService<SFAT>::KvqPipeTail(const RunInfo &runInfo)
{
    while (kvqDeqCnt_ < kvqSealCnt_) {
        KvqDequantSlot(kvqDeqCnt_);
        ++kvqDeqCnt_;
    }
    while (kvqOutCnt_ < kvqSealCnt_) {
        KvqOutSlot(kvqOutCnt_, runInfo);
        ++kvqOutCnt_;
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

    // ★★ INT8【2026-11-02 G1 终判 + p33】：重搬已整体删除（生产态）。
    //   三轮实验链最终结论（reports/HANDOFF_20261102_PLAN_U.md）：
    //   · 旧叙事"跨行流水竞争，重搬是必要同步"**已被推翻**——那是在 p30 布局下的表象。
    //   · G1 定罪：真正的变量是 **UB 池布局**。p30 布局里 aux(8KB) 与两 AIV subblock
    //     的跨行覆写竞争窗口重叠（srcBlkRowUb_ 物理同址），重搬的 MTE2 排空恰好起
    //     屏障作用；p32 布局（stage[0..2] 移入 inputBuff1 nope 面尾部，推移了 aux
    //     起址）让竞争窗口自然错开 ⇒ **重搬可安全删除**（九档+B6/B7 位精确验证）。
    //   · 注意：aux 仍须保持 8KB 单行（勿扩），扩容会重新引入布局推移风险（G1 FAIL）。
    if constexpr (KVQ) {
        // （每 s2 loop 的 oq 重搬 + MTE2_S(7) 排空已删除；oq 仅由 preload 按行搬入。）
    }

    bool needWaitMte3ToMte2 = true;
    if constexpr (KVQ) {
        // int8 走三阶段流水：环槽 / stage 的「可用」信号与计数器在这里统一初始化
        KvqPipeInit();
        needWaitMte3ToMte2 = false;   // 环槽由 V 写，环槽复用等放在 KvqDequantSlot 里
    } else {
        for (uint32_t r = 0; r < MERGE_RING_SLOTS; ++r) {
            SetFlag<AscendC::HardEvent::MTE3_MTE2>(r);
        }
    }
    int64_t s2GmStartOffset = GetSubBlockIdx() == 0 ? 0 : CeilDiv(s2Pair, 2L) * 2 * constInfo.sparseBlockSize;
    int64_t s2GmLimit = GetSubBlockIdx() == 0 ? CeilDiv(s2Pair, 2L) * 2 * constInfo.sparseBlockSize: s2ProcessSize;
    if (s2GmLimit > s2ProcessSize) {
        s2GmLimit = s2ProcessSize;
    }

    const int64_t s2LinearInit = s2GmStartOffset + s2IdxBase_;

    // ── 窗口防呆（O(1)，每个 s2 loop 一次，不进 512 对的内层）──────────────────────
    //   本 loop 消费的全局 topk 区间必须整体落在 [winBase_, winEnd_) 内。
    //   asuSlotRowUb_ **没有 GM 回退**（AsuResolveFromV 直接 GetValue）⇒ 越窗会静默读到
    //   窗口外的残留，表现为「数值错但不 Trap」。越界只可能来自两类错误：
    //     ① 窗口与段边界用了不同 perSeg（两处公式漂移）；
    //     ② 窗口没跟着换 token 刷新（漏调 AsuSetRouteWin / 提前用了上一轮的 curActualSeqLen）。
    //   两条都在这里一次性兜住。
    //   ★ 判据用**绝对下标**（beg vs winBase_/winEnd_），因为 UB 现在与全局下标同坐标系。
    if (asuRouteOn_) {
        const int64_t sbs  = constInfo.sparseBlockSize;
        const int64_t beg  = s2LinearInit / sbs;
        const int64_t need = (s2GmLimit - s2GmStartOffset + sbs - 1) / sbs;
        if (unlikely(winTokenRow_ != tokenRow) ||
            unlikely(beg < static_cast<int64_t>(winBase_)) ||
            unlikely(beg + need > static_cast<int64_t>(winEnd_))) {
            AscendC::Trap();
            return;
        }
    }
    int64_t topkGmIdxAcc       = s2LinearInit / constInfo.sparseBlockSize;
    // （oq 每 s2 loop 的 MTE2_S(7) Wait 已随重搬一起删除：oq 由 preload 按行搬入，
    //  AsuPreloadSlotMissRow 尾部的 SetFlag+WaitFlag<MTE2_S>(5) 已保证落定后才返回。）
    // KVQ 流水：下一次填充前是否要先等 stage 归还。
    // 初值 true ⇒ 首槽也走一次等待，正好吃掉 KvqPipeInit 的预置信号（Set/Wait 严格配平）。
    bool kqStageWait = true;
    for (int64_t s2GmOffsetArray = s2GmStartOffset; s2GmOffsetArray < s2GmLimit;
         s2GmOffsetArray += 2 * constInfo.sparseBlockSize,
         topkGmIdxAcc    += 2) {
        if constexpr (KVQ) {
            // 进入新槽的第一次填充前：确认这个 stage 已被 V（反量化）和 MTE3（miss 回填）读完。
            // stage 3 深 ⇒ 该 stage 上次服务的是「三槽前」，两个信号早已置位 ⇒ 实际零停顿。
            // （P5 曾把 ②反量化挪到此处延迟执行，实测零收益（1252→1279/1261），已回退。）
            if (kqStageWait) {
                const int64_t nb = kvqSealCnt_ % static_cast<int64_t>(KVQ_STAGES);
                WaitFlag<AscendC::HardEvent::V_MTE2>(KvqEvVm2(nb));
                WaitFlag<AscendC::HardEvent::MTE3_MTE2>(KVQ_EV_M3M2_BASE + nb);
                kvqFillB_  = nb;
                kvqFillUb_ = kvqStageExt_[nb];
                kqStageWait = false;
            }
        } else {
            if (needWaitMte3ToMte2) {
                WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % MERGE_RING_SLOTS);
                needWaitMte3ToMte2 = false;
            }
        }
        const int64_t topkGmIdx0 = topkGmIdxAcc;
        if (unlikely(topkGmIdx0 >= constInfo.sparseBlockCount)) {
            if constexpr (KVQ) {
                KvqSealSlot(mte2Size - mte3Size, s2GmStartOffset + mte3Size, runInfo);
                mte3Size = mte2Size;
                mergeMte3Idx++;
            } else {
                CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
                SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % MERGE_RING_SLOTS);
                mergeMte3Idx++;
            }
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
            // 全局下标直读（UB 按全局下标布局，窗由 preload 搬到 [winBase_, winEnd_)）
            ko0 = AsuResolveFromV(asuSlotRowUb_.GetValue(static_cast<uint32_t>(rowIdx0)),
                                  rowIdx0, tokenRow, slot0);
        }
        // Hit 的槽号 → dest 池绝对行号；Miss 的负编码原样透传（见 GetkeyOffset）
        ko0 = GetkeyOffset(ko0);
        ko1 = GetkeyOffset(ko1);
        bool runTaken = false;
#if (KVQ_RUNBATCH != 0)
        if constexpr (KVQ) {
            // ── 游程合批（run-length batching）────────────────────────────────────
            //   identity 布局下 membership 槽号 == topk 下标（mkcase slot_of_q=arange）
            //   ⇒ 相邻两个 hit 的 dest 源行在 keyGm_ 里**连续**；hit=p 时连跑长度 ~1/(1-p)=10。
            //   把「每对 1 条 blockCount=2」推广成「连续 hit 游程 1 条 blockCount=N」：
            //   13,000 条/核 → ~2,400 条/核，mte2 实测每条 ~0.0715µs 与条大小无关
            //   （fp16 0.070 vs int8 0.0715，每条成本相同）⇒ 条数就是唯一变量。
            //   游程判定 = 直接读 membership 的编码 e：hit 时 e = slot+1，期望
            //   e(rowIdx0+run) == slot0+run+1（槽号连续递增）；miss(e<=-1)/skip(e==0)/perm
            //   布局的乱序槽号都会 break ⇒ 布局无关，perm 下自动退化为 pair 合批。
            //   ★ 每次 peek 只有一次 UB 标量读（int16），替代该位置本来就要做的
            //     AsuResolveS2Pair 解析，标量成本不增反降。
            if (ko0 >= 0 && ko1 == ko0 + 1) {
                const int64_t staged = mte2Size - mte3Size;
                const int64_t cap = static_cast<int64_t>(MERGE_SLOT_TOKENS) - staged;
                const int64_t slot0 = ko0 - hitSegBase_;
                int64_t run = 2;
                while (run < cap &&
                       topkGmIdxAcc + run < static_cast<int64_t>(constInfo.sparseBlockCount) &&
                       s2GmOffsetArray + run < s2GmLimit) {
                    const int16_t ev =
                        asuSlotRowUb_.GetValue(static_cast<uint32_t>(rowIdx0 + run));
                    if (ev != static_cast<int16_t>(slot0 + run + 1)) {
                        break;
                    }
                    ++run;
                }
                if (run > 2) {
                    DataCopyParams runParams;
                    runParams.blockCount = static_cast<uint16_t>(run);
                    runParams.blockLen   = static_cast<uint16_t>(KVQ_DST_ROW_BYTES >> 5);  // 21
                    runParams.srcStride  = 0U;   // 源行连续（游程判定已保证）
                    runParams.dstStride  = 0U;   // staging 行连续
                    DataCopy(kvqFillUb_[staged * static_cast<int64_t>(KVQ_DST_ROW_BYTES)],
                             keyGm_[MulInRow(ko0)], runParams);
                    mte2Size += run;
                    // 本轮多消费了 (run-2) 个 topk 位置：直接推进 for 循环变量
                    //（循环自身还会 +2，合计恰好前进 run 个位置）
                    s2GmOffsetArray += (run - 2) * constInfo.sparseBlockSize;
                    topkGmIdxAcc += (run - 2);
                    runTaken = true;
                }
            }
        }
        if (!runTaken)
#endif
        {
            CopyInKv(mte2Size, mte3Size, mergeMte3Idx, ko0, ko1, slot0, slot1);
        }
        if ((mte2Size - mte3Size + 2 * constInfo.sparseBlockSize >
             (KVQ ? static_cast<int64_t>(KVQ_STAGE_ROWS) : static_cast<int64_t>(MERGE_SLOT_TOKENS))) ||
            s2GmOffsetArray + 2 * constInfo.sparseBlockSize >= s2GmLimit) {
            if constexpr (KVQ) {
                // 封槽：只打 MTE2 完成标；反量化上一槽 / 出向上一上槽在这里顺带推进
                KvqSealSlot(mte2Size - mte3Size, s2GmStartOffset + mte3Size, runInfo);
                mte3Size = mte2Size;
                mergeMte3Idx++;
                kqStageWait = true;
            } else {
                CopyOutMrgeResult(mte2Size, mte3Size, s2GmStartOffset, mergeMte3Idx, runInfo);
                mte3Size = mte2Size;
                SetFlag<AscendC::HardEvent::MTE3_MTE2>(mergeMte3Idx % MERGE_RING_SLOTS);
                mergeMte3Idx++;
                needWaitMte3ToMte2 = true;
            }
        }
    }

    if constexpr (KVQ) {
        // 收尾：把还在流水里的槽全部反量化 + 出向（必须在下面补零 / 退出前完成）
        KvqPipeTail(runInfo);
    }

    if (unlikely(s2GmStartOffset + mte2Size < s2GmLimit)) {
        // 补零槽号：KVQ 走 2 深环、fp16 走 4 深环
        const int64_t zSlot = KVQ ? KvqRing(kvqSealCnt_) : (mergeMte3Idx % MERGE_RING_SLOTS);
        SetFlag<AscendC::HardEvent::MTE3_V>(0);
        WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        if constexpr (!KVQ) {
            // int8 的环槽回收已改用 MTE3_V（见 KVQ_EV_M3V_BASE），这里没有 MTE3_MTE2 的生产者
            WaitFlag<AscendC::HardEvent::MTE3_MTE2>(zSlot);
        }
        // 补零源：KVQ 下需要 nope / rope 两面各一块（planar）；fp16 下是交错的一行。
        const int64_t zNope = KvqNopeBase(zSlot);
        const int64_t zRope = KvqRopeBase(zSlot);
        if constexpr (KVQ) {
            Duplicate(kvMergUb_[zNope], static_cast<KV_T>(0.0), MERGE_SLOT_TOKENS * MERGE_REC_KV_ELEMS);
            Duplicate(kvMergUb_[zRope], static_cast<KV_T>(0.0), MERGE_SLOT_TOKENS * MERGE_REC_ROPE_ELEMS);
        } else {
            Duplicate(kvMergUb_[static_cast<int64_t>(zSlot) * static_cast<int64_t>(MERGE_SLOT_REC_ELEMS)],
                      static_cast<KV_T>(0.0), MERGE_REC_ELEMS);
        }
        SetFlag<AscendC::HardEvent::V_MTE3>(0);
        WaitFlag<AscendC::HardEvent::V_MTE3>(0);

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = constInfo.headDim * sizeof(KV_T);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        const LocalTensor<KV_T> zeroNope = kvMergUb_[zNope];
        for (int64_t s2GmOffset = s2GmStartOffset + mte2Size; s2GmOffset < s2GmLimit; s2GmOffset++) {
            DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 + MulHd(s2GmOffset)],
                        zeroNope, dataCopyParams);
        }
        dataCopyParams.blockLen = constInfo.headDimRope * sizeof(KV_T);
        const int64_t ropeGmBase = MulHd(512);
        const LocalTensor<KV_T> zeroRope = kvMergUb_[zRope];
        for (int64_t s2GmOffset = s2GmStartOffset + mte2Size; s2GmOffset < s2GmLimit; s2GmOffset++) {
            DataCopyPad(kvMergeGm_[runInfo.loop % MERGE_CACHE_GM_BUF_NUM * 512 * 576 + ropeGmBase +
                                   MulHdr(s2GmOffset)],
                        zeroRope, dataCopyParams);
        }
        if constexpr (!KVQ) {
            SetFlag<AscendC::HardEvent::MTE3_MTE2>(zSlot);
        }
        mergeMte3Idx++;
    }
    if constexpr (KVQ) {
        // 环槽：等所有出向完成（每个槽最后一次 SetFlag 在这里收走，Set/Wait 配平）
        for (uint32_t r = 0; r < KVQ_RING_SLOTS; ++r) {
            WaitFlag<AscendC::HardEvent::MTE3_V>(KVQ_EV_M3V_BASE + r);
        }
        // stage：收掉 KvqPipeInit 预置的那一对信号（每次配平）
        for (uint32_t b = 0; b < KVQ_STAGES; ++b) {
            WaitFlag<AscendC::HardEvent::V_MTE2>(KvqEvVm2(static_cast<int64_t>(b)));
            WaitFlag<AscendC::HardEvent::MTE3_MTE2>(KVQ_EV_M3M2_BASE + b);
        }
    } else {
        for (uint32_t r = 0; r < MERGE_RING_SLOTS; ++r) {
            WaitFlag<AscendC::HardEvent::MTE3_MTE2>(r);
        }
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
    if (constInfo.splitKVNum <= 1U) {
        SetFlag<AscendC::HardEvent::MTE3_S>(SYNC_INPUT_V0BUF_FLAG);
        WaitFlag<AscendC::HardEvent::MTE3_S>(SYNC_INPUT_V0BUF_FLAG);
    }
    // ★ S-MTE3S：v0Valid 的写入槽本来就是 loop%4 轮转（与 GM 侧 MERGE_CACHE_GM_BUF_NUM=4
    //   同周期）⇒ 下一次调用写的是另一个槽，在飞的 512B DMA 读不到撕裂值；512B 里其余字节
    //   本就无意义。故这条每调用一次、阻塞标量的 `WaitFlag<MTE3_S>` 可以删。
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
            if constexpr (ASU_ENABLE_PHASE_C) {
                // phaseC 开启：切核时 softmax_max/sum 由各段写 FD 槽、最后 phaseC 统一合并，
                // 这里禁止再写最终 LSE（否则只有最后一段的值会覆盖上去）。
                if (constInfo.returnSoftmaxLse && !info.tndIsS2SplitCore) {
                    CopyFALseToGm(info, mSplitInfo, sumTensor, maxTensor);
                }
            } else {
                // phaseC 关闭：与 FUSED（vector:1467）逐字一致
                if (constInfo.returnSoftmaxLse) {
                    CopyFALseToGm(info, mSplitInfo, sumTensor, maxTensor);
                }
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
// FD lse 的**就地**补零：只清本核负责的 [segId][rowBegInSeg, rowBegInSeg+rows)。
// 与 AsuZeroLse 的分工差异（这是能删掉全片屏障① 的关键）：
//   AsuZeroLse 按 **core 序号**切整片（核 i 清 (seg=i/nSeg, token=i%nSeg)），
//   而核 i 真正写的是 (seg=i%nSeg, token=i/nSeg) —— 两者互为转置 ⇒ 必须一次全片屏障。
//   本函数只碰自己的 segId 段、且只碰本核这批 token 的行 ⇒ 与写侧同核同址，无跨核可见性问题。
// 调用条件：**只有本 s2 段为空**（s2Beg >= s2End，该段没有任何核会写）时才调用。
//   生产配置 KV ≥ 64K、topk=2048 ⇒ s2SplitNum=4=nSeg ⇒ 恒不触发，热路径零成本。
// 同步：冷路径，PIPE_ALL 足够；不引入新 event id（避免超出该 SoC 的 id 池）。
// ─────────────────────────────────────────────────────────────────────────────
template <typename SFAT>
__attribute__((noinline)) __aicore__ void SFAVectorService<SFAT>::AsuZeroLseRows(
    uint32_t rowBegInSeg, uint32_t rows)
{
    if (rows == 0U || constInfo.splitKVNum <= 1U || constInfo.fdRowsTotal == 0ULL) {
        return;
    }
    const uint64_t rowsTotal = constInfo.fdRowsTotal;
    // 越界守卫：宁可少写也不写穿到下一个 seg 区（那是别的核的地盘，会静默踩数据）
    if (static_cast<uint64_t>(rowBegInSeg) + static_cast<uint64_t>(rows) > rowsTotal) {
        return;
    }
    if (rows > 1024U) {          // lseZeroBuff_ = 4KB = 1024 float；mBaseSize=64，正常远小于此
        return;
    }
    const uint64_t beg = static_cast<uint64_t>(constInfo.segId) * rowsTotal +
                         static_cast<uint64_t>(rowBegInSeg);

    GlobalTensor<float> sumGm = FdLseSumGm();
    GlobalTensor<float> maxGm = FdLseMaxGm();
    LocalTensor<float>  z     = lseZeroBuff_.Get<float>();
    Duplicate(z, 0.0f, rows);
    PipeBarrier<PIPE_ALL>();
    DataCopyExtParams p;
    p.blockCount = 1U;
    p.blockLen   = rows * static_cast<uint32_t>(sizeof(float));   // 字节；非 32B 倍数也合法（Pad 版）
    p.srcStride  = 0U;
    p.dstStride  = 0U;
    DataCopyPad(sumGm[beg], z, p);
    DataCopyPad(maxGm[beg], z, p);
    PipeBarrier<PIPE_ALL>();     // 保证补零在屏障② 之前落到 GM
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
    // 统计区元素数（要与 phase_c.h 的分区严格一致）：
    //   max|sum|c 各 nSeg*GA(16) + mAll GA + tmp GA + invDen GA + wUb nSeg*(G_MAX*8) + invUb G_MAX*8
    const uint32_t wElems = (3U * nSeg + 3U) * 16U + nSeg * PHASEC_G_MAX * 8U + PHASEC_G_MAX * 8U;
    // UB 预算守卫：pcWBuff_ 8KB = 2048 float；acc/o/out 按 headDim<=512、G_MAX=PHASEC_G_MAX 分配
    if (wElems > 2048U || D > 512U) {
        return;
    }

    LocalTensor<float> stUb = pcWBuff_.Get<float>();      // 统计区：max|sum|c|mAll|tmp
    LocalTensor<float> accUb = pcAccBuff_.Get<float>();   // 累加行组 G_MAX*D
    LocalTensor<float> ringUb = pcOBuff_.Get<float>();    // 段行组 4-ring（4*G_MAX*D）
    LocalTensor<OUT_T> outUb = pcOutBuff_.Get<OUT_T>();   // 输出行组 G_MAX*D

    GlobalTensor<float> accumGm = FdAccumGm();
    GlobalTensor<float> lseSumGm = FdLseSumGm();
    GlobalTensor<float> lseMaxGm = FdLseMaxGm();

    // 切分维度 = 全局 head 行（旧实现按 token 切，只有 tokenNum 个核干活）
    SfaPhaseCMerge<OUT_T>(accumGm, lseSumGm, lseMaxGm, attentionOutGm,
                          stUb, accUb, ringUb, outUb,
                          nSeg, static_cast<uint32_t>(constInfo.fdRowsTotal),
                          D, aivIdx, aivNum);
}

#endif
