#include "kernel_operator.h"

#include "adv_api/matmul_intf.h"

#include "sfa_offload_opt_tiling_data.h"

#ifndef C_TEMPLATE
#define C_TEMPLATE 0
#endif
#ifndef V_TEMPLATE
#define V_TEMPLATE 1
#endif

#ifndef LI_PHASE0_ON_A5
#define LI_PHASE0_ON_A5 0
#endif

#ifndef KVNZ_CALIB
#define KVNZ_CALIB 0
#endif

// 验证用 dtype 档。本构建链的 opc（cmake/scripts/util/ascendc_impl_build.py:490
// `self.input_dtype[index].split(",")[0]`）只按每个输入 dtype 列表的**第一个值**生成一份
// binary，因此 bf16 / int8 组合无法通过 def 注册（运行期 NnopbaseExecutorTilingAndUpdateBinInfo
// 报 EZ1009）。置 1..4 时 kernel 固定走该组合、忽略 offDstPad0，使驱动可以拿 fp16 的 ABI
// 传非 fp16 的内容做数值验证。
//   0 = 生产分派（按 offDstPad0）  1 = fp16+fp8  2 = bf16+fp8  3 = fp16+int8  4 = bf16+int8
#ifndef ASU_FORCE_DT
#define ASU_FORCE_DT 0
#endif

// 本份 .o 里编哪几支：bit0 fp16+fp8 / bit1 fp16+int8 / bit2 bf16+fp8 / bit3 bf16+int8。
// 入口是 extern "C"、不能模板化，4 支必须都编进同一份二进制才能运行期分派，故默认全编
// （8 个模板实例，.o 约 400KB、编译约 35s）。诊断时可按位裁到任意子集。
#ifndef ASU_A35_DT_SET
#define ASU_A35_DT_SET 0xF
#endif

#if defined(ENABLE_CV_COMM_VIA_SSBUF)
#pragma message("W2A8_DIAG_D: USE_SSBUF = 1 (no USE_WORKSPACE) -- OK")
#else
#pragma message("W2A8_DIAG_D: USE_SSBUF NOT DEFINED -- KFC stays in GM-relay mode")
#endif

using namespace AscendC;

#if (__CCE_AICORE__ == 310)
#include "arch22/asu_b1_tiling_view.h"
using SparseFlashAttentionTilingDataMla = AsuB1TilingView;

#include "arch35/sparse_flash_attention_kernel_mla.h"
#else
#include "arch22/asu_miss_pack_sfa_kernel_mla.h"
#endif

using namespace AscendC;

#if (__CCE_AICORE__ != 310)
using SfaOffloadOptB1SfaType =
    SFAType<half, half, half, true, SFA_LAYOUT::TND, SFA_LAYOUT::PA_BSND, V_TEMPLATE>;
// arch22（910b / 910_93）：INT8 量化档。外部 KV 行 1B（int8），
// 反量化后的记录类型仍为 Q_T（2B），见 asu_miss_pack_sfa_common.h 的 KVIN_T 注释。
using SfaOffloadOptB1SfaTypeF16I8 =
    SFAType<half, half, half, true, SFA_LAYOUT::TND, SFA_LAYOUT::PA_BSND, V_TEMPLATE, int8_t>;
using SfaOffloadOptB1SfaTypeBF16I8 =
    SFAType<bfloat16_t, bfloat16_t, bfloat16_t, true, SFA_LAYOUT::TND, SFA_LAYOUT::PA_BSND, V_TEMPLATE, int8_t>;
#endif

#if (__CCE_AICORE__ == 310)
#define ASU_B1_OP_IMPL_A35(...)                                                                            \
    do {                                                                                                   \
        using CubeBlockType = typename std::conditional<g_coreType == AscendC::AIC,                        \
            BaseApi::SFAMatmulService<__VA_ARGS__>,                                                        \
            BaseApi::SFAMatmulServiceDummy<__VA_ARGS__>>::type;                                            \
        using VecBlockType = typename std::conditional<g_coreType == AscendC::AIC,                         \
            BaseApi::SFAVectorServiceDummy<__VA_ARGS__>,                                                   \
            BaseApi::SFAVectorService<__VA_ARGS__>>::type;                                                 \
        BaseApi::SparseFlashAttentionKernelMla<CubeBlockType, VecBlockType> phaseB1;                       \
        phaseB1.Init(query, key, key,                                                                      \
                     slotWs, actualSeqLengthsQuery, actualSeqLengthsKV,                                    \
                     nullptr, queryRope, key, attentionOut,                                                \
                     user + td->wsOffSoftmaxMax, user + td->wsOffSoftmaxMax,                               \
                     user, &b1Td, tiling, &tPipe);                                                         \
        phaseB1.AsuSetSource(sourceKey, sourceKeyRope, sourceBlockTable, tokenPositions,                    \
                             static_cast<int64_t>(td->b1SourceTableWidth));                                \
        phaseB1.AsuSetOffloadRoute(static_cast<int64_t>(td->offMembershipRowStride),                        \
                                   static_cast<int64_t>(td->offMembershipControlOffset),                     \
                                   static_cast<int64_t>(td->b1MaxBlockNumPerBatch) *                         \
                                       static_cast<int64_t>(td->b1BlockSize));                               \
        phaseB1.AsuSetHostKv(static_cast<int64_t>(td->offHostKvAddress),                                     \
                             static_cast<int64_t>(td->offHostBlockCount),                                    \
                             static_cast<int64_t>(td->b1SourceTableWidth),                                   \
                             static_cast<int64_t>(td->b1BlockSize),                                          \
                             static_cast<int64_t>(td->b1QSeqSize), true);                                     \
        phaseB1.Process();                                                                                 \
    } while (0)
#endif

extern "C" __global__ __aicore__ void sfa_offload_opt(
    __gm__ uint8_t *query,
    __gm__ uint8_t *key,
    __gm__ uint8_t *value,
    __gm__ uint8_t *sparseIndices,
    __gm__ uint8_t *keyDequantScale,
    __gm__ uint8_t *valueDequantScale,
    __gm__ uint8_t *blockTable,
    __gm__ uint8_t *actualSeqLengthsQuery,
    __gm__ uint8_t *actualSeqLengthsKV,
    __gm__ uint8_t *offloadQuery,
    __gm__ uint8_t *offloadMembership,
    __gm__ uint8_t *hostBlockTable,
    __gm__ uint8_t *stablePrefixLens,
    __gm__ uint8_t *attentionOut,
    __gm__ uint8_t *softmaxMax,
    __gm__ uint8_t *softmaxSum,
    __gm__ uint8_t *workspace,
    __gm__ uint8_t *tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

#if (ASU_KVQ_DBG == 9)
    // 诊断档 9：整个 kernel 立即返回。用来区分「序幕/栈帧」与「第一句真实语句」谁在 Trap。
    return;
#endif

#if ((ASU_KVQ_DBG == 8) || (ASU_KVQ_DBG == 83) || (ASU_KVQ_DBG == 84) || (ASU_KVQ_DBG == 87))
    // 诊断档 8：连大对象（AsuB1TilingView / AsuMissPackSfaMla）都不声明 —— 预处理直接删掉整段
    // 函数体，使入口函数栈帧最小化。用于判定 Trap 是否由「入口函数栈帧过大」引起：
    // 档 9 只是 return（帧仍按整体分配），档 8 才是真正的小帧。
    // 档 83：只声明 kernel 对象（不 Init、不 Process）→ 单独量「对象本身」占多少帧。
    // 档 84：声明对象 + Init（含两次 InitBuffers）→ 量「Init 期」是否越界。
#if (ASU_KVQ_DBG == 83)
    {
        AsuMissPackSfaMla<SfaOffloadOptB1SfaTypeF16I8> asuProbe83;
        (void)asuProbe83;
    }
#endif
#if (ASU_KVQ_DBG == 87)
    // 诊断档 87：只保留 tiling 取数宏（其余全删）。用来单独判定
    // REGISTER_TILING_DEFAULT / GET_TILING_DATA_WITH_STRUCT 在 arch22/A3 上是否生成了越界访存。
    REGISTER_TILING_DEFAULT(SfaOffloadOptTilingData);
    GET_TILING_DATA_WITH_STRUCT(SfaOffloadOptTilingData, tilingDataIn, tiling);
    const SfaOffloadOptTilingData *__restrict td = &tilingDataIn;
    (void)td;
#endif
    return;
#else

    TPipe tPipe;
    __gm__ uint8_t *user = GetUserWorkspace(workspace);


#if (KVNZ_CALIB == 1)

    if ASCEND_IS_AIV {
        if (GetBlockIdx() == 0 && GetSubBlockIdx() == 0) {
            TBuf<> calSrc;
            TBuf<> calDst;
            tPipe.InitBuffer(calSrc, 576U * 16U * sizeof(half));
            tPipe.InitBuffer(calDst, 576U * 16U * sizeof(half));
            LocalTensor<half> srcT = calSrc.Get<half>();
            LocalTensor<half> dstT = calDst.Get<half>();
            for (uint32_t t = 0U; t < 16U; ++t) {
                for (uint32_t c = 0U; c < 36U; ++c) {
                    for (uint32_t j = 0U; j < 16U; ++j) {

                        srcT.SetValue(t * 576U + c * 16U + j,
                                      (j == 0U) ? static_cast<half>(t * 36U + c) : static_cast<half>(0));
                    }
                }
            }
            for (uint32_t i = 0U; i < 9216U; ++i) {
                dstT.SetValue(i, static_cast<half>(-1));
            }
            PipeBarrier<PIPE_ALL>();
            BaseApi::KvNd2NzVf<half>((__ubuf__ half *)dstT.GetPhyAddr(),
                                     (__ubuf__ half *)srcT.GetPhyAddr(), 16U);
            PipeBarrier<PIPE_ALL>();
            GlobalTensor<half> calY;
            calY.SetGlobalBuffer((__gm__ half *)attentionOut, 9216);
            DataCopy(calY, dstT, 9216U);
            PipeBarrier<PIPE_ALL>();
        }
    }
    return;
#endif

    // tiling 结构体必须注册，否则 opc 侧 opParaSize 仍取默认 8，kernel 读到的 tiling 全 0
    // （A5 上踩过同样的坑）。arch22 与 310 都要。
#ifndef ASU_TILRAW
#define ASU_TILRAW 0
#endif
#if (ASU_TILRAW)
    // 【临时·A3 bring-up】绕过 REGISTER_TILING_DEFAULT / GET_TILING_DATA_WITH_STRUCT，按裸指针取 tiling。
    // 这两个宏在 CANN 9.1.0 的 arch22 上本来就编不过（"'…TilingData' does not refer to a value"），
    // 是加上 REGISTER_TILING_DEFAULT 才编过的；怀疑其展开在 A3 上生成了越界访存（Trap 在函数极前部）。
    SfaOffloadOptTilingData tilingDataIn =
        *(reinterpret_cast<const __gm__ SfaOffloadOptTilingData *>(tiling));
    const SfaOffloadOptTilingData *__restrict td = &tilingDataIn;
#else
    REGISTER_TILING_DEFAULT(SfaOffloadOptTilingData);
    GET_TILING_DATA_WITH_STRUCT(SfaOffloadOptTilingData, tilingDataIn, tiling);
    const SfaOffloadOptTilingData *__restrict td = &tilingDataIn;
#endif

    (void)value;
    (void)blockTable;
    (void)sparseIndices;
    (void)keyDequantScale;
    (void)valueDequantScale;
    (void)softmaxMax;
    (void)softmaxSum;
    (void)td;

    __gm__ uint8_t *slotWs = offloadMembership;

    // query 行 = 512 nope + 64 rope，故 rope 基址偏移 512 个元素。Q_T 只取 half/bfloat16_t
    // （都是 2B），字节偏移恒为 1024，与 dtype 无关。
    __gm__ uint8_t *queryRope = query + 512U * 2U;

    __gm__ uint8_t *sourceKey =
        reinterpret_cast<__gm__ uint8_t *>(static_cast<uintptr_t>(td->offHostKvAddress));
    __gm__ uint8_t *sourceKeyRope = nullptr;
    __gm__ uint8_t *sourceBlockTable = hostBlockTable;
    __gm__ uint8_t *tokenPositions = offloadQuery;

#if (__CCE_AICORE__ == 310)
    tPipe.Destroy();
    tPipe.Init();
#else
    tPipe.Reset();
#endif

    {
        AsuB1TilingView b1Td;
        b1Td.baseParams.batchSize = td->b1BatchSize;
        b1Td.baseParams.seqSize = td->b1SeqSize;
        b1Td.baseParams.qSeqSize = td->b1QSeqSize;
        b1Td.baseParams.blockSize = td->b1BlockSize;
        b1Td.baseParams.maxBlockNumPerBatch = td->b1MaxBlockNumPerBatch;
        b1Td.baseParams.scaleValue = td->b1ScaleValue;
        b1Td.baseParams.nNumOfQInOneGroup = td->b1NNumOfQInOneGroup;
        b1Td.baseParams.actualLenDimsQ = td->b1ActualLenDimsQ;
        b1Td.baseParams.actualLenDimsKV = td->b1ActualLenDimsKV;
        b1Td.baseParams.outputLayout = td->b1OutputLayout;
        b1Td.baseParams.sparseMode = td->b1SparseMode;
        b1Td.baseParams.preTokens = td->b1PreTokens;
        b1Td.baseParams.nextTokens = td->b1NextTokens;
        b1Td.baseParams.attentionMode = td->b1AttentionMode;
        b1Td.baseParams.returnSoftmaxLse = td->b1ReturnSoftmaxLse;
        b1Td.baseParams.sparseBlockSize = td->b1SparseBlockSize;
        b1Td.baseParams.sparseBlockCount = td->b1SparseBlockCount;
        b1Td.baseParams.isActualLenDimsNull = td->b1IsActualLenDimsNull;
        b1Td.baseParams.isActualLenDimsKVNull = td->b1IsActualLenDimsKVNull;
        b1Td.splitKVParams.s2 = td->b1SplitS2;
        b1Td.splitKVParams.accumOutSize = td->b1AccumOutSize;
        b1Td.splitKVParams.logSumExpSize = td->b1LogSumExpSize;
        b1Td.singleCoreParams.usedCoreNum = td->b1UsedCoreNum;
        b1Td.singleCoreTensorSize.mmResUbSize = td->b1MmResUbSize;
        b1Td.singleCoreTensorSize.bmm2ResUbSize = td->b1Bmm2ResUbSize;
        b1Td.innerSplitParams.mBaseSize = td->b1MBaseSize;
        b1Td.innerSplitParams.s2BaseSize = td->b1S2BaseSize;
        b1Td.wsOffPartial = td->wsOffSlot;   // FD partial / lse 区起点（user 相对）
        b1Td.offHostKvAddress = td->offHostKvAddress;
        b1Td.offHostBlockCount = td->offHostBlockCount;
        b1Td.offDstPad1 = td->offDstPad1;    // A3 destination row bytes and storage bounds.

#if (__CCE_AICORE__ == 310)

        const uint64_t sfaTilingKey = static_cast<uint64_t>(TILING_KEY_VAR);
        const bool isSplitGByKey = (((sfaTilingKey >> 14) & 1ULL) != 0ULL);
        const bool isSplitG = isSplitGByKey || (td->b1NNumOfQInOneGroup >= 128U);

        // dtype 位域由 host 写在 offDstPad0：bit[1:0] = Q_T(0 fp16 / 1 bf16)，
        // bit[3:2] = KV 外部存储类型(0 fp8_e4m3 / 1 int8)。
        const uint32_t dtBits = td->offDstPad0;
        const uint32_t qSel = dtBits & 0x3U;
        const uint32_t kSel = (dtBits >> 2U) & 0x3U;

        // 模板实参顺序 <Q_T, KV_T, T, OUTPUT_T, KVIN_T, ...>：KV_T 恒等于 Q_T（表示反量化后的
        // 2B 类型，全文件 9 处活代码的 sizeof(KV_T) 依赖这一点），KVIN_T 才是外部 packed KV 的
        // 1B 元素类型（fp8_e4m3fn_t / int8_t）。
#define ASU_A35_DISPATCH(QT, KVIN)                                                         \
        do {                                                                               \
            if (isSplitG) {                                                                \
                ASU_B1_OP_IMPL_A35(QT, QT, float, QT, KVIN, false, true,                    \
                                   SFA_LAYOUT::TND, SFA_LAYOUT::PA_BSND,                    \
                                   SFATemplateMode::CFA_TEMPLATE_MODE, true);               \
            } else {                                                                       \
                ASU_B1_OP_IMPL_A35(QT, QT, float, QT, KVIN, false, true,                    \
                                   SFA_LAYOUT::TND, SFA_LAYOUT::PA_BSND,                    \
                                   SFATemplateMode::CFA_TEMPLATE_MODE, false);              \
            }                                                                              \
        } while (0)

#if (ASU_FORCE_DT != 0)
        (void)dtBits;
        (void)qSel;
        (void)kSel;
#if (ASU_FORCE_DT == 1)
        ASU_A35_DISPATCH(half, fp8_e4m3fn_t);
#elif (ASU_FORCE_DT == 2)
        ASU_A35_DISPATCH(bfloat16_t, fp8_e4m3fn_t);
#elif (ASU_FORCE_DT == 3)
        ASU_A35_DISPATCH(half, int8_t);
#elif (ASU_FORCE_DT == 4)
        ASU_A35_DISPATCH(bfloat16_t, int8_t);
#else
#error "ASU_FORCE_DT 只支持 0..4"
#endif
#else
        // 首选：opc 按本 bin 的 dtype 组合给每个输入下发 -DDTYPE_<NAME>=<C++ 类型 token>
        // （ascendc_impl_build.py:100-111，名字取 def 里的大写入参名）。一个 bin 就是一个
        // dtype 组合，编译期直接定型，既不依赖 host 通过 tiling 字段传位域，也不会在
        // 多 bin 场景下出现"位域读到别的值、走错分支"的静默错。
#if defined(DTYPE_QUERY) && defined(DTYPE_KEY)
        (void)dtBits;
        (void)qSel;
        (void)kSel;
        ASU_A35_DISPATCH(DTYPE_QUERY, DTYPE_KEY);
#else
        // 兜底：没有编译期宏时（例如仿真器/离线工具链）按 host 写入的位域运行期分派。
        // 四支条件互斥（qSel / kSel 各只有 0/1 两种取值），拆成独立 if 与 if/else-if 等价，
        // 好处是 ASU_A35_DT_SET 可裁到任意子集。没有兜底 else：未编进本 .o 的组合会让
        // attention_out 保持初值，下游 diff 必然是巨大 FAIL —— 配错是可发现故障。
#if (ASU_A35_DT_SET & 0x1)
        if (qSel == 0U && kSel == 0U) {
            ASU_A35_DISPATCH(half, fp8_e4m3fn_t);
        }
#endif
#if (ASU_A35_DT_SET & 0x2)
        if (qSel == 0U && kSel == 1U) {
            ASU_A35_DISPATCH(half, int8_t);
        }
#endif
#if (ASU_A35_DT_SET & 0x4)
        if (qSel == 1U && kSel == 0U) {
            ASU_A35_DISPATCH(bfloat16_t, fp8_e4m3fn_t);
        }
#endif
#if (ASU_A35_DT_SET & 0x8)
        if (qSel == 1U && kSel == 1U) {
            ASU_A35_DISPATCH(bfloat16_t, int8_t);
        }
#endif
#endif  // DTYPE_QUERY / DTYPE_KEY 宏兜底
#endif  // ASU_FORCE_DT
#undef ASU_A35_DISPATCH
#else
        // arch22（910b / 910_93）：INT8 量化档。
        // 分派优先级：opc 下发的 -DDTYPE_QUERY / -DDTYPE_KEY（一个 bin 一个组合，正式路径）
        //            → ASU_FORCE_DT 强制档（分档验证）→ tiling 位域 offDstPad0（仅仿真兜底）。
        // 位域只做兜底：A5 上 4 bin 时曾出现「host 写 0x0 但内核按最后一组跑」的错档，故不再依赖它。
#define ASU_A22_IMPL(TY)                                                                   \
        do {                                                                               \
            AsuMissPackSfaMla<TY> phaseB1;                                                 \
            phaseB1.AsuSetSource(sourceKey, sourceKeyRope, sourceBlockTable, tokenPositions, \
                                 static_cast<int64_t>(td->b1SourceTableWidth));            \
            phaseB1.AsuSetOffloadRoute(static_cast<int64_t>(td->offMembershipRowStride),    \
                                       static_cast<int64_t>(td->offMembershipControlOffset), \
                                       static_cast<int64_t>(td->b1MaxBlockNumPerBatch) *    \
                                           static_cast<int64_t>(td->b1BlockSize));          \
            phaseB1.AsuSetHostKv(static_cast<int64_t>(td->offHostKvAddress),                \
                                 static_cast<int64_t>(td->offHostBlockCount),                \
                                 static_cast<int64_t>(td->b1SourceTableWidth),              \
                                 static_cast<int64_t>(td->b1BlockSize),                     \
                                 static_cast<int64_t>(td->b1QSeqSize), true);               \
            phaseB1.Init(query, key, key, slotWs,                                          \
                         actualSeqLengthsQuery, actualSeqLengthsKV, nullptr,                \
                         queryRope, key, attentionOut,                                     \
                         user + td->wsOffSoftmaxMax, user + td->wsOffSoftmaxMax,            \
                         user, &b1Td, tiling, &tPipe);                                     \
            phaseB1.Process();                                                             \
        } while (0)

#if (ASU_FORCE_DT != 0)
        // 分档验证档：忽略编译期宏与位域，强制单档（与 A5 的 ASU_FORCE_DT 同语义）
#if (ASU_FORCE_DT == 3)
        ASU_A22_IMPL(SfaOffloadOptB1SfaTypeF16I8);
#elif (ASU_FORCE_DT == 4)
        ASU_A22_IMPL(SfaOffloadOptB1SfaTypeBF16I8);
#elif (ASU_FORCE_DT == 5)
        ASU_A22_IMPL(SfaOffloadOptB1SfaType);
#else
#error "arch22 上 ASU_FORCE_DT 只支持 3(fp16+int8) / 4(bf16+int8) / 5(旧 fp16 非量化档)"
#endif
#elif defined(DTYPE_QUERY) && defined(DTYPE_KEY)
        // 注意：不能直接 ASU_A22_IMPL(SFAType<...>)——模板实参里的逗号会被宏当成参数分隔符。
        // ★ 第 4 个实参 flashDecode 必须是 true：它决定 Init 里是否为 accumOutGm / lseSumFdGm /
        //   lseMaxFdGm 做 SetGlobalBuffer，以及主 loop 里 Bmm2FDDataCopyOut /
        //   ComputeLogSumExpAndCopyToGm 是否被编进去。写成 false 时这三块 FD 区张量保持
        //   默认（地址 0），phaseC 一读就 507057（module=MTE），而主 loop 完全正常 —— 极难定位。
        using SfaA22BinType = SFAType<DTYPE_QUERY, DTYPE_QUERY, DTYPE_QUERY, true,
                                      SFA_LAYOUT::TND, SFA_LAYOUT::PA_BSND, V_TEMPLATE, DTYPE_KEY>;
        ASU_A22_IMPL(SfaA22BinType);
#else
        {
            const uint32_t a22Bits = td->offDstPad0;
            const uint32_t a22Q = a22Bits & 0x3U;
            const uint32_t a22K = (a22Bits >> 2U) & 0x3U;
            if (a22K == 0U) {
                ASU_A22_IMPL(SfaOffloadOptB1SfaType);
            } else if (a22Q == 0U) {
                ASU_A22_IMPL(SfaOffloadOptB1SfaTypeF16I8);
            } else {
                ASU_A22_IMPL(SfaOffloadOptB1SfaTypeBF16I8);
            }
        }
#endif
#undef ASU_A22_IMPL
#endif
    }

    PipeBarrier<PIPE_ALL>();
#endif  // ASU_KVQ_DBG == 8
}
