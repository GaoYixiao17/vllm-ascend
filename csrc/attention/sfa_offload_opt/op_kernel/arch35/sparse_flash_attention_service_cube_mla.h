#ifndef SPARSE_FLASH_ATTENTION_SERVICE_CUBE_MLA_H
#define SPARSE_FLASH_ATTENTION_SERVICE_CUBE_MLA_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "sparse_flash_attention_common_arch35.h"
#include "util_regbase.h"

#if __has_include("../../common/op_kernel/offset_calculator.h")
#include "../../common/op_kernel/offset_calculator.h"
#else
#include "../common/offset_calculator.h"
#endif
#if __has_include("../../common/op_kernel/matmul.h")
#include "../../common/op_kernel/matmul.h"
#else
#include "../common/matmul.h"
#endif
#if __has_include("../../common/op_kernel/FixpipeOut.h")
#include "../../common/op_kernel/FixpipeOut.h"
#else
#include "../common/FixpipeOut.h"
#endif
#if __has_include("../../common/op_kernel/CopyInL1.h")
#include "../../common/op_kernel/CopyInL1.h"
#else
#include "../common/CopyInL1.h"
#endif

using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace fa_base_matmul;
namespace BaseApi {

template <SFA_LAYOUT LAYOUT>
__aicore__ inline constexpr GmFormat GetQueryGmFormat()
{
    if constexpr (LAYOUT == SFA_LAYOUT::BSND) {
        return GmFormat::BSNGD;
    } else {
        return GmFormat::TNGD;
    }
}

#ifndef SFA_BMM2_L0C_ACCUM
#define SFA_BMM2_L0C_ACCUM 0
#endif

TEMPLATES_DEF
class SFAMatmulService {
public:

    static constexpr uint32_t s1BaseSize = 64;
    static constexpr uint32_t s2BaseSize = 128;
    static constexpr uint32_t dBaseSize = 576;
    static constexpr uint32_t dBaseMatmulSize = 128;

    __aicore__ inline SFAMatmulService() {};
    __aicore__ inline void InitCubeBlock(TPipe *pipe, BufferManager<BufferType::L1> &l1BuffMgr,
                                         __gm__ uint8_t *query, __gm__ uint8_t *queryRope);
    __aicore__ inline void InitCubeInput(__gm__ uint8_t *key, __gm__ uint8_t *keyRope, __gm__ uint8_t *sparseIndices,
                        __gm__ uint8_t *blockTable, __gm__ uint8_t *actualSeqLengthsQ, const ConstInfo& constInfo);
    __aicore__ inline void IterateBmm1(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &output,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf,
        RunInfo &runInfo, ConstInfo &constInfo);

    __aicore__ inline void IterateBmm1Gm(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
        RunInfo &runInfo, ConstInfo &constInfo);

    __aicore__ inline void IterateBmm2(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputLeftBuffers,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf, RunInfo &runInfo,
        ConstInfo &constInfo, bool firstS2 = true, bool lastS2 = true);

private:
    __aicore__ inline void InitLocalBuffer(BufferManager<BufferType::L1> &l1BuffMgr);
    __aicore__ inline void InitGmTensor(__gm__ uint8_t *cuSeqlensQ, const ConstInfo& constInfo);

    __aicore__ inline void IterateBmm1SFA(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf,
        RunInfo &runInfo, ConstInfo &constInfo);

    __aicore__ inline void IterateBmm2SFA(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputLeftBuffers,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf, RunInfo &runInfo,
        ConstInfo &constInfo, bool firstS2, bool lastS2);
    TPipe *tPipe;

    static constexpr GmFormat Q_FORMAT = GetQueryGmFormat<LAYOUT_T>();
    FaGmTensor<Q_T, Q_FORMAT, int32_t> queryGm;
    FaGmTensor<Q_T, Q_FORMAT, int32_t> queryRopeGm;
    __gm__ uint8_t *dbgGm_ = nullptr;

    FaGmTensor<KV_T, GmFormat::PA_BnBsND> keyGm;
    GlobalTensor<int32_t> blockTableGm;
    FaGmTensor<KV_T, GmFormat::PA_BnBsND> curKvGm;
    GlobalTensor<int32_t> cuSeqlensQGm;

    uint32_t kvCacheBlockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    TEventID mte1ToMte2Id[3];
    TEventID mte2ToMte1Id[3];

    BufferManager<BufferType::L0A> l0aBufferManager;
    BufferManager<BufferType::L0B> l0bBufferManager;
    BufferManager<BufferType::L0C> l0cBufferManager;

    BuffersPolicySingleBuffer<BufferType::L1> l1QBuffers;

    BuffersPolicyDB<BufferType::L0A> mmL0ABuffers;

    BuffersPolicyDB<BufferType::L0B> mmL0BBuffers;

#if SFA_BMM2_L0C_ACCUM

    BuffersPolicySingleBuffer<BufferType::L0C> mm1L0CBuf;
    BuffersPolicySingleBuffer<BufferType::L0C> mm2L0CBuf;
#else
    BuffersPolicyDB<BufferType::L0C> mmL0CBuffers;
#endif
};

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAMatmulService<TEMPLATE_ARGS>::InitCubeBlock(
    TPipe *pipe, BufferManager<BufferType::L1> &l1BuffMgr, __gm__ uint8_t *query, __gm__ uint8_t *queryRope)
{
    if ASCEND_IS_AIC {
        tPipe = pipe;
        this->queryGm.gmTensor.SetGlobalBuffer((__gm__ Q_T *)query);
        this->queryRopeGm.gmTensor.SetGlobalBuffer((__gm__ Q_T *)queryRope);
        InitLocalBuffer(l1BuffMgr);
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SFAMatmulService<TEMPLATE_ARGS>::InitCubeInput(__gm__ uint8_t *key, __gm__ uint8_t *keyRope,
    __gm__ uint8_t *sparseIndices, __gm__ uint8_t *blockTable, __gm__ uint8_t *actualSeqLengthsQ,
    const ConstInfo& constInfo)
{
    if ASCEND_IS_AIC {
        mte1ToMte2Id[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>();
        mte1ToMte2Id[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>();
        mte1ToMte2Id[2] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE1>();
        mte2ToMte1Id[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
        mte2ToMte1Id[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
        mte2ToMte1Id[2] = GetTPipePtr()->AllocEventID<HardEvent::MTE1_MTE2>();
        InitGmTensor(actualSeqLengthsQ, constInfo);
        this->dbgGm_ = key;
#if (SFA_OPT_DIAG_QSTRIDE == 1)

        if (GetBlockIdx() == 0U) {
            GlobalTensor<int32_t> dg;
            dg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(key));
            const int64_t b0 = 8192LL * (672 / 4);
            dg.SetValue(b0 + 0, static_cast<int32_t>(777));
            for (int32_t i = 0; i < 4; ++i) {
                dg.SetValue(b0 + 1 + i, static_cast<int32_t>(
                    this->queryGm.offsetCalculator.GetOffset(0U, 0U, static_cast<uint32_t>(i),
                                                             0U, 0U)));
            }
            dg.SetValue(b0 + 5, static_cast<int32_t>(constInfo.dSize));
            dg.SetValue(b0 + 6, static_cast<int32_t>(constInfo.dSizeRope));
            dg.SetValue(b0 + 7, static_cast<int32_t>(constInfo.gSize));
            dg.SetValue(b0 + 8, static_cast<int32_t>(constInfo.n2Size));
        }
#endif
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void
SFAMatmulService<TEMPLATE_ARGS>::InitLocalBuffer(BufferManager<BufferType::L1> &l1BuffMgr)
{
    constexpr uint32_t mm1LeftSize = s1BaseSize * dBaseSize * sizeof(Q_T);
    l1QBuffers.Init(l1BuffMgr, mm1LeftSize);

    l0aBufferManager.Init(tPipe, L0AB_SHARED_SIZE_64K);
    l0bBufferManager.Init(tPipe, L0AB_SHARED_SIZE_64K);
    l0cBufferManager.Init(tPipe, L0C_SHARED_SIZE_256K);

    mmL0ABuffers.Init(l0aBufferManager, BUFFER_SIZE_16K);
    mmL0BBuffers.Init(l0bBufferManager, BUFFER_SIZE_32K);
#if SFA_BMM2_L0C_ACCUM
    mm1L0CBuf.Init(l0cBufferManager, BUFFER_SIZE_128K);
    mm2L0CBuf.Init(l0cBufferManager, BUFFER_SIZE_128K);
#else
    mmL0CBuffers.Init(l0cBufferManager, BUFFER_SIZE_128K);
#endif
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void
SFAMatmulService<TEMPLATE_ARGS>::InitGmTensor(__gm__ uint8_t *actualSeqLengthsQ, const ConstInfo& constInfo)
{

    constexpr bool kQPacked = true;

    const uint32_t qBase = (constInfo.dSize != 0U) ? static_cast<uint32_t>(constInfo.dSize) : 512U;
    const uint32_t qRopeDim = (constInfo.dSizeRope != 0U) ? static_cast<uint32_t>(constInfo.dSizeRope) : 64U;
    const uint32_t qStride = kQPacked ? (qBase + qRopeDim) : qBase;
    if constexpr (LAYOUT_T == SFA_LAYOUT::BSND) {
        this->queryGm.offsetCalculator.Init(constInfo.bSize, constInfo.n2Size, constInfo.gSize,
            constInfo.s1Size, qStride);
        this->queryRopeGm.offsetCalculator.Init(constInfo.bSize, constInfo.n2Size, constInfo.gSize,
            constInfo.s1Size, qStride);
    } else {
        GlobalTensor<int32_t> actualSeqQLen;
        actualSeqQLen.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQ);
        this->queryGm.offsetCalculator.Init(constInfo.n2Size, constInfo.gSize, qStride,
            actualSeqQLen, constInfo.actualSeqLenSize);
        this->queryRopeGm.offsetCalculator.Init(constInfo.n2Size, constInfo.gSize, qStride,
            actualSeqQLen, constInfo.actualSeqLenSize);
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAMatmulService<TEMPLATE_ARGS>::IterateBmm1(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf,
    RunInfo &runInfo,
    ConstInfo &constInfo)
{
    IterateBmm1SFA(outputBuf, inputRightBuf, runInfo, constInfo);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAMatmulService<TEMPLATE_ARGS>::IterateBmm2(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
    BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputLeftBuffers,
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf, RunInfo &runInfo,
    ConstInfo &constInfo, bool firstS2, bool lastS2)
{
    IterateBmm2SFA(outputBuf, inputLeftBuffers, inputRightBuf, runInfo, constInfo, firstS2, lastS2);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAMatmulService<TEMPLATE_ARGS>::IterateBmm1SFA(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf,
    RunInfo &runInfo,
    ConstInfo &constInfo)
{
    Buffer<BufferType::L1> inputLeftBuf;

    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStart)) {
        inputLeftBuf = l1QBuffers.Get();
        inputLeftBuf.Wait<HardEvent::MTE1_MTE2>();
        LocalTensor<Q_T> inputLeftTensor = inputLeftBuf.GetTensor<Q_T>();
        uint32_t s1Coord = runInfo.s1oIdx * runInfo.qSNumInOneBlock;
        uint64_t queryGmOffset = this->queryGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx,
            runInfo.goIdx, s1Coord, 0);
        uint64_t queryRopeGmOffset = this->queryRopeGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx,
            runInfo.goIdx, s1Coord, 0);

        constexpr uint32_t kQRowStride = 576U;
        CopyToL1Nd2Nz<Q_T>(inputLeftTensor, this->queryGm.gmTensor[queryGmOffset],
            runInfo.mRealSize, 512, kQRowStride);
        CopyToL1Nd2Nz<Q_T>(inputLeftTensor[Align16Func(runInfo.mRealSize) * 512],
            this->queryRopeGm.gmTensor[queryRopeGmOffset], runInfo.mRealSize,
            64, kQRowStride);
#if (SFA_OPT_DIAG_QSTRIDE == 1)

        if ((this->dbgGm_ != nullptr) && (GetBlockIdx() == 0U) && (runInfo.goIdx < 8) &&
            (runInfo.s1oIdx == 0)) {
            GlobalTensor<int32_t> dg;
            dg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(this->dbgGm_));
            const int64_t b0 = 8192LL * (672 / 4) + 16 + static_cast<int64_t>(runInfo.goIdx) * 4;
            dg.SetValue(b0 + 0, static_cast<int32_t>(runInfo.goIdx));
            dg.SetValue(b0 + 1, static_cast<int32_t>(s1Coord));
            dg.SetValue(b0 + 2, static_cast<int32_t>(queryGmOffset));
            dg.SetValue(b0 + 3, static_cast<int32_t>(queryRopeGmOffset));
        }
#endif
        inputLeftBuf.Set<HardEvent::MTE2_MTE1>();
    } else {
        inputLeftBuf = l1QBuffers.GetPre();

        inputLeftBuf.Set<HardEvent::MTE2_MTE1>();
    }

    inputRightBuf.WaitCrossCore();
    SetFlag<HardEvent::MTE1_MTE2>(mte2ToMte1Id[runInfo.taskIdMod3]);
    WaitFlag<HardEvent::MTE1_MTE2>(mte2ToMte1Id[runInfo.taskIdMod3]);

    SetFlag<HardEvent::MTE2_MTE1>(mte1ToMte2Id[runInfo.taskIdMod3]);
    WaitFlag<HardEvent::MTE2_MTE1>(mte1ToMte2Id[runInfo.taskIdMod3]);

    inputLeftBuf.Wait<HardEvent::MTE2_MTE1>();
#if SFA_BMM2_L0C_ACCUM
    Buffer<BufferType::L0C> mm1ResL0C = mm1L0CBuf.Get();
#else
    Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
#endif
    mm1ResL0C.Wait<HardEvent::FIX_M>();
    MMParam param = {static_cast<uint32_t>(runInfo.mRealSize),
                     static_cast<uint32_t>(runInfo.s2RealSize),
                     static_cast<uint32_t>(constInfo.dSizeNope + constInfo.dSizeRope),
                     0,
                     1
                    };
    MatmulK<Q_T, Q_T, T, s1BaseSize, s2BaseSize, dBaseMatmulSize, ABLayout::MK, ABLayout::KN>(
        inputLeftBuf.GetTensor<Q_T>(), inputRightBuf.GetTensor<Q_T>(),
        mmL0ABuffers, mmL0BBuffers,
        mm1ResL0C.GetTensor<T>(),
        param);
    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit)) {
        inputLeftBuf.Set<HardEvent::MTE1_MTE2>();
    }

    mm1ResL0C.Set<HardEvent::M_FIX>();
    mm1ResL0C.Wait<HardEvent::M_FIX>();

    outputBuf.WaitCrossCore();
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;

    fixpipeParams.nSize = Align8Func(runInfo.s2RealSize);

    fixpipeParams.mSize = Align2Func(runInfo.mRealSize);

    fixpipeParams.srcStride = Align16Func(fixpipeParams.mSize);

    fixpipeParams.dstStride = s2BaseSize;
    fixpipeParams.dualDstCtl = 1;
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;

    Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<T>(),         mm1ResL0C.GetTensor<T>(), fixpipeParams);
    mm1ResL0C.Set<HardEvent::FIX_M>();
    outputBuf.SetCrossCore();
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAMatmulService<TEMPLATE_ARGS>::IterateBmm1Gm(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf,
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
    RunInfo &runInfo, ConstInfo &constInfo)
{
    Buffer<BufferType::L1> inputLeftBuf;

    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStart)) {
        inputLeftBuf = l1QBuffers.Get();
        inputLeftBuf.Wait<HardEvent::MTE1_MTE2>();
        LocalTensor<Q_T> inputLeftTensor = inputLeftBuf.GetTensor<Q_T>();
        uint32_t s1Coord = runInfo.s1oIdx * runInfo.qSNumInOneBlock;
        uint64_t queryGmOffset = this->queryGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx,
            runInfo.goIdx, s1Coord, 0);
        uint64_t queryRopeGmOffset = this->queryRopeGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx,
            runInfo.goIdx, s1Coord, 0);

        constexpr uint32_t kQRowStride = 576U;
        CopyToL1Nd2Nz<Q_T>(inputLeftTensor, this->queryGm.gmTensor[queryGmOffset],
            runInfo.mRealSize, 512, kQRowStride);
        CopyToL1Nd2Nz<Q_T>(inputLeftTensor[Align16Func(runInfo.mRealSize) * 512],
            this->queryRopeGm.gmTensor[queryRopeGmOffset], runInfo.mRealSize,
            64, kQRowStride);
#if (SFA_OPT_DIAG_QSTRIDE == 1)

        if ((this->dbgGm_ != nullptr) && (GetBlockIdx() == 0U) && (runInfo.goIdx < 8) &&
            (runInfo.s1oIdx == 0)) {
            GlobalTensor<int32_t> dg;
            dg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(this->dbgGm_));
            const int64_t b0 = 8192LL * (672 / 4) + 16 + static_cast<int64_t>(runInfo.goIdx) * 4;
            dg.SetValue(b0 + 0, static_cast<int32_t>(runInfo.goIdx));
            dg.SetValue(b0 + 1, static_cast<int32_t>(s1Coord));
            dg.SetValue(b0 + 2, static_cast<int32_t>(queryGmOffset));
            dg.SetValue(b0 + 3, static_cast<int32_t>(queryRopeGmOffset));
        }
#endif
        inputLeftBuf.Set<HardEvent::MTE2_MTE1>();
    } else {
        inputLeftBuf = l1QBuffers.GetPre();

        inputLeftBuf.Set<HardEvent::MTE2_MTE1>();
    }

    inputRightBuf.WaitCrossCore();
    SetFlag<HardEvent::MTE1_MTE2>(mte2ToMte1Id[runInfo.taskIdMod3]);
    WaitFlag<HardEvent::MTE1_MTE2>(mte2ToMte1Id[runInfo.taskIdMod3]);

    LocalTensor<Q_T> dst = inputRightBuf.GetTensor<Q_T>();
    v0ResGm.WaitCrossCore();
    GlobalTensor<Q_T> v0ResGmTensor = v0ResGm.template GetTensor<Q_T>();
    CopyToL1Nd2Nz<Q_T>(dst, v0ResGmTensor, runInfo.s2RealSize, 576, 576);
    SetFlag<HardEvent::MTE2_MTE1>(mte1ToMte2Id[runInfo.taskIdMod3]);
    WaitFlag<HardEvent::MTE2_MTE1>(mte1ToMte2Id[runInfo.taskIdMod3]);

    inputLeftBuf.Wait<HardEvent::MTE2_MTE1>();
#if SFA_BMM2_L0C_ACCUM
    Buffer<BufferType::L0C> mm1ResL0C = mm1L0CBuf.Get();
#else
    Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
#endif
    mm1ResL0C.Wait<HardEvent::FIX_M>();
    MMParam param = {static_cast<uint32_t>(runInfo.mRealSize),
                     static_cast<uint32_t>(runInfo.s2RealSize),
                     static_cast<uint32_t>(constInfo.dSizeNope + constInfo.dSizeRope),
                     0,
                     1
                    };
    MatmulK<Q_T, Q_T, T, s1BaseSize, s2BaseSize, dBaseMatmulSize, ABLayout::MK, ABLayout::KN>(
        inputLeftBuf.GetTensor<Q_T>(), inputRightBuf.GetTensor<Q_T>(),
        mmL0ABuffers, mmL0BBuffers,
        mm1ResL0C.GetTensor<T>(),
        param);
    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit)) {
        inputLeftBuf.Set<HardEvent::MTE1_MTE2>();
    }

    mm1ResL0C.Set<HardEvent::M_FIX>();
    mm1ResL0C.Wait<HardEvent::M_FIX>();

    outputBuf.WaitCrossCore();
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;

    fixpipeParams.nSize = Align8Func(runInfo.s2RealSize);

    fixpipeParams.mSize = Align2Func(runInfo.mRealSize);

    fixpipeParams.srcStride = Align16Func(fixpipeParams.mSize);

    fixpipeParams.dstStride = s2BaseSize;
    fixpipeParams.dualDstCtl = 1;
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;

    Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<T>(),         mm1ResL0C.GetTensor<T>(), fixpipeParams);
    mm1ResL0C.Set<HardEvent::FIX_M>();
    outputBuf.SetCrossCore();
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SFAMatmulService<TEMPLATE_ARGS>::IterateBmm2SFA(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
    BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputLeftBuffers,
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf, RunInfo &runInfo,
    ConstInfo &constInfo, bool firstS2, bool lastS2)
{
    inputRightBuf.WaitCrossCore();

#if SFA_BMM2_L0C_ACCUM

    if (firstS2) {
        Buffer<BufferType::L0C> &l0cFirst = mm2L0CBuf.Get();
        l0cFirst.Wait<HardEvent::FIX_M>();
    }
    Buffer<BufferType::L0C> &mm2ResL0C = mm2L0CBuf.Get();
#else
    Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers.Get();
    mm2ResL0C.Wait<HardEvent::FIX_M>();
#endif
    MMParam param = {static_cast<uint32_t>(runInfo.mRealSize),
                     static_cast<uint32_t>(constInfo.dSizeNope),
                     static_cast<uint32_t>(runInfo.s2RealSize),
                     0,
                     0
                     };
#if SFA_BMM2_L0C_ACCUM
    param.isOutKFisrt = firstS2;
#endif
    MatmulN<Q_T, Q_T, T, s1BaseSize, s2BaseSize, dBaseMatmulSize, ABLayout::MK, ABLayout::KN>(
        inputRightBuf.GetTensor<Q_T>(s2BaseSize * constInfo.dSizeNope),
        inputRightBuf.GetTensor<Q_T>(),
        mmL0ABuffers,
        mmL0BBuffers,
        mm2ResL0C.GetTensor<T>(),
        param);

    if constexpr (!IS_SPLIT_G) {

        CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(SFA_KV_L1_RELEASE_FLAG + 16);
        CrossCoreSetFlag<SYNC_MODE, PIPE_MTE1>(SFA_KV_L1_RELEASE_FLAG);
    }

#if SFA_BMM2_L0C_ACCUM
    if (!lastS2) {

        return;
    }
#endif

    mm2ResL0C.Set<HardEvent::M_FIX>();
    mm2ResL0C.Wait<HardEvent::M_FIX>();

    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
    fixpipeParams.mSize = Align2Func(runInfo.mRealSize);
    fixpipeParams.srcStride = Align16Func(fixpipeParams.mSize);
    fixpipeParams.dualDstCtl = 1;
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;
#if SFA_BMM2_FRAG_FIXPIPE

    const uint32_t fragD       = static_cast<uint32_t>(SFA_BMM2_FRAG_D);
    const uint32_t fragElems   = (s1BaseSize / CV_RATIO) * fragD;
    const uint32_t l0cFragStep = Align16Func(fixpipeParams.mSize) * fragD;
    const uint32_t fragNum     = static_cast<uint32_t>(constInfo.dSizeNope) / fragD;

    LocalTensor<T> fragDstBase = outputBuf.template GetTensor<T>();
    LocalTensor<T> l0cBase     = mm2ResL0C.GetTensor<T>();
    fixpipeParams.nSize     = Align8Func(fragD);
    fixpipeParams.dstStride = Align16Func(fragD);
    for (uint32_t f = 0U; f < fragNum; ++f) {
        LocalTensor<T> fragDst = fragDstBase[(f & 1U) * fragElems];
        LocalTensor<T> fragSrc = l0cBase[f * l0cFragStep];
        outputBuf.WaitCrossCore();
        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(fragDst, fragSrc, fixpipeParams);
        outputBuf.SetCrossCore();
    }
#else
    outputBuf.WaitCrossCore();
    fixpipeParams.nSize = Align8Func(constInfo.dSizeNope);
    fixpipeParams.dstStride = Align16Func(constInfo.dSizeNope);
    Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<T>(),
        mm2ResL0C.GetTensor<T>(), fixpipeParams);
    outputBuf.SetCrossCore();
#endif
    mm2ResL0C.Set<HardEvent::FIX_M>();
}

TEMPLATES_DEF
class SFAMatmulServiceDummy {
public:
    __aicore__ inline SFAMatmulServiceDummy() {};
    __aicore__ inline void InitCubeBlock(TPipe *pipe,
        BufferManager<BufferType::L1> &l1BuffMgr, __gm__ uint8_t *query, __gm__ uint8_t *queryRope) {}
    __aicore__ inline void InitCubeInput(__gm__ uint8_t *key, __gm__ uint8_t *keyRope,
        __gm__ uint8_t *sparseIndices, __gm__ uint8_t *blockTable,
        __gm__ uint8_t *actualSeqLengthsQ, const ConstInfo& constInfo) {}
    __aicore__ inline void IterateBmm1(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf,
        RunInfo &runInfo, ConstInfo &constInfo) {}

    __aicore__ inline void IterateBmm1Gm(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &,
        RunInfo &, ConstInfo &) {}
    __aicore__ inline void IterateBmm2(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        BuffersPolicyDB<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputLeftBuffers,
        Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputRightBuf, RunInfo &runInfo,
        ConstInfo &constInfo) {}
};

template <typename T>
struct CubeBlockTraits;

#define GEN_TRAIT_TYPE(name, ...) using name##_TRAITS = name;
#define GEN_TRAIT_CONST(name, type, ...) static constexpr type name##Traits = name;

#define DEFINE_CUBE_BLOCK_TRAITS(CUBE_BLOCK_CLASS)     TEMPLATES_DEF_NO_DEFAULT     struct CubeBlockTraits<CUBE_BLOCK_CLASS<TEMPLATE_ARGS>> {         CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TRAIT_TYPE)         CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_TRAIT_CONST)     }

DEFINE_CUBE_BLOCK_TRAITS(SFAMatmulService);
DEFINE_CUBE_BLOCK_TRAITS(SFAMatmulServiceDummy);

#define GEN_ARGS_TYPE(name, ...) using name = typename CubeBlockTraits<CubeBlockType>::name##_TRAITS;
#define GEN_ARGS_CONST(name, type, ...) static constexpr type name = CubeBlockTraits<CubeBlockType>::name##Traits;
#define ARGS_TRAITS     CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_ARGS_TYPE)     CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_ARGS_CONST)
}
#endif
