#ifndef SPARSE_FLASH_ATTENTION_SERVICE_VECTOR_MLA_H
#define SPARSE_FLASH_ATTENTION_SERVICE_VECTOR_MLA_H

#include "util_regbase.h"
#include "sparse_flash_attention_common_arch35.h"
#include "../../asu_kv_core/asu_mtp_geometry.h"
#ifndef ASU_MP_NULLIDX
#define ASU_MP_NULLIDX 0
#endif
#include "kernel_operator_list_tensor_intf.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "c_api/vector_datamove/vector_datamove.h"

#ifndef SFA_BMM2_L0C_ACCUM
#define SFA_BMM2_L0C_ACCUM 0
#endif
#ifndef SFA_KV_DATACOPY_PLAIN
#define SFA_KV_DATACOPY_PLAIN 2
#endif

#ifndef SFA_A2_REF_BIAS_ON
#define SFA_A2_REF_BIAS_ON 0
#endif
#ifndef SFA_A2_REF_BIAS_VAL
#define SFA_A2_REF_BIAS_VAL 6.0f
#endif
#ifndef SFA_A2_DIAG
#define SFA_A2_DIAG 0
#endif

#if __has_include("../../common/op_kernel/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_sfa.h")
#include "../../common/op_kernel/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_sfa.h"
#else
#include "../../common/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_sfa.h"
#endif

#if __has_include("../../common/op_kernel/arch35/vf/vf_flashupdate_new.h")
#include "../../common/op_kernel/arch35/vf/vf_flashupdate_new.h"
#else
#include "../../common/arch35/vf/vf_flashupdate_new.h"
#endif

#if __has_include("../../common/op_kernel/buffers_policy.h")
#include "../../common/op_kernel/buffers_policy.h"
#else
#include "../../common/buffers_policy.h"
#endif
#if __has_include("../../common/op_kernel/buffer_manager.h")
#include "../../common/op_kernel/buffer_manager.h"
#else
#include "../../common/buffer_manager.h"
#endif
#if __has_include("../../common/op_kernel/buffer.h")
#include "../../common/op_kernel/buffer.h"
#else
#include "../../common/buffer.h"
#endif

using namespace AscendC;
using namespace FaVectorApi;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace matmul;

#include "sparse_flash_attention_phase_c.h"

namespace BaseApi {

static constexpr uint32_t KVNZ_VF_RING_ROWS = 16U;

#ifndef KVQ_ENABLE
#define KVQ_ENABLE 1
#endif
#ifndef KVQ_SELFTEST
#define KVQ_SELFTEST 0
#endif

#ifndef KVQ_GM_DIAG
#define KVQ_GM_DIAG 0
#endif
#if KVQ_ENABLE
static constexpr uint32_t KVQ_IN_ROW_BYTES = 672U;
static constexpr uint32_t KVQ_SRC_ROW_BYTES = 656U;
static constexpr uint32_t KVQ_NOPE_BYTES   = 512U;
static constexpr uint32_t KVQ_ROPE_BYTES   = 128U;
static constexpr uint32_t KVQ_SCALE_OFF    = 640U;
static constexpr uint32_t KVQ_SCALE_BYTES  = 16U;
static constexpr uint32_t KVQ_GROUP_ELM    = 128U;
static constexpr uint32_t KVQ_REC_ELM      = 576U;
static_assert(KVQ_IN_ROW_BYTES == KVQ_NOPE_BYTES + KVQ_ROPE_BYTES + KVQ_SCALE_BYTES + 16U,
              "combine row layout: nope + rope + scale + pad must equal 672B");
static_assert(KVQ_IN_ROW_BYTES % 32U == 0U, "row must stay 32B aligned");
static_assert(KVQ_SRC_ROW_BYTES == KVQ_NOPE_BYTES + KVQ_ROPE_BYTES + KVQ_SCALE_BYTES,
              "external source row = nope + rope + scale, no pad");
static_assert(KVQ_IN_ROW_BYTES - KVQ_SRC_ROW_BYTES == 16U,
              "internal row pads the official 656B source row up to 32B-aligned 672B");
static_assert(KVQ_NOPE_BYTES % KVQ_GROUP_ELM == 0U, "nope must split into whole 128-element groups");
static_assert(KVQ_SCALE_OFF + KVQ_SCALE_BYTES <= KVQ_SRC_ROW_BYTES, "scale must fit inside the source row");
#endif

static constexpr int16_t  ASU_HOST_KV_MARKER  = 0x5A57;
static constexpr int32_t  ASU_HOST_ERR_CTRL   = 9;
static constexpr uint32_t ASU_HOST_ROW_BYTES  = 656U;
static constexpr uint32_t ASU_HOST_COMMIT_UB  = 1024U;
static_assert(ASU_HOST_ROW_BYTES == KVQ_SRC_ROW_BYTES, "host pool row must be the 656B source row");

TEMPLATES_DEF
class SFAVectorService {
public:

    static constexpr uint32_t BUFFER_SIZE_BYTE_32B = 32;

    static constexpr uint32_t s1BaseSize = 64;
    static constexpr uint32_t s2BaseSize = 128;
    static constexpr uint32_t vec1Srcstride = (s1BaseSize >> 1) + 1;
    static constexpr uint32_t dVTemplateType = 512;
    static constexpr uint32_t dTemplateAlign64 = Align64Func(dVTemplateType);
    static constexpr uint32_t dVTemplateTypeInput = 576;
#if KVQ_ENABLE
    // 外部 packed KV 行的元素类型由模板参数 KVIN_T 承载（fp8_e4m3fn_t / int8_t，同为 1B），
    // 因此行宽常量 kVkRowBytes / kVkSrcRowBytes 全部不变。
    // 不能改成 KV_T 的语义：KV_T 表示"反量化后的 2B 类型"（= Q_T），全文件 9 处活代码的
    // sizeof(KV_T) 依赖这一点（含 DataCopy 的 blockLen）。
    using KVInT = KVIN_T;
    static constexpr uint32_t kVkRowBytes = KVQ_IN_ROW_BYTES;
    static constexpr uint32_t kVkSrcRowBytes = KVQ_SRC_ROW_BYTES;
#else
    using KVInT = KV_T;
    static constexpr uint32_t kVkRowBytes = dVTemplateTypeInput * static_cast<uint32_t>(sizeof(KV_T));
    static constexpr uint32_t kVkSrcRowBytes = kVkRowBytes;
#endif
    static constexpr uint32_t kVkRowElm = kVkRowBytes / static_cast<uint32_t>(sizeof(KVInT));
    static constexpr uint32_t kVkSrcRowElm = kVkSrcRowBytes / static_cast<uint32_t>(sizeof(KVInT));
    static constexpr uint32_t kVkOutRowElm = dVTemplateTypeInput;
    static constexpr float R0 = 1.0f;
    static constexpr uint64_t SYNC_SINKS_BUF_FLAG = 6;

    __aicore__ inline SFAVectorService() {};
    __aicore__ inline void InitVecBlock(TPipe *pipe, const SparseFlashAttentionTilingDataMla *__restrict tiling,
                                        CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx,
                                        __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths)
    {
        if ASCEND_IS_AIV {
            tPipe = pipe;
            tilingData = tiling;
            if (actualSeqLengthsQ != nullptr) {
                cuSeqlensQGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQ);
            }
            if (actualSeqLengths != nullptr) {
                actualSeqLengthsKVGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengths);
            }
            this->InitCubeVecSharedParams(sharedParams, aicIdx, subBlockIdx);
            this->GetExtremeValue(this->negativeFloatScalar);
        }
    }

    __aicore__ inline void InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo);

    __aicore__ inline void CleanOutput(__gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax,
                                       __gm__ uint8_t *softmaxSum, ConstInfo &constInfo);
    __aicore__ inline void InitGlobalBuffer(__gm__ uint8_t *key, __gm__ uint8_t *value,
                                            __gm__ uint8_t *keyRope, __gm__ uint8_t *sparseIndices,
                                            __gm__ uint8_t *blockTable, __gm__ uint8_t *softmaxMax,
                                            __gm__ uint8_t *softmaxSum);
    __aicore__ inline void InitOutputSingleCore(ConstInfo &constInfo);
    __aicore__ inline void ProcessVec0(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        const RunInfo &runInfo, ConstInfo &constInfo, int32_t startPos);
    __aicore__ inline void ProcessVec0Gm(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
        const RunInfo &runInfo, ConstInfo &constInfo, int32_t startPos);
    __aicore__ inline void ProcessVec1(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputBuf,
        Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm1ResBuf, RunInfo &runInfo,
        ConstInfo &constInfo);
    using mm2ResPos = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    __aicore__ inline void ProcessVec2(mm2ResPos &bmm2ResBuf, RunInfo &runInfo,
        ConstInfo &constInfo);
    __aicore__ inline void KvNzSelfCheck();
    __aicore__ inline void AsuSetPartialBase(__gm__ uint8_t *base);
    __aicore__ inline void AsuPhaseCMerge(__gm__ uint8_t *wsBase, ConstInfo &constInfo);
    __aicore__ inline void AsuWritePartialStat(RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void A2DiagDump();
    __aicore__ inline void AsuZeroPartialStat(ConstInfo &constInfo);

private:
    __aicore__ inline void ProcessSparseKv(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        const RunInfo &runInfo, ConstInfo &constInfo, int32_t startPos);
    __aicore__ inline void ProcessSparseKvGm(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
        const RunInfo &runInfo, ConstInfo &constInfo, int32_t startPos);
    __aicore__ inline void CalSparseCalSizeGm(const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void CopyOutKvUb2Gm(Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
        LocalTensor<KVInT> kvOutUb, int64_t dealRow, int64_t s2StartIdx, const RunInfo &runInfo,
        ConstInfo &constInfo);
    __aicore__ inline int32_t GetkeyOffset(int32_t s2Idx, const RunInfo &runInfo, ConstInfo &constInfo);
public:
    __aicore__ inline void AsuSetSource(__gm__ uint8_t *srcKey, __gm__ uint8_t *srcRope,
        __gm__ uint8_t *srcBt, __gm__ uint8_t *tokPos, int64_t srcTblW);
    __aicore__ inline void AsuSetOffloadRoute(int64_t memberStride, int64_t ctrlOff, int64_t segLen);
    __aicore__ inline void AsuSetHostKv(int64_t hostKvAddr, int64_t hostBlocks, int64_t tblCols,
                                        int64_t blockSz, int64_t rows, bool primary);
    __aicore__ inline void AsuPreloadSlotMissRow(uint32_t bIdx, int64_t rowAnchor);
    __aicore__ inline int32_t AsuResolveFromV(int16_t v, int32_t rowIdx, const RunInfo &runInfo,
                                            int32_t &slot);
    __aicore__ inline void AsuResolveS2Pair(int32_t rowIdx0, const RunInfo &runInfo,
                                            int32_t &token0Idx, int32_t &token1Idx,
                                            int32_t &slot0, int32_t &slot1);
private:
    __aicore__ inline void AsuEncodeRouteRow(uint32_t bIdx);
    __aicore__ inline void AsuCommitCurrentKv(uint32_t row);
    __aicore__ inline int32_t AsuSrcOffsetFromRow(int32_t rowIdx, const RunInfo &runInfo);
    __aicore__ inline void GetRealCmpS2Idx(int32_t &token0Idx, int32_t &token1Idx,
        int32_t &slot0, int32_t &slot1, int64_t s2IdxInBase,
        const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void CopyInKvNotSparse(LocalTensor<KVInT> kvMergUb, int64_t v0Loop, int64_t dealRow,
        int64_t s2StartIdx, const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline uint32_t CopyInKvSparse(LocalTensor<KVInT> kvInUb, int64_t startRow, int32_t token0Idx,
        int32_t token1Idx, int32_t slot0, int32_t slot1, const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void CalSparseCalSize(const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void WriteKvUb2L1Nz(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        LocalTensor<KVInT> kvOutUb, int64_t dealRow, int64_t s2StartIdx, const RunInfo &runInfo,
        ConstInfo &constInfo);
    __aicore__ inline void CopyInSingleKv(LocalTensor<KVInT> kvInUb,
        int64_t startRow, int32_t keyOffset, ConstInfo &constInfo);

    __aicore__ inline void KvRowToNz(LocalTensor<Q_T> &nzUb, LocalTensor<KVInT> &srcUb, uint32_t rows);

    __aicore__ inline void AsuWriteBackMiss(const LocalTensor<KVInT> &kvUb, int64_t startRow,
        int32_t slot, ConstInfo &constInfo);

    using VEC2_RES_T = T;
    template <typename VEC2_RES_T>
    __aicore__ inline void Bmm2DataCopyOut(RunInfo &runInfo, ConstInfo &constInfo,
        LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx, int64_t vec2CalcSize = 0,
        int64_t dColOffset = 0);
    template <typename VEC2_RES_T>
    __aicore__ inline void CopyOutAttentionOut(RunInfo &runInfo,
        ConstInfo &constInfo, LocalTensor<VEC2_RES_T> &vec2ResUb,
        int64_t vec2S1Idx, int64_t vec2CalcSize, int64_t dColOffset = 0);
    __aicore__ inline void SoftmaxInitBuffer();
    __aicore__ inline void CopyFALseToGm(RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void InitCubeVecSharedParams(CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx);
    __aicore__ inline void GetExtremeValue(T &negativeScalar);
    __aicore__ inline void InitSinksBuffer(ConstInfo &constInfo);

    TPipe *tPipe;
    const SparseFlashAttentionTilingDataMla *__restrict tilingData;

    GlobalTensor<OUTPUT_T> attentionOutGm;
    GlobalTensor<KVInT> keyGm;
    GlobalTensor<KVInT> keyRopeGm;
    GlobalTensor<int32_t> sparseIndicesGm;

    GlobalTensor<int16_t> asuSlotOutGm_;
    GlobalTensor<int8_t>  asuHostKvGm_;
    int64_t asuHitSegBase_ = 0;
    __aicore__ inline uint32_t ParticipatingAivNum() const
    {
        const uint32_t clusters = static_cast<uint32_t>(this->tilingData->singleCoreParams.usedCoreNum);
        return (clusters != 0U) ? (CV_RATIO * clusters) : (CV_RATIO * static_cast<uint32_t>(GetBlockNum()));
    }

    __aicore__ inline uint32_t S2SplitNum(const ConstInfo &ci) const
    {
        if constexpr (IS_SPLIT_G) {
            return 1U;
        }
        const uint32_t gNum = (ci.gSize > 64) ? 2U : 1U;
        const uint32_t tasks = (ci.bSize == 0U) ? 1U : static_cast<uint32_t>(ci.bSize);
        uint32_t n = static_cast<uint32_t>(GetBlockNum()) / (tasks * gNum);
        if (n == 0U) {
            n = 1U;
        }
        if (n > SFA_S2_SPLIT) {
            n = SFA_S2_SPLIT;
        }
        // ★ 只允许 {1,2,4}：本值同时喂给 AsuWritePartialStat（写几段）、AsuZeroPartialStat
        //   与 AsuPhaseCMerge（merge 几段，模板桶只有 4/2/1）。nSeg==3 会落进 <1> 桶 ⇒
        //   只合并第 0 段、静默丢 2/3 的 KV 贡献，不 Trap。必须与 kernel_mla.h 那份逐字相同。
        n = (n >= 4U) ? 4U : ((n >= 2U) ? 2U : 1U);
        return n;
    }

    int64_t asuHitSegLen_  = 0;
    int64_t dbgCalls_ = 0;
    int64_t dbgZeroCalls_ = 0;
    int64_t dbgGatherRows_ = 0;
    int64_t dbgWinSize_ = 0;
    int64_t dbgMeet_ = 0;

    GlobalTensor<KVInT>   asuSrcKeyGm_;
    GlobalTensor<KVInT>   asuSrcRopeGm_;
    GlobalTensor<int32_t> asuSrcBtGm_;
    GlobalTensor<int32_t> asuTokPosGm_;
    int64_t asuSrcTblW_  = 0;
    int64_t asuSrcMark_  = 0;
    GlobalTensor<int32_t> blockTableGm;
    GlobalTensor<int32_t> cuSeqlensQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;
    GlobalTensor<float> softmaxMaxGm;
    GlobalTensor<float> softmaxSumGm;
    __gm__ uint8_t *partialBase_ = nullptr;
    LocalTensor<float> lseUb;

    TBuf<> commonTBuf;
    TBuf<> sinksBuf;
    TQue<QuePosition::VECOUT, 1> stage1OutQue[2];
    static constexpr uint32_t KVNZ_RING_DEPTH      = 1U;
    static constexpr uint32_t KVNZ_GATHER_DEPTH      = 2U;
    static_assert(KVNZ_GATHER_DEPTH >= 2U, "GM relay path reuses wbRow_/wbSlot_/stage0OutBuf[1]");
    static constexpr uint32_t KVNZ_GATHER_ROWS       = KVNZ_VF_RING_ROWS;
#if KVQ_ENABLE
    static constexpr uint32_t KVNZ_GATHER_SLOT_BYTES = kVkRowBytes * KVNZ_GATHER_ROWS;
#else
    static constexpr uint32_t KVNZ_GATHER_SLOT_BYTES = 576U * KVNZ_GATHER_ROWS * sizeof(KV_T);
#endif
    static constexpr uint32_t KVNZ_RING_ROWS       = KVNZ_VF_RING_ROWS;
    static constexpr uint32_t KVNZ_RING_SLOT_BYTES = 576U * KVNZ_RING_ROWS * sizeof(KV_T);
#if KVQ_ENABLE
    static_assert(KVNZ_GATHER_SLOT_BYTES == KVQ_IN_ROW_BYTES * KVNZ_GATHER_ROWS, "fp8 ND slot = rows x 672B");
    static_assert(KVNZ_RING_SLOT_BYTES == 576U * 16U * sizeof(KV_T), "NZ slot must stay fp16 (L1 dtype = half)");
    static_assert(200192U + KVNZ_GATHER_DEPTH * KVNZ_GATHER_SLOT_BYTES +
                      KVNZ_RING_DEPTH * KVNZ_RING_SLOT_BYTES <= 262144U,
                  "fp8 UB budget (direct path: base 200192 + G*ND + R*NZ)");
#endif
    TBuf<> stage0OutBuf[KVNZ_GATHER_DEPTH + KVNZ_RING_DEPTH];
    TBuf<> stage2OutBuf;
    TEventID mte3ToVAttnOutId;
    TEventID vToMte3AttnOutId;
    TEventID mte3ToVLseOutId;
    TEventID vToMte3LseOutId;
    TBuf<> softmaxMaxBuf[2];
    TBuf<> softmaxSumBuf[2];
    TBuf<> softmaxExpBuf[2];
    TBuf<> mRefBuf[2];
    float dbgGMax_ = 0.0f;
    float dbgLMin_ = 0.0f;
    float dbgLMax_ = 0.0f;
    int32_t dbgNOver_ = 0;
    int32_t dbgM_ = 0;
    int32_t dbgBlk_ = 0;
    TBuf<> dequantScaleBuff;
    TBuf<> lseBuf;

    TEventID mte2ToV;
    TEventID mte2ToMte3[KVNZ_GATHER_DEPTH];
    TEventID mte3ToMte2[KVNZ_GATHER_DEPTH];

    TEventID gmMte3ToMte2[2];
    TEventID gmMte2ToMte3[2];

    static constexpr uint32_t KVNZ_CHUNK_BYTES = 512U;
    static constexpr uint32_t KVNZ_CHUNK_STRIDE = 512U;
    static constexpr uint32_t KVNZ_CHUNK_NUM = 36U;

#ifndef KVNZ_FILL_BAND
#define KVNZ_FILL_BAND 0
#endif

#ifndef KVNZ_VF_ROWTAG
#define KVNZ_VF_ROWTAG 0
#endif

#ifndef KVNZ_COPY_MODE
#define KVNZ_COPY_MODE 3
#endif

#ifndef KVNZ_FILL_ONE
#define KVNZ_FILL_ONE 0
#endif

#ifndef KVNZ_FILL_P_HALF
#define KVNZ_FILL_P_HALF 0
#endif

#ifndef KVNZ_FILL_CHUNK
#define KVNZ_FILL_CHUNK 0
#endif

#ifndef KVNZ_DUMP
#define KVNZ_DUMP 0
#endif

#ifndef KVNZ_SELFCHK
#define KVNZ_SELFCHK 0
#endif
    TEventID kvNzVToMte3 = 0;
    TEventID kvNzRingMte3ToV[KVNZ_RING_DEPTH] = {};
    uint32_t kvzRingIdx_ = 0;
    uint32_t fillBandSeq_ = 0;
    uint32_t kvzAn_          = 0U;
    uintptr_t kvzL1Addr_     = 0U;
    uint32_t kvzLastS2Start_ = 0U;
    uint32_t kvzLastDealRow_ = 0U;
    uint32_t kvzCallCnt_     = 0U;
    uint32_t kvzRowSum_      = 0U;
    uint32_t kvNzDumpCnt_ = 0;
    bool kvNzDumped_ = false;
    uint32_t stCalls_ = 0;
    uint32_t stRows_ = 0;
    int64_t  stS2Start_ = 0;
    uint32_t stCalSize_ = 0;
    uint32_t stAn_ = 0;
    uint32_t stRealS2_ = 0;

    bool isSinks = false;
    T negativeFloatScalar;
    uint32_t maxBlockNumPerBatch;
    uint32_t blockSize;

    int64_t sparseCalSize;
    int64_t sparseS2Start;
    int64_t sparseS2End;

    TBuf<> asuSlotMissBuff_;

    TBuf<> asuRtQBuff_;
    TBuf<> asuRtTmpBuff_;
    TBuf<> asuSrcAuxBuff_;
    TBuf<> asuSrcBlkRowBuff_;
    TBuf<> asuCommitBuff_;
    LocalTensor<int8_t> asuCommitUb_;
    LocalTensor<int16_t> asuSlotRowUb_;
    LocalTensor<int32_t> asuSlotRow32Ub_;
    LocalTensor<int16_t> asuRtQ_;
    LocalTensor<int16_t> asuRtTmp_;
    int64_t  asuMemberStride_ = 0;
    int64_t  asuCtrlOff_      = 0;
    int64_t  asuSegLen_       = 0;
    bool     asuRouteOn_      = false;
    LocalTensor<int32_t> asuSrcTokRowUb_;
    LocalTensor<int32_t> asuSrcBlkRowUb_;
    int64_t  asuRowAnchor_       = 0;
#if KVQ_ENABLE
    int32_t  asuTopkBase_        = 0;
    int32_t  asuRowBase0_        = 0;
    DataCopyParams asuKvCopyParams_;
    DataCopyExtParams asuKvSrcCopyParams_;
    DataCopyPadExtParams<KVInT> asuKvSrcPadParams_;
#endif
    uint32_t asuAuxBIdx_         = 0xFFFFFFFFU;
    bool     asuAuxOn_           = false;
    bool     asuBlkRowPreloaded_ = false;

    TEventID asuMte2ToS_         = 0;

    TEventID asuMissWbId_        = 0;
    TEventID asuCommitM2M3_      = 0;
    TEventID asuCommitM3M2_      = 0;
    int64_t  asuHostBlocks_      = 0;
    int64_t  asuHostCols_        = 0;
    int64_t  asuHostBs_          = 0;
    int64_t  asuHostRows_        = 0;
    bool     asuHostOn_          = false;
    bool     asuHostPrimary_     = false;
    TEventID asuWbDoneId_[KVNZ_GATHER_DEPTH] = {};
    int64_t wbRow_[KVNZ_GATHER_DEPTH][KVNZ_GATHER_ROWS]  = {};
    int32_t wbSlot_[KVNZ_GATHER_DEPTH][KVNZ_GATHER_ROWS] = {};
    uint32_t wbCnt_[KVNZ_GATHER_DEPTH] = {};
    uint32_t wbCurSlot_ = 0;
};

static constexpr uint32_t ASU_SRC_BLK_ROW_MAX_ELEMS = 1024U;

enum class AsuKvSrc : uint8_t { Hit = 0U, Miss = 1U, Skip = 2U };
struct AsuS2Res {
    AsuKvSrc src       = AsuKvSrc::Skip;
    int64_t  realS2Idx = -1;
    int32_t  slot      = -1;
    int64_t  rowIdx    = -1;
};

__aicore__ inline int64_t AsuDecodeSlot(int16_t v)
{
    if (v >= 0) {
        return static_cast<int64_t>(v);
    }
    if (v == static_cast<int16_t>(-1)) {
        return static_cast<int64_t>(-1);
    }
    return static_cast<int64_t>(-static_cast<int32_t>(v) - 2);
}

static constexpr int32_t ASU_ENC_NULL = -1;
__aicore__ inline int32_t AsuEncMiss(int32_t off) { return -off - 2; }
__aicore__ inline int32_t AsuDecMiss(int32_t enc) { return -enc - 2; }

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
SFAVectorService<TEMPLATE_ARGS>::AsuSetSource(__gm__ uint8_t *srcKey, __gm__ uint8_t *srcRope,
    __gm__ uint8_t *srcBt, __gm__ uint8_t *tokPos, int64_t srcTblW)
{
    asuSrcKeyGm_.SetGlobalBuffer((__gm__ KVInT *)srcKey);
    asuSrcRopeGm_.SetGlobalBuffer((__gm__ KVInT *)srcRope);
    asuSrcBtGm_.SetGlobalBuffer((__gm__ int32_t *)srcBt);
    asuTokPosGm_.SetGlobalBuffer((__gm__ int32_t *)tokPos);
    asuSrcTblW_ = srcTblW;
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
SFAVectorService<TEMPLATE_ARGS>::AsuSetOffloadRoute(int64_t memberStride, int64_t ctrlOff,
                                                   int64_t segLen)
{
    asuMemberStride_ = memberStride;
    asuCtrlOff_      = ctrlOff;
    asuSegLen_       = segLen;
    asuRouteOn_      = (memberStride > 0 && ctrlOff >= 2048 && segLen > 0 && segLen <= 32766);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
SFAVectorService<TEMPLATE_ARGS>::AsuSetHostKv(int64_t hostKvAddr, int64_t hostBlocks,
                                              int64_t tblCols, int64_t blockSz,
                                              int64_t rows, bool primary)
{
    asuHostBlocks_  = hostBlocks;
    asuHostCols_    = tblCols;
    asuHostBs_      = blockSz;
    asuHostRows_    = rows;
    asuHostPrimary_ = primary;
    asuHostOn_      = (hostKvAddr != 0 && hostBlocks > 0 && tblCols > 0 && blockSz > 0 && rows > 0);
    if (asuHostOn_) {
        asuHostKvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(
            static_cast<uintptr_t>(hostKvAddr)));
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
SFAVectorService<TEMPLATE_ARGS>::AsuCommitCurrentKv(uint32_t row)
{
    if (!asuHostOn_ || !asuHostPrimary_ || static_cast<int64_t>(row) >= asuHostRows_) {
        return;
    }
    const int64_t ctrl = static_cast<int64_t>(row) * asuMemberStride_ + asuCtrlOff_;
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
    const int64_t page = static_cast<int64_t>(
        asuSrcBtGm_.GetValue(static_cast<uint64_t>(row) * static_cast<uint64_t>(asuHostCols_) +
                             static_cast<uint64_t>(token / asuHostBs_)));
    if (page < 0 || page >= asuHostBlocks_) {
        AscendC::Trap();
        return;
    }
    const int64_t stride = static_cast<int64_t>(asuSlotOutGm_.GetValue(ctrl + 6));
    if (asuSegLen_ > 0 && stride != asuSegLen_) {
        // 上游 membership[ctrl+6] 的 dest 段长必须与 tiling 派生值一致，
        // 否则「写侧 srcRow = pool*stride + slot」与「读侧 pool*asuSegLen_ + slot」地址分叉。
        AscendC::Trap();
        return;
    }
    const int64_t slot   = static_cast<int64_t>(asuSlotOutGm_.GetValue(ctrl + 14));
    if (slot < 0 || slot >= stride) {
        AscendC::Trap();
        return;
    }
    const int64_t srcRow = static_cast<int64_t>(asuSlotOutGm_.GetValue(ctrl + 4)) * stride + slot;
    if (srcRow < 0) {
        AscendC::Trap();
        return;
    }
    const int64_t hostRow = page * asuHostBs_ +
                            static_cast<int64_t>(token % static_cast<uint32_t>(asuHostBs_));

    DataCopyExtParams cp;
    cp.blockCount = 1U;
    cp.blockLen   = ASU_HOST_ROW_BYTES;
    cp.srcStride  = 0U;
    cp.dstStride  = 0U;
    DataCopyPadExtParams<int8_t> pp;
    pp.isPad        = false;
    pp.leftPadding  = 0;
    pp.rightPadding = 0;
    pp.paddingValue = 0;
    DataCopyPad(asuCommitUb_, keyGm.template ReinterpretCast<int8_t>()[srcRow * kVkRowElm], cp, pp);
    SetFlag<AscendC::HardEvent::MTE2_MTE3>(asuCommitM2M3_);
    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(asuCommitM2M3_);
    DataCopyPad(asuHostKvGm_[hostRow * ASU_HOST_ROW_BYTES], asuCommitUb_, cp);
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(asuCommitM3M2_);
    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(asuCommitM3M2_);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
SFAVectorService<TEMPLATE_ARGS>::AsuEncodeRouteRow(uint32_t bIdx)
{

    const int16_t nSlot = static_cast<int16_t>(-asuSegLen_ - 2);
    (void)bIdx;

    Maxs(asuRtQ_, asuSlotRowUb_, static_cast<int16_t>(-1), 2048);
    PipeBarrier<PIPE_V>();
    Mins(asuRtQ_, asuRtQ_, static_cast<int16_t>(1), 2048);
    PipeBarrier<PIPE_V>();
    Mul(asuRtTmp_, asuRtQ_, asuRtQ_, 2048);
    PipeBarrier<PIPE_V>();
    Adds(asuRtQ_, asuSlotRowUb_, static_cast<int16_t>(-1), 2048);
    PipeBarrier<PIPE_V>();
    Mul(asuRtQ_, asuRtQ_, asuRtTmp_, 2048);
    PipeBarrier<PIPE_V>();
    Muls(asuRtTmp_, asuRtTmp_, static_cast<int16_t>(-1), 2048);
    PipeBarrier<PIPE_V>();
    Adds(asuRtTmp_, asuRtTmp_, static_cast<int16_t>(1), 2048);
    PipeBarrier<PIPE_V>();
    Muls(asuRtTmp_, asuRtTmp_, nSlot, 2048);
    PipeBarrier<PIPE_V>();
    Add(asuSlotRowUb_, asuRtQ_, asuRtTmp_, 2048);
    PipeBarrier<PIPE_V>();
    PipeBarrier<PIPE_ALL>();
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
SFAVectorService<TEMPLATE_ARGS>::AsuPreloadSlotMissRow(uint32_t bIdx, int64_t rowAnchor)
{
    if (GetSubBlockIdx() == 0) {
        AsuCommitCurrentKv(bIdx);
    }
    asuRowAnchor_ = rowAnchor;

    const uint64_t rowBase = asuRouteOn_
        ? (static_cast<uint64_t>(bIdx) * static_cast<uint64_t>(asuMemberStride_) +
           static_cast<uint64_t>(asuCtrlOff_) - 2048U)
        : (static_cast<uint64_t>(bIdx) * 2048U);
    DataCopy(asuSlotRowUb_, asuSlotOutGm_[rowBase], 2048U);

    asuBlkRowPreloaded_ = false;
    asuAuxBIdx_ = static_cast<uint32_t>(bIdx);
    asuAuxOn_ = (asuSrcTblW_ != 0);
    if (asuAuxOn_) {

        DataCopy(asuSrcTokRowUb_, asuTokPosGm_[static_cast<uint64_t>(bIdx) * 2048U], 2048U);
        if (asuSrcTblW_ <= static_cast<int64_t>(ASU_SRC_BLK_ROW_MAX_ELEMS)) {
            DataCopyExtParams blkRowParams;
            blkRowParams.blockCount = 1;
            blkRowParams.srcStride  = 0;
            blkRowParams.dstStride  = 0;
            blkRowParams.blockLen   =
                static_cast<uint32_t>(asuSrcTblW_) * static_cast<uint32_t>(sizeof(int32_t));
            DataCopyPadExtParams<int32_t> blkRowPad;
            DataCopyPad(asuSrcBlkRowUb_,
                        asuSrcBtGm_[static_cast<uint64_t>(bIdx) * static_cast<uint64_t>(asuSrcTblW_)],
                        blkRowParams, blkRowPad);
            asuBlkRowPreloaded_ = true;
        }
    }
    SetFlag<AscendC::HardEvent::MTE2_S>(asuMte2ToS_);
    WaitFlag<AscendC::HardEvent::MTE2_S>(asuMte2ToS_);
    if (asuRouteOn_) {
        AsuEncodeRouteRow(bIdx);
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline int32_t
SFAVectorService<TEMPLATE_ARGS>::AsuSrcOffsetFromRow(int32_t rowIdx, const RunInfo &runInfo)
{
    const int32_t bs = static_cast<int32_t>(blockSize);
    if (bs <= 0 || asuSrcTblW_ <= 0) {
        return -1;
    }
    int32_t srcToken;
    if (asuAuxOn_ && static_cast<uint32_t>(runInfo.boIdx) == asuAuxBIdx_ && rowIdx < 2048) {
        srcToken = asuSrcTokRowUb_.GetValue(static_cast<uint32_t>(rowIdx));
    } else {
        srcToken = asuTokPosGm_.GetValue(static_cast<uint64_t>(runInfo.boIdx) * 2048U +
                                         static_cast<uint64_t>(rowIdx));
    }
    if (srcToken < 0) {
        return -1;
    }
    const int32_t tok = static_cast<int32_t>(srcToken);
    const int32_t blk = tok / bs;
    if (blk >= static_cast<int32_t>(asuSrcTblW_)) {
        // 与友商一致：token 超出 host_block_table 表宽 = 调用方契约违规 ⇒ Trap。
        AscendC::Trap();
        return -1;
    }
    const int32_t off = tok - blk * bs;
    int32_t physBlock;
    const uint32_t hbtRow = static_cast<uint32_t>(runInfo.boIdx);
    if (asuBlkRowPreloaded_ && asuAuxOn_ &&
        static_cast<uint32_t>(runInfo.boIdx) == asuAuxBIdx_) {
        physBlock = asuSrcBlkRowUb_.GetValue(static_cast<uint32_t>(blk));
    } else {
        physBlock = asuSrcBtGm_.GetValue(static_cast<uint64_t>(hbtRow) *
                                         static_cast<uint64_t>(asuSrcTblW_) +
                                         static_cast<uint64_t>(blk));
    }
    if (physBlock < 0 || (asuHostBlocks_ > 0 &&
                          static_cast<int64_t>(physBlock) >= asuHostBlocks_)) {
        // 与友商一致：page ∉ [0, host_block_count) ⇒ Trap（写侧 AsuCommitCurrentKv 同款）。
        AscendC::Trap();
        return -1;
    }
    return physBlock * bs + off;
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline int32_t
SFAVectorService<TEMPLATE_ARGS>::AsuResolveFromV(int16_t v, int32_t rowIdx, const RunInfo &runInfo,
                                                 int32_t &slot)
{

    slot = -1;
#if KVQ_ENABLE
    if (likely(v >= 0)) {
        return static_cast<int32_t>(v);
    }
#endif
    if (v == static_cast<int16_t>(-1)) {
        return ASU_ENC_NULL;
    }
    if (v <= static_cast<int16_t>(-2)) {
        slot = static_cast<int32_t>(AsuDecodeSlot(v));
        const int32_t off = AsuSrcOffsetFromRow(rowIdx, runInfo);
        return (off < 0) ? ASU_ENC_NULL : AsuEncMiss(off);
    }
    return static_cast<int32_t>(v);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
SFAVectorService<TEMPLATE_ARGS>::AsuResolveS2Pair(int32_t rowIdx0, const RunInfo &runInfo,
    int32_t &token0Idx, int32_t &token1Idx, int32_t &slot0, int32_t &slot1)
{
    int16_t v0 = 0;
    int16_t v1 = 0;
    if (likely((rowIdx0 & 1) == 0)) {
        const int32_t q = asuSlotRow32Ub_.GetValue(static_cast<uint32_t>(rowIdx0 >> 1));
        v0 = static_cast<int16_t>(q);
        v1 = static_cast<int16_t>(q >> 16);
    } else {
        v0 = asuSlotRowUb_.GetValue(static_cast<uint32_t>(rowIdx0));
        v1 = asuSlotRowUb_.GetValue(static_cast<uint32_t>(rowIdx0 + 1));
    }
    token0Idx = AsuResolveFromV(v0, rowIdx0, runInfo, slot0);
    token1Idx = AsuResolveFromV(v1, rowIdx0 + 1, runInfo, slot1);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
SFAVectorService<TEMPLATE_ARGS>::GetRealCmpS2Idx(int32_t &token0Idx, int32_t &token1Idx,
    int32_t &slot0, int32_t &slot1, int64_t s2IdxInBase,
    const RunInfo &runInfo, ConstInfo &constInfo)
{

#if !KVQ_ENABLE
    const int32_t asuSlotRowBase = static_cast<int32_t>(runInfo.boIdx) * 2048;
    const int32_t asuInRowBase = static_cast<int32_t>(runInfo.s1oIdx) *
                                 static_cast<int32_t>(constInfo.sparseBlockCount);
    const int32_t cmpS2LoopCnt = static_cast<int32_t>(runInfo.s2LoopCount);
#endif
#if KVQ_ENABLE
    const int32_t topkKIdx = asuTopkBase_ + static_cast<int32_t>(s2IdxInBase);
#else
    const int32_t topkKIdx = static_cast<int32_t>(s2IdxInBase) +
                             cmpS2LoopCnt * static_cast<int32_t>(constInfo.s2BaseSize);
#endif

    if constexpr (ASU_MP_NULLIDX) {
        token0Idx = -1;
        token1Idx = -1;
        slot0 = -1;
        slot1 = -1;
        return;
    }

    token0Idx = -1;
    token1Idx = -1;
    slot0 = -1;
    slot1 = -1;
    if (unlikely(topkKIdx >= static_cast<int32_t>(constInfo.sparseBlockCount))) {
        return;
    }
#if KVQ_ENABLE
    const int32_t rowIdx0 = asuRowBase0_ + topkKIdx;
#else
    const int32_t rowIdx0 = asuSlotRowBase + asuInRowBase + topkKIdx -
                            static_cast<int32_t>(asuRowAnchor_);
#endif
    const int32_t topkK1 = topkKIdx + 1;
    if (unlikely((topkK1 >= static_cast<int32_t>(constInfo.sparseBlockCount)) ||
                 (s2IdxInBase + 1 >= sparseS2End))) {
        token0Idx = AsuResolveFromV(asuSlotRowUb_.GetValue(static_cast<uint32_t>(rowIdx0)),
                                    rowIdx0, runInfo, slot0);
        return;
    }
    AsuResolveS2Pair(rowIdx0, runInfo, token0Idx, token1Idx, slot0, slot1);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline
int32_t SFAVectorService<TEMPLATE_ARGS>::GetkeyOffset(
    int32_t s2Idx, const RunInfo &runInfo, ConstInfo &constInfo)
{
    (void)runInfo;
    (void)constInfo;
    if (s2Idx < 0) {
        return s2Idx;
    }
    return asuHitSegBase_ + s2Idx;
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
SFAVectorService<TEMPLATE_ARGS>::CopyInSingleKv(LocalTensor<KVInT> kvInUb, int64_t startRow,
    int32_t keyOffset, ConstInfo &constInfo)
{
#if KVQ_ENABLE
    if (keyOffset == ASU_ENC_NULL) {
        return;
    }
    if (keyOffset <= -2) {
        const int32_t srcOff = AsuDecMiss(keyOffset);
        DataCopyPad(kvInUb[startRow * kVkRowElm], asuSrcKeyGm_[srcOff * kVkSrcRowElm],
                    asuKvSrcCopyParams_, asuKvSrcPadParams_);
    } else {
        DataCopy(kvInUb[startRow * kVkRowElm], keyGm[keyOffset * kVkRowElm], asuKvCopyParams_);
    }
    return;
#endif
    if (keyOffset == ASU_ENC_NULL) {
        return;
    }
    DataCopyExtParams intriParams;

    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    DataCopyPadExtParams<KVInT> padParams;

    const int32_t recDim = static_cast<int32_t>(constInfo.dSizeNope) +
                           static_cast<int32_t>(constInfo.dSizeRope);
    intriParams.blockLen = static_cast<uint32_t>(recDim * static_cast<int32_t>(sizeof(KV_T)));
    padParams.isPad = true;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;
    if (keyOffset <= -2) {

        const int32_t srcOff = AsuDecMiss(keyOffset);
#if (SFA_KV_DATACOPY_PLAIN == 2)
        DataCopyParams kp;
        kp.blockCount = 1U;
        kp.blockLen   = static_cast<uint16_t>((constInfo.dSizeNope * sizeof(KV_T)) >> 5);
        kp.srcStride  = 0U;
        kp.dstStride  = 0U;
        DataCopy(kvInUb[startRow * 576], asuSrcKeyGm_[srcOff * constInfo.dSizeNope], kp);
        kp.blockLen   = static_cast<uint16_t>((constInfo.dSizeRope * sizeof(KV_T)) >> 5);
        DataCopy(kvInUb[startRow * 576 + constInfo.dSizeNope],
                 asuSrcRopeGm_[srcOff * constInfo.dSizeRope], kp);
#else
        intriParams.blockLen = static_cast<uint32_t>(constInfo.dSizeNope * sizeof(KV_T));
        DataCopyPad(kvInUb[startRow * 576], asuSrcKeyGm_[srcOff * constInfo.dSizeNope],
                    intriParams, padParams);
        intriParams.blockLen = static_cast<uint32_t>(constInfo.dSizeRope * sizeof(KV_T));
        DataCopyPad(kvInUb[startRow * 576 + constInfo.dSizeNope], asuSrcRopeGm_[srcOff * constInfo.dSizeRope],
                    intriParams, padParams);
#endif
        return;
    }
#if (SFA_KV_DATACOPY_PLAIN == 2)
    {
        DataCopyParams hp;
        hp.blockCount = 1U;
        hp.blockLen   = static_cast<uint16_t>((recDim * static_cast<int32_t>(sizeof(KV_T))) >> 5);
        hp.srcStride  = 0U;
        hp.dstStride  = 0U;
        DataCopy(kvInUb[startRow * 576], keyGm[keyOffset * recDim], hp);
    }
#else
    DataCopyPad(kvInUb[startRow * 576], keyGm[keyOffset * recDim], intriParams, padParams);
#endif
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
SFAVectorService<TEMPLATE_ARGS>::AsuWriteBackMiss(const LocalTensor<KVInT> &kvUb, int64_t startRow,
    int32_t slot, ConstInfo &constInfo)
{
    if (slot < 0 || static_cast<int64_t>(slot) >= asuHitSegLen_) {
        return;
    }
    const int64_t recDim = static_cast<int64_t>(constInfo.dSizeNope) +
                           static_cast<int64_t>(constInfo.dSizeRope);
#if KVQ_ENABLE
#if (SFA_KV_DATACOPY_PLAIN == 3)
    DataCopyParams p;
    p.blockCount = 1U;
    p.blockLen   = static_cast<uint16_t>(kVkRowBytes);
    p.srcStride  = 0U;
    p.dstStride  = 0U;
    DataCopy(keyGm[(asuHitSegBase_ + static_cast<int64_t>(slot)) * kVkRowElm],
             kvUb[startRow * kVkRowElm], p);
#else
    DataCopyExtParams p;
    p.blockCount = 1U;
    p.blockLen   = static_cast<uint32_t>(kVkRowBytes);
    p.srcStride  = 0;
    p.dstStride  = 0;
    DataCopyPad(keyGm[(asuHitSegBase_ + static_cast<int64_t>(slot)) * kVkRowElm],
                kvUb[startRow * kVkRowElm], p);
#endif
#else
#if (SFA_KV_DATACOPY_PLAIN == 3)
    DataCopyParams p;
    p.blockCount = 1U;
    p.blockLen   = static_cast<uint16_t>(recDim * static_cast<int64_t>(sizeof(KV_T)));
    p.srcStride  = 0U;
    p.dstStride  = 0U;
    DataCopy(keyGm[(asuHitSegBase_ + static_cast<int64_t>(slot)) * recDim],
             kvUb[startRow * 576], p);
#else
    DataCopyExtParams p;
    p.blockCount = 1U;
    p.blockLen   = static_cast<uint32_t>(recDim * static_cast<int64_t>(sizeof(KV_T)));
    p.srcStride  = 0;
    p.dstStride  = 0;
    DataCopyPad(keyGm[(asuHitSegBase_ + static_cast<int64_t>(slot)) * recDim],
                kvUb[startRow * 576], p);
#endif
#endif
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline
uint32_t SFAVectorService<TEMPLATE_ARGS>::CopyInKvSparse(
    LocalTensor<KVInT> kvInUb, int64_t startRow, int32_t token0Idx,
    int32_t token1Idx, int32_t slot0, int32_t slot1,
    const RunInfo &runInfo, ConstInfo &constInfo)
{
#if KVQ_ENABLE
    const int32_t ko0 = GetkeyOffset(token0Idx, runInfo, constInfo);
    const int32_t ko1 = GetkeyOffset(token1Idx, runInfo, constInfo);
    uint32_t got = 0U;
    if (ko0 != ASU_ENC_NULL) {
        CopyInSingleKv(kvInUb, startRow, ko0, constInfo);
        if (slot0 >= 0 && static_cast<int64_t>(slot0) < asuHitSegLen_ &&
            wbCnt_[wbCurSlot_] < static_cast<uint32_t>(KVNZ_GATHER_ROWS)) {
            wbRow_[wbCurSlot_][wbCnt_[wbCurSlot_]] = startRow;
            wbSlot_[wbCurSlot_][wbCnt_[wbCurSlot_]] = slot0;
            wbCnt_[wbCurSlot_] += 1U;
        }
        ++got;
    }
    if (ko1 != ASU_ENC_NULL) {
        CopyInSingleKv(kvInUb, startRow + static_cast<int64_t>(got), ko1, constInfo);
        if (slot1 >= 0 && static_cast<int64_t>(slot1) < asuHitSegLen_ &&
            wbCnt_[wbCurSlot_] < static_cast<uint32_t>(KVNZ_GATHER_ROWS)) {
            wbRow_[wbCurSlot_][wbCnt_[wbCurSlot_]] = startRow + static_cast<int64_t>(got);
            wbSlot_[wbCurSlot_][wbCnt_[wbCurSlot_]] = slot1;
            wbCnt_[wbCurSlot_] += 1U;
        }
        ++got;
    }
    return got;
#endif
    const int32_t keyOffset0 = GetkeyOffset(token0Idx, runInfo, constInfo);
    const int32_t keyOffset1 = GetkeyOffset(token1Idx, runInfo, constInfo);
    if (unlikely(keyOffset0 == ASU_ENC_NULL && keyOffset1 == ASU_ENC_NULL)) {
        return 0;
    }
    const bool hit0 = (keyOffset0 >= 0);
    const bool hit1 = (keyOffset1 >= 0);

    if (likely(keyOffset0 != ASU_ENC_NULL && keyOffset1 != ASU_ENC_NULL && (hit0 == hit1))) {
        const int32_t off0 = hit0 ? keyOffset0 : AsuDecMiss(keyOffset0);
        const int32_t off1 = hit1 ? keyOffset1 : AsuDecMiss(keyOffset1);
        const int32_t diff = (off0 < off1) ? (off1 - off0) : (off0 - off1);
        // ★ 合批必须同时有**上界**，否则是性能毒药（2026-10-31 移植自 A3 的实测结论）。
        //   本段的 blockCount=2 用 srcStride=(diff-1)×行字节 表达两块间隔：
        //     - FUSED / 连续 topk：diff≈1，stride 很小，合批有收益；
        //     - 本算子的 offload_query 是**稀疏 topk**，相邻两项的源位置可差几百行，
        //       stride 达数十万字节 ⇒ MTE2 退化成极慢的 strided 访问。
        //   A3 上实测：去掉上界后 B=1 从 124µs → 320µs、B=8 从 156µs → 2109µs（9 倍），
        //   且 20 发序列呈 293/245/5945/…/2222 的抖动，非冷启动。
        //   故只在「同一 sparse block 内相邻」（diff ≤ kPairCopyMaxDiff）时才合批，
        //   其余一律走下面的逐行连续搬（与 A3 arch22 的 CopyInKv 逐条同构）。
        //   注：s2Idx(off0/off1) 对 hit 是槽号、对 miss 是 host 物理行号，两者都可能稀疏跳变，
        //   因此上界对两条通路都必需。
        constexpr int32_t kPairCopyMaxDiff = 2;
        if (diff >= 1 && diff <= kPairCopyMaxDiff) {
            const bool zeroFirst = (off0 < off1);
            const int32_t start     = zeroFirst ? off0 : off1;
            const int32_t dSizeNope = static_cast<int32_t>(constInfo.dSizeNope);
            const int32_t dSizeRope = static_cast<int32_t>(constInfo.dSizeRope);
            const int32_t recDim    = dSizeNope + dSizeRope;
            DataCopyPadExtParams<KVInT> padParams;
            padParams.isPad        = true;
            padParams.leftPadding  = 0;
            padParams.rightPadding = 0;
            padParams.paddingValue = 0;
#if (SFA_KV_DATACOPY_PLAIN == 1)
            DataCopyParams dp;
            dp.blockCount = 2U;
            if (hit0) {
                const int32_t recBytes = recDim * static_cast<int32_t>(sizeof(KV_T));
                dp.blockLen   = static_cast<uint16_t>(recBytes >> 5);
                dp.srcStride  = static_cast<uint16_t>(((diff - 1) * recBytes) >> 5);
                dp.dstStride  = 0U;
                DataCopy(kvInUb[startRow * 576], keyGm[start * recDim], dp);
            } else {
                const int32_t srcStart  = start;
                const int32_t kvBytes   = dSizeNope * static_cast<int32_t>(sizeof(KV_T));
                const int32_t ropeBytes = dSizeRope * static_cast<int32_t>(sizeof(KV_T));
                dp.blockLen   = static_cast<uint16_t>(kvBytes >> 5);
                dp.srcStride  = static_cast<uint16_t>(((diff - 1) * kvBytes) >> 5);
                dp.dstStride  = static_cast<uint16_t>(ropeBytes >> 5);
                DataCopy(kvInUb[startRow * 576], asuSrcKeyGm_[srcStart * dSizeNope], dp);
                dp.blockLen   = static_cast<uint16_t>(ropeBytes >> 5);
                dp.srcStride  = static_cast<uint16_t>(((diff - 1) * ropeBytes) >> 5);
                dp.dstStride  = static_cast<uint16_t>(kvBytes >> 5);
                DataCopy(kvInUb[startRow * 576 + constInfo.dSizeNope],
                         asuSrcRopeGm_[srcStart * dSizeRope], dp);
            }
#else
            DataCopyExtParams intriParams;
            intriParams.blockCount = 2U;
            if (hit0) {
                const int32_t recBytes = recDim * static_cast<int32_t>(sizeof(KV_T));
                intriParams.blockLen  = static_cast<uint32_t>(recBytes);
                intriParams.srcStride = static_cast<uint32_t>((diff - 1) * recBytes);
                intriParams.dstStride = 0;
                DataCopyPad(kvInUb[startRow * 576], keyGm[start * recDim], intriParams, padParams);
            } else {
                const int32_t srcStart  = start;
                const int32_t kvBytes   = dSizeNope * static_cast<int32_t>(sizeof(KV_T));
                const int32_t ropeBytes = dSizeRope * static_cast<int32_t>(sizeof(KV_T));
                intriParams.blockLen  = static_cast<uint32_t>(kvBytes);
                intriParams.srcStride = (diff - 1) * kvBytes;
                intriParams.dstStride = ropeBytes / 32;
                DataCopyPad(kvInUb[startRow * 576], asuSrcKeyGm_[srcStart * dSizeNope],
                            intriParams, padParams);
                intriParams.blockLen  = static_cast<uint32_t>(ropeBytes);
                intriParams.srcStride = (diff - 1) * ropeBytes;
                intriParams.dstStride = kvBytes / 32;
                DataCopyPad(kvInUb[startRow * 576 + constInfo.dSizeNope],
                            asuSrcRopeGm_[srcStart * dSizeRope], intriParams, padParams);
            }
#endif
            if (!hit0) {
                const int32_t missSlotRow0 = zeroFirst ? slot0 : slot1;
                const int32_t missSlotRow1 = zeroFirst ? slot1 : slot0;
                const uint32_t ws = wbCurSlot_;
                if (missSlotRow0 >= 0 && static_cast<int64_t>(missSlotRow0) < asuHitSegLen_ &&
                    wbCnt_[ws] < static_cast<uint32_t>(KVNZ_GATHER_ROWS)) {
                    wbRow_[ws][wbCnt_[ws]] = startRow; wbSlot_[ws][wbCnt_[ws]] = missSlotRow0; wbCnt_[ws] += 1U;
                }
                if (missSlotRow1 >= 0 && static_cast<int64_t>(missSlotRow1) < asuHitSegLen_ &&
                    wbCnt_[ws] < static_cast<uint32_t>(KVNZ_GATHER_ROWS)) {
                    wbRow_[ws][wbCnt_[ws]] = startRow + 1; wbSlot_[ws][wbCnt_[ws]] = missSlotRow1; wbCnt_[ws] += 1U;
                }
            }
            return 2U;
        }
    }

    if (unlikely(keyOffset0 == ASU_ENC_NULL || keyOffset1 == ASU_ENC_NULL)) {
        const bool valid0 = (keyOffset0 != ASU_ENC_NULL);
        CopyInSingleKv(kvInUb, startRow, valid0 ? keyOffset0 : keyOffset1, constInfo);
        const int32_t sl = valid0 ? slot0 : slot1;
        const uint32_t ws = wbCurSlot_;
        if (sl >= 0 && static_cast<int64_t>(sl) < asuHitSegLen_ &&
            wbCnt_[ws] < static_cast<uint32_t>(KVNZ_GATHER_ROWS)) {
            wbRow_[ws][wbCnt_[ws]] = startRow; wbSlot_[ws][wbCnt_[ws]] = sl; wbCnt_[ws] += 1U;
        }
        return 1U;
    }

    CopyInSingleKv(kvInUb, startRow, keyOffset0, constInfo);
    CopyInSingleKv(kvInUb, startRow + 1, keyOffset1, constInfo);

    {
        const uint32_t ws = wbCurSlot_;
        if (wbCnt_[ws] < static_cast<uint32_t>(KVNZ_GATHER_ROWS)) {
            wbRow_[ws][wbCnt_[ws]] = startRow; wbSlot_[ws][wbCnt_[ws]] = slot0; wbCnt_[ws] += 1U;
        }
        if (wbCnt_[ws] < static_cast<uint32_t>(KVNZ_GATHER_ROWS)) {
            wbRow_[ws][wbCnt_[ws]] = startRow + 1; wbSlot_[ws][wbCnt_[ws]] = slot1; wbCnt_[ws] += 1U;
        }
    }
    return static_cast<uint32_t>((keyOffset0 != ASU_ENC_NULL) + (keyOffset1 != ASU_ENC_NULL));
}

static constexpr MicroAPI::CastTrait castTraitFp8_1 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                       MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

static constexpr MicroAPI::CastTrait castTraitFp8_2 = {MicroAPI::RegLayout::ONE, MicroAPI::SatMode::UNKNOWN,
                                                       MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

static constexpr MicroAPI::CastTrait castTraitFp8_3 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                       MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

static constexpr MicroAPI::CastTrait castTraitFp8_4 = {MicroAPI::RegLayout::ONE, MicroAPI::SatMode::NO_SAT,
                                                       MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
template <typename Q_T, typename KV_T>
__simd_vf__ void CastScaleImpl(__ubuf__ float* ubDstAddr, __ubuf__ int8_t* ubSrcAddr, uint32_t dealRowCount)
{
    MicroAPI::RegTensor<fp8_e8m0_t> vScale0;
    MicroAPI::RegTensor<fp8_e8m0_t> vScale1;
    MicroAPI::RegTensor<bfloat16_t> vScalebf16Res0;
    MicroAPI::RegTensor<bfloat16_t> vScalebf16Res1;
    MicroAPI::RegTensor<float> vScalefp32Res0;
    MicroAPI::RegTensor<float> vScalefp32Res1;
    __ubuf__ int8_t* ubScaleSrcAddrTemp = ubSrcAddr;
    __ubuf__ float* ubDstAddrTmp = ubDstAddr;
    MicroAPI::MaskReg bf16TypeMaskAll = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg fp32MaskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    for (uint16_t i = 0; i < static_cast<uint16_t>(dealRowCount); i++) {

        MicroAPI::LoadAlign<int8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_UNPACK4_B8>(
            (MicroAPI::RegTensor<int8_t>&)vScale0, ubScaleSrcAddrTemp, 640);

        MicroAPI::Cast<bfloat16_t, fp8_e8m0_t, castTraitFp8_1>(vScalebf16Res0, vScale0, bf16TypeMaskAll);
        MicroAPI::Cast<float, bfloat16_t, castTraitFp8_1>(vScalefp32Res0, vScalebf16Res0, fp32MaskAll);

        MicroAPI::StoreAlign<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ubDstAddrTmp, vScalefp32Res0, 64, bf16TypeMaskAll);
    }
}

template <typename KT>
__simd_vf__ inline void KvNd2NzVf(__ubuf__ KT* nzUb, __ubuf__ KT* srcUb, uint32_t rows)
{
    constexpr uint32_t kRec       = 576U;
    constexpr uint32_t kWide      = 128U;
    constexpr uint32_t kWide0Block= kWide / 16U;
    constexpr uint32_t kTail      = 64U;
    constexpr uint32_t kChunkElm  = 16U * 16U;
    RegTensor<KT> vreg;
    MaskReg pregAll  = MicroAPI::CreateMask<KT, MicroAPI::MaskPattern::ALL>();
    MaskReg pregTail = MicroAPI::CreateMask<KT, MicroAPI::MaskPattern::ALL>();
    {
        uint32_t cntTail = kTail;
        pregTail = MicroAPI::UpdateMask<uint16_t>(cntTail);
    }
    for (uint32_t j = 0U; j < 4U; ++j) {
        for (uint32_t n = 0U; n < rows; ++n) {
            MicroAPI::LoadAlign<KT, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                vreg, srcUb + n * kRec + j * kWide, 1U, pregAll);
            MicroAPI::StoreAlign<KT, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
                nzUb + (j * kWide0Block) * kChunkElm + n * 16U, vreg, 16U, pregAll);
        }
    }
    for (uint32_t n = 0U; n < rows; ++n) {
        MicroAPI::LoadAlign<KT, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
            vreg, srcUb + n * kRec + 4U * kWide, 1U, pregTail);
        MicroAPI::StoreAlign<KT, MicroAPI::DataCopyMode::DATA_BLOCK_COPY>(
            nzUb + 32U * kChunkElm + n * 16U, vreg, 16U, pregTail);
    }
}

static_assert(KVNZ_VF_RING_ROWS == 16U, "KvNd2NzVf 的 kChunkElm 字面量必须等于 KVNZ_VF_RING_ROWS");

#if KVQ_ENABLE
static constexpr MicroAPI::CastTrait kvqTrWiden = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                   MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr MicroAPI::CastTrait kvqTrNarrow = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
// int8 反量化必须两步 int8→half→fp32：MicroAPI 没有 int8→fp32 单步通路，
// 基线 sfa_offload_c8 同样是两步（c8_service_vector_mla.h:462-467 / traits :407-412）。
static constexpr MicroAPI::CastTrait kvqTrInt8ToHalf = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                        MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr MicroAPI::CastTrait kvqTrHalfToF32 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                       MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

// 反量化输出类型恒等于 Q_T：BMM1/BMM2 两个操作数都写死 Q_T（cube_mla.h:309/411/472），
// UB/L1 侧也按 GetTensor<Q_T>() 取。行内 rope 段同理，按 Q_T 原样搬运、不做 cast。
template <typename Q_T, typename KV_T>
__simd_vf__ inline void KvQuantDequantNzVf(__ubuf__ Q_T *nzUb, __ubuf__ uint8_t *srcUb, uint32_t rows)
{
    using namespace MicroAPI;
    constexpr uint32_t kInRow    = KVQ_IN_ROW_BYTES;
    constexpr uint32_t kGroup    = KVQ_GROUP_ELM;
    constexpr uint32_t kScaleOff = KVQ_SCALE_OFF;
    constexpr uint32_t kChunkElm = 16U * 16U;
    MaskReg mF32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg mH   = CreateMask<Q_T, MaskPattern::ALL>();
    MaskReg mH64;
    {
        uint32_t cntH64 = 64U;
        mH64 = UpdateMask<uint16_t>(cntH64);
    }
    for (uint32_t n = 0U; n < rows; ++n) {
        __ubuf__ uint8_t *row = srcUb + n * kInRow;
        for (uint32_t j = 0U; j < (KVQ_NOPE_BYTES / kGroup); ++j) {
            RegTensor<KV_T> v0;
            RegTensor<KV_T> v1;
            RegTensor<float> f0;
            RegTensor<float> f1;
            RegTensor<float> vs;
            RegTensor<Q_T> h0;
            RegTensor<Q_T> h1;
            RegTensor<Q_T> pk0;
            RegTensor<Q_T> pk1;
            __ubuf__ int8_t *p0 = (__ubuf__ int8_t *)(row + j * kGroup);
            __ubuf__ int8_t *p1 = p0 + 64;
            LoadAlign<int8_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_UNPACK4_B8>(
                (RegTensor<int8_t> &)v0, p0, 64);
            LoadAlign<int8_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_UNPACK4_B8>(
                (RegTensor<int8_t> &)v1, p1, 64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(vs, (__ubuf__ float *)(row + kScaleOff + 4U * j));
            if constexpr (IsSameType<KV_T, int8_t>::value) {
                RegTensor<half> t0;
                RegTensor<half> t1;
                Cast<half, int8_t, kvqTrInt8ToHalf>(t0, (RegTensor<int8_t> &)v0, mH);
                Cast<half, int8_t, kvqTrInt8ToHalf>(t1, (RegTensor<int8_t> &)v1, mH);
                Cast<float, half, kvqTrHalfToF32>(f0, t0, mF32);
                Cast<float, half, kvqTrHalfToF32>(f1, t1, mF32);
            } else {
                // fp8 路径与改造前逐字一致：这一支的指令序列不允许变动，否则逐字节回归失效
                Cast<float, fp8_e4m3fn_t, kvqTrWiden>(f0, v0, mF32);
                Cast<float, fp8_e4m3fn_t, kvqTrWiden>(f1, v1, mF32);
            }
            Mul<float, MaskMergeMode::ZEROING>(f0, f0, vs, mF32);
            Mul<float, MaskMergeMode::ZEROING>(f1, f1, vs, mF32);
            Cast<Q_T, float, kvqTrNarrow>(h0, f0, mF32);
            Cast<Q_T, float, kvqTrNarrow>(h1, f1, mF32);
            DeInterleave(pk0, pk1, h0, h1);
            StoreAlign<Q_T, DataCopyMode::DATA_BLOCK_COPY>(
                nzUb + (j * 8U) * kChunkElm + n * 16U, pk0, 16U, mH);
        }
        RegTensor<Q_T> vr;
        LoadAlign<Q_T, DataCopyMode::DATA_BLOCK_COPY>(vr, (__ubuf__ Q_T *)(row + KVQ_NOPE_BYTES), 1U, mH64);
        StoreAlign<Q_T, DataCopyMode::DATA_BLOCK_COPY>(
            nzUb + (KVQ_NOPE_BYTES / 16U) * kChunkElm + n * 16U, vr, 16U, mH64);
    }
}
static_assert(KVQ_IN_ROW_BYTES * KVNZ_VF_RING_ROWS == 10U * 1024U + 512U, "16 行 combine = 10,752B");

template <typename Q_T, typename KV_T>
__simd_vf__ inline void KvQuantDequantNdVf(__ubuf__ Q_T *dstUb, __ubuf__ uint8_t *srcUb, uint32_t rows)
{
    using namespace MicroAPI;
    constexpr uint32_t kInRow    = KVQ_IN_ROW_BYTES;
    constexpr uint32_t kGroup    = KVQ_GROUP_ELM;
    constexpr uint32_t kScaleOff = KVQ_SCALE_OFF;
    constexpr uint32_t kOutRow   = KVQ_REC_ELM;
    MaskReg mF32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg mH   = CreateMask<Q_T, MaskPattern::ALL>();
    MaskReg mH64;
    {
        uint32_t cntH64 = 64U;
        mH64 = UpdateMask<uint16_t>(cntH64);
    }
    for (uint32_t n = 0U; n < rows; ++n) {
        __ubuf__ uint8_t *row = srcUb + n * kInRow;
        for (uint32_t j = 0U; j < (KVQ_NOPE_BYTES / kGroup); ++j) {
            RegTensor<KV_T> v0;
            RegTensor<KV_T> v1;
            RegTensor<float> f0;
            RegTensor<float> f1;
            RegTensor<float> vs;
            RegTensor<Q_T> h0;
            RegTensor<Q_T> h1;
            RegTensor<Q_T> pk0;
            RegTensor<Q_T> pk1;
            __ubuf__ int8_t *p0 = (__ubuf__ int8_t *)(row + j * kGroup);
            __ubuf__ int8_t *p1 = p0 + 64;
            LoadAlign<int8_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_UNPACK4_B8>(
                (RegTensor<int8_t> &)v0, p0, 64);
            LoadAlign<int8_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_UNPACK4_B8>(
                (RegTensor<int8_t> &)v1, p1, 64);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(vs, (__ubuf__ float *)(row + kScaleOff + 4U * j));
            if constexpr (IsSameType<KV_T, int8_t>::value) {
                RegTensor<half> t0;
                RegTensor<half> t1;
                Cast<half, int8_t, kvqTrInt8ToHalf>(t0, (RegTensor<int8_t> &)v0, mH);
                Cast<half, int8_t, kvqTrInt8ToHalf>(t1, (RegTensor<int8_t> &)v1, mH);
                Cast<float, half, kvqTrHalfToF32>(f0, t0, mF32);
                Cast<float, half, kvqTrHalfToF32>(f1, t1, mF32);
            } else {
                // fp8 路径：与改造前逐字一致
                Cast<float, fp8_e4m3fn_t, kvqTrWiden>(f0, v0, mF32);
                Cast<float, fp8_e4m3fn_t, kvqTrWiden>(f1, v1, mF32);
            }
            Mul<float, MaskMergeMode::ZEROING>(f0, f0, vs, mF32);
            Mul<float, MaskMergeMode::ZEROING>(f1, f1, vs, mF32);
            Cast<Q_T, float, kvqTrNarrow>(h0, f0, mF32);
            Cast<Q_T, float, kvqTrNarrow>(h1, f1, mF32);
            DeInterleave(pk0, pk1, h0, h1);
            StoreAlign<Q_T, StoreDist::DIST_NORM_B16>(dstUb + n * kOutRow + j * kGroup, pk0, mH);
        }
        RegTensor<Q_T> vr;
        LoadAlign<Q_T, DataCopyMode::DATA_BLOCK_COPY>(vr, (__ubuf__ Q_T *)(row + KVQ_NOPE_BYTES), 1U, mH64);
        StoreAlign<Q_T, StoreDist::DIST_NORM_B16>(dstUb + n * kOutRow + KVQ_NOPE_BYTES, vr, mH64);
    }
}

#if KVQ_SELFTEST
__aicore__ inline void KvqFillPattern(LocalTensor<uint8_t> ub, uint32_t rows)
{
    constexpr uint32_t kInRow = KVQ_IN_ROW_BYTES;
    LocalTensor<half> hUb = ub.ReinterpretCast<half>();
    LocalTensor<float> fUb = ub.ReinterpretCast<float>();
    constexpr float kScales[4] = {0.5f, 1.0f, 2.0f, 4.0f};
    for (uint32_t n = 0U; n < rows; ++n) {
        const uint32_t base = n * kInRow;
        for (uint32_t k = 0U; k < KVQ_NOPE_BYTES; ++k) {
            ub.SetValue(base + k, static_cast<uint8_t>(((n * 7U + k) % 126U) + 1U));
        }
        for (uint32_t r = 0U; r < 64U; ++r) {
            hUb.SetValue((base + KVQ_NOPE_BYTES) / 2U + r, static_cast<half>(1000.0f + static_cast<float>(n)));
        }
        for (uint32_t j = 0U; j < 4U; ++j) {
            fUb.SetValue((base + KVQ_SCALE_OFF) / 4U + j, kScales[j]);
        }
        for (uint32_t p = 0U; p < 16U; ++p) {
            ub.SetValue(base + KVQ_SCALE_OFF + KVQ_SCALE_BYTES + p, static_cast<uint8_t>(0));
        }
    }
}
#endif
#endif

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::KvRowToNz(
    LocalTensor<Q_T> &nzUb, LocalTensor<KVInT> &srcUb, uint32_t rows)
{
#if KVQ_ENABLE
    KvQuantDequantNzVf<Q_T, KVInT>((__ubuf__ Q_T *)nzUb.GetPhyAddr(),
                                   (__ubuf__ uint8_t *)srcUb.GetPhyAddr(), rows);
#else
    KvNd2NzVf<Q_T>((__ubuf__ Q_T *)nzUb.GetPhyAddr(), (__ubuf__ Q_T *)srcUb.GetPhyAddr(), rows);
#endif
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::WriteKvUb2L1Nz(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1, LocalTensor<KVInT> kvOutUb,
    int64_t dealRow, int64_t s2StartIdx, const RunInfo &runInfo, ConstInfo &constInfo)
{
    constexpr uint32_t kElmPer32B = 32U / sizeof(Q_T);
    constexpr uint32_t kRecElm    = 576U;
    const uint32_t an = ((static_cast<uint32_t>(runInfo.s2RealSize) + 15U) >> 4U) << 4U;
    LocalTensor<Q_T> l1Dst = outputL1.template GetTensor<Q_T>();
    const uint32_t dstElm = static_cast<uint32_t>(s2StartIdx) * kElmPer32B;

    const uint32_t slot = kvzRingIdx_ & (KVNZ_RING_DEPTH - 1U);
    WaitFlag<HardEvent::MTE3_V>(kvNzRingMte3ToV[slot]);
    LocalTensor<Q_T> nzUb = this->stage0OutBuf[KVNZ_GATHER_DEPTH + slot].template Get<Q_T>();
#if (KVNZ_FILL_CHUNK == 1)
    for (uint32_t c = 0U; c < KVNZ_CHUNK_NUM; ++c) {
        Duplicate(nzUb[c * (KVNZ_CHUNK_BYTES / sizeof(Q_T))], static_cast<Q_T>(c + 1U),
                  static_cast<int32_t>(KVNZ_CHUNK_BYTES / sizeof(Q_T)));
    }
    SetFlag<HardEvent::V_MTE3>(kvNzVToMte3);
    WaitFlag<HardEvent::V_MTE3>(kvNzVToMte3);
#elif (KVNZ_FILL_ONE == 1)
    Duplicate(nzUb, static_cast<Q_T>(1), static_cast<int32_t>(16U * 576U));
    SetFlag<HardEvent::V_MTE3>(kvNzVToMte3);
    WaitFlag<HardEvent::V_MTE3>(kvNzVToMte3);
#elif (KVNZ_FILL_BAND == 1)
    Duplicate(nzUb, static_cast<Q_T>(fillBandSeq_ + 1U), static_cast<int32_t>(16U * 576U));
    SetFlag<HardEvent::V_MTE3>(kvNzVToMte3);
    WaitFlag<HardEvent::V_MTE3>(kvNzVToMte3);
    ++fillBandSeq_;
#elif (KVNZ_VF_ROWTAG == 1)
    for (int64_t r = 0; r < dealRow; ++r) {
        Duplicate(kvOutUb[r * 576], static_cast<Q_T>(s2StartIdx + r + 1),
                  static_cast<int32_t>(576));
    }
    PipeBarrier<PIPE_V>();
#if KVQ_ENABLE
    KvRowToNz(nzUb, kvOutUb, static_cast<uint32_t>(dealRow));
#else
    KvNd2NzVf<Q_T>((__ubuf__ Q_T *)nzUb.GetPhyAddr(), (__ubuf__ Q_T *)kvOutUb.GetPhyAddr(),
                   static_cast<uint32_t>(dealRow));
#endif
    SetFlag<HardEvent::V_MTE3>(kvNzVToMte3);
    WaitFlag<HardEvent::V_MTE3>(kvNzVToMte3);
#else
#if KVQ_ENABLE
    KvRowToNz(nzUb, kvOutUb, static_cast<uint32_t>(dealRow));
#else
    KvNd2NzVf<Q_T>((__ubuf__ Q_T *)nzUb.GetPhyAddr(), (__ubuf__ Q_T *)kvOutUb.GetPhyAddr(),
                   static_cast<uint32_t>(dealRow));
#endif
    SetFlag<HardEvent::V_MTE3>(kvNzVToMte3);
    WaitFlag<HardEvent::V_MTE3>(kvNzVToMte3);
#endif

    LocalTensor<Q_T> l1Tscm = LocalTensor<Q_T>(
        TPosition::TSCM,
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(l1Dst.GetPhyAddr()) +
                              static_cast<uintptr_t>(dstElm) * sizeof(Q_T)),
        static_cast<uint32_t>(KVNZ_CHUNK_NUM * 16U * an));
#if (KVNZ_COPY_MODE == 3)
    asc_copy_ub2l1(reinterpret_cast<__cbuf__ void *>(l1Tscm.GetPhyAddr()),
                   reinterpret_cast<__ubuf__ void *>(nzUb.GetPhyAddr()),
                   static_cast<uint16_t>(KVNZ_CHUNK_NUM), static_cast<uint16_t>(dealRow),
                   static_cast<uint16_t>(KVNZ_RING_ROWS - dealRow), static_cast<uint16_t>(an - dealRow));
#elif (KVNZ_COPY_MODE == 2)
    constexpr uint32_t kChunkElmRow = KVNZ_CHUNK_BYTES / sizeof(Q_T);
    for (uint32_t r = 0U; r < static_cast<uint32_t>(dealRow); ++r) {
        for (uint32_t c = 0U; c < KVNZ_CHUNK_NUM; ++c) {
            LocalTensor<Q_T> dstRC = LocalTensor<Q_T>(
                TPosition::TSCM,
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(l1Dst.GetPhyAddr()) +
                                      ((static_cast<uintptr_t>(dstElm) +
                                        static_cast<uintptr_t>(c) * static_cast<uintptr_t>(an) * 16U +
                                        static_cast<uintptr_t>(r) * 16U) * sizeof(Q_T))),
                static_cast<uint32_t>(16U));
            DataCopyParams prc;
            prc.blockCount = 1U;
            prc.blockLen   = 1U;
            prc.srcStride  = 0U;
            prc.dstStride  = 0U;
            DataCopy(dstRC, nzUb[c * kChunkElmRow + r * 16U], prc);
        }
    }
#elif (KVNZ_COPY_MODE == 1)
    constexpr uint32_t kChunkElm = KVNZ_CHUNK_BYTES / sizeof(Q_T);
    for (uint32_t c = 0U; c < KVNZ_CHUNK_NUM; ++c) {
        LocalTensor<Q_T> dstC = LocalTensor<Q_T>(
            TPosition::TSCM,
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(l1Dst.GetPhyAddr()) +
                                  (static_cast<uintptr_t>(dstElm) +
                                   static_cast<uintptr_t>(c) * static_cast<uintptr_t>(an) * 16U) * sizeof(Q_T)),
            static_cast<uint32_t>(16U * an));
        DataCopyParams pc;
        pc.blockCount = static_cast<uint16_t>(dealRow);
        pc.blockLen   = 1U;
        pc.srcStride  = 0U;
        pc.dstStride  = 0U;
        DataCopy(dstC, nzUb[c * kChunkElm], pc);
    }
#else
    DataCopyParams nzParams;
    nzParams.blockCount = static_cast<uint16_t>(KVNZ_CHUNK_NUM);
    nzParams.blockLen   = static_cast<uint16_t>(dealRow);
    nzParams.srcStride  = 0U;
    nzParams.dstStride  = static_cast<uint16_t>(an - dealRow);
    DataCopy(l1Tscm, nzUb, nzParams);
#endif
    SetFlag<HardEvent::MTE3_V>(kvNzRingMte3ToV[slot]);
    ++kvzRingIdx_;
#if (KVNZ_DUMP == 1)
    if (GetBlockIdx() == 0 && GetSubBlockIdx() == 0) {
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<uint16_t> g;
        g.SetGlobalBuffer((__gm__ uint16_t *)attentionOutGm.GetPhyAddr(), 16U + 9216U * 2U);
#if (KVQ_ENABLE == 1) && (KVQ_SELFTEST == 1)
        LocalTensor<uint8_t> srcB = kvOutUb.template ReinterpretCast<uint8_t>();
        KvqFillPattern(srcB, KVNZ_GATHER_ROWS);
        PipeBarrier<PIPE_ALL>();
        KvQuantDequantNzVf<Q_T, KVInT>((__ubuf__ Q_T *)nzUb.GetPhyAddr(),
                                       (__ubuf__ uint8_t *)srcB.GetPhyAddr(),
                                       KVNZ_GATHER_ROWS);
        PipeBarrier<PIPE_ALL>();
        DataCopy(g[16], srcB.template ReinterpretCast<uint16_t>(), 5376U);
#else
        DataCopy(g[16], kvOutUb.template ReinterpretCast<uint16_t>(), 9216U);
#endif
        DataCopy(g[16U + 9216U], nzUb.template ReinterpretCast<uint16_t>(), 9216U);
        PipeBarrier<PIPE_ALL>();
    }
#endif
#if (KVNZ_SELFCHK == 1)
    kvzAn_          = an;
    kvzL1Addr_      = reinterpret_cast<uintptr_t>(l1Dst.GetPhyAddr());
    kvzLastS2Start_ = static_cast<uint32_t>(s2StartIdx);
    kvzLastDealRow_ = static_cast<uint32_t>(dealRow);
    ++kvzCallCnt_;
    kvzRowSum_ += static_cast<uint32_t>(dealRow);
#endif
    (void)constInfo;
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::A2DiagDump()
{
#if (SFA_A2_DIAG == 1)
    if (GetBlockIdx() != 0 || GetSubBlockIdx() != 0) {
        return;
    }
    PipeBarrier<PIPE_ALL>();
    LocalTensor<OUTPUT_T> dbg = this->stage2OutBuf.template Get<OUTPUT_T>();
    dbg.SetValue(0, static_cast<OUTPUT_T>(dbgGMax_));
    dbg.SetValue(1, static_cast<OUTPUT_T>(static_cast<float>(dbgNOver_)));
    dbg.SetValue(2, static_cast<OUTPUT_T>(dbgLMin_));
    dbg.SetValue(3, static_cast<OUTPUT_T>(dbgLMax_));
    dbg.SetValue(4, static_cast<OUTPUT_T>(static_cast<float>(dbgBlk_)));
    dbg.SetValue(5, static_cast<OUTPUT_T>(static_cast<float>(dbgM_)));
    for (int32_t k = 6; k < 16; ++k) {
        dbg.SetValue(k, static_cast<OUTPUT_T>(0));
    }
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<OUTPUT_T> g;
    g.SetGlobalBuffer((__gm__ OUTPUT_T *)this->attentionOutGm.GetPhyAddr(), 16);
    DataCopy(g, dbg, 16);
    PipeBarrier<PIPE_ALL>();
#endif
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::KvNzSelfCheck()
{
#if (KVNZ_SELFCHK == 1)
    if (GetBlockIdx() != 0 || GetSubBlockIdx() != 0) {
        return;
    }
    if (kvzLastDealRow_ == 0U) {
        return;
    }
    constexpr uint32_t kChunkElm = KVNZ_CHUNK_BYTES / sizeof(Q_T);
    const uint32_t rows = kvzLastDealRow_;
    const uint32_t an   = kvzAn_;
    const uint32_t t0   = kvzLastS2Start_;
    PipeBarrier<PIPE_ALL>();
    LocalTensor<Q_T> nd = this->stage0OutBuf[0].template Get<Q_T>();
    LocalTensor<Q_T> nz = this->stage0OutBuf[KVNZ_GATHER_DEPTH].template Get<Q_T>();

    uint32_t nzZero = 0U;
    for (uint32_t r = 0U; r < rows; ++r) {
        for (uint32_t c = 0U; c < KVNZ_CHUNK_NUM; ++c) {
            const int32_t base = static_cast<int32_t>(c * kChunkElm + r * 16U);
            bool allZero = true;
            for (uint32_t e = 0U; e < 16U; ++e) {
                if (nz.GetValue(base + static_cast<int32_t>(e)) != static_cast<Q_T>(0)) {
                    allZero = false;
                    break;
                }
            }
            if (allZero) { ++nzZero; }
        }
    }

    constexpr uint32_t kChkChunkNum = 36U;
    uint32_t matched  = 0U;
    uint32_t total    = 0U;
    uint32_t firstC   = 0xFFFFU;
    uint32_t firstR   = 0xFFFFU;
    uint32_t l1v0     = 0U;
    uint32_t nzv0     = 0U;
    uint32_t firstL1v = 0U;
    uint32_t firstNzv = 0U;
    for (uint32_t c = 0U; c < kChkChunkNum; ++c) {
        LocalTensor<Q_T> l1c = LocalTensor<Q_T>(TPosition::TSCM,
            static_cast<uint32_t>(kvzL1Addr_ + (static_cast<uintptr_t>(t0) +
                                                static_cast<uintptr_t>(c) * an) * 32U),
            static_cast<uint32_t>(rows * 16U));
        DataCopy(nd, l1c, static_cast<uint32_t>(rows * 16U));
        SetFlag<HardEvent::MTE2_V>(mte2ToMte3[1]);
        WaitFlag<HardEvent::MTE2_V>(mte2ToMte3[1]);
        for (uint32_t r = 0U; r < rows; ++r) {
            bool rowEq = true;
            for (uint32_t e = 0U; e < 16U; ++e) {
                const uint32_t nv = static_cast<uint32_t>(
                    static_cast<uint16_t>(nz.GetValue(static_cast<int32_t>(c * kChunkElm + r * 16U + e))));
                const uint32_t lv = static_cast<uint32_t>(
                    static_cast<uint16_t>(nd.GetValue(static_cast<int32_t>(r * 16U + e))));
                ++total;
                if (nv == lv) {
                    ++matched;
                } else {
                    rowEq = false;
                    if (firstC == 0xFFFFU && firstR == 0xFFFFU) {
                        firstC = c;
                        firstR = r;
                        firstL1v = lv;
                        firstNzv = nv;
                    }
                }
            }
            (void)rowEq;
        }
        if (c == 0U && rows > 0U) {
            l1v0 = static_cast<uint32_t>(static_cast<uint16_t>(nd.GetValue(0)));
            nzv0 = static_cast<uint32_t>(static_cast<uint16_t>(nz.GetValue(0)));
        }
    }

    LocalTensor<OUTPUT_T> stg = this->stage0OutBuf[0].template Get<OUTPUT_T>();
    PipeBarrier<PIPE_ALL>();
    stg.SetValue(0, static_cast<OUTPUT_T>(matched));
    stg.SetValue(1, static_cast<OUTPUT_T>(total));
    stg.SetValue(2, static_cast<OUTPUT_T>(firstC));
    stg.SetValue(3, static_cast<OUTPUT_T>(firstR));
    stg.SetValue(4, static_cast<OUTPUT_T>(rows));
    stg.SetValue(5, static_cast<OUTPUT_T>(an));
    stg.SetValue(6, static_cast<OUTPUT_T>(t0));
    stg.SetValue(7, static_cast<OUTPUT_T>(nzZero));
    stg.SetValue(8, static_cast<OUTPUT_T>(firstL1v));
    stg.SetValue(9, static_cast<OUTPUT_T>(firstNzv));
    stg.SetValue(10, static_cast<OUTPUT_T>(l1v0));
    stg.SetValue(11, static_cast<OUTPUT_T>(nzv0));
    stg.SetValue(12, static_cast<OUTPUT_T>(kvzCallCnt_));
    stg.SetValue(13, static_cast<OUTPUT_T>(kvzRowSum_));
    stg.SetValue(14, static_cast<OUTPUT_T>(sparseCalSize));
    stg.SetValue(15, static_cast<OUTPUT_T>(0));
    PipeBarrier<PIPE_ALL>();
    DataCopy(attentionOutGm[0], stg, static_cast<uint32_t>(16U));
    PipeBarrier<PIPE_ALL>();
#endif
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::CalSparseCalSize(const RunInfo &runInfo, ConstInfo &constInfo)
{
    if (constInfo.gSize > 64U) {
        uint32_t aicIdx = constInfo.aivIdx >> 1U;
        (void)aicIdx;
        uint32_t halfSize = CeilDiv(runInfo.s2RealSize, 2);
        if (GetSubBlockIdx() == 0) {
            sparseCalSize = halfSize;
            sparseS2Start = 0;
        } else {
            sparseCalSize = runInfo.s2RealSize - halfSize;
            sparseS2Start = halfSize;
        }
        sparseS2End = sparseS2Start + sparseCalSize;
    } else {
        int64_t s2PerVecLoop = 2LL;
        int64_t vecNum = 2LL;
        int64_t s2Loops = CeilDiv(CeilDiv(runInfo.s2RealSize, vecNum), s2PerVecLoop);
        sparseS2Start = GetSubBlockIdx() == 0 ? 0 : Min(s2Loops * s2PerVecLoop, runInfo.s2RealSize);
        sparseS2End = GetSubBlockIdx() == 0 ? Min(s2Loops * s2PerVecLoop, runInfo.s2RealSize) : runInfo.s2RealSize;
        sparseCalSize = sparseS2End - sparseS2Start;
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::ProcessVec0(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
    const RunInfo &runInfo, ConstInfo &constInfo, int32_t startPos)
{
    blockSize = constInfo.oriBlockSize;
    maxBlockNumPerBatch = constInfo.oriMaxBlockNumPerBatch;

    CalSparseCalSize(runInfo, constInfo);
#if KVQ_ENABLE
    asuTopkBase_ = static_cast<int32_t>(runInfo.s2LoopCount) * static_cast<int32_t>(constInfo.s2BaseSize);
    asuRowBase0_ = static_cast<int32_t>(runInfo.boIdx) * 2048 +
                   static_cast<int32_t>(runInfo.s1oIdx) * static_cast<int32_t>(constInfo.sparseBlockCount) -
                   static_cast<int32_t>(asuRowAnchor_);
#endif
    if (runInfo.taskId >= 3) {
        CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(SFA_KV_L1_RELEASE_FLAG);
    }
    ProcessSparseKv(outputL1, runInfo, constInfo, startPos);
#if SFA_AIV_BARRIER
    if constexpr (IS_SPLIT_G) {
        CrossCoreSetFlag<0, PIPE_MTE3>(15);
        CrossCoreWaitFlag<0, PIPE_MTE3>(15);
    }
#endif
    outputL1.SetCrossCore();
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::ProcessSparseKv(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
    const RunInfo &runInfo, ConstInfo &constInfo, int32_t startPos)
{
    if (sparseCalSize == 0) {
#if (SFA_PHASEC_DIAG_DUMP == 1)
        if ((constInfo.aivIdx == 0U) && (constInfo.subBlockIdx == 0U)) {
            dbgZeroCalls_ += 1;
        }
#endif
        return;
    }

    asuHitSegLen_ = static_cast<int64_t>(maxBlockNumPerBatch) * static_cast<int64_t>(blockSize);
    asuHitSegBase_ = (static_cast<int64_t>(runInfo.boIdx) /
                      static_cast<int64_t>(asu_kv_core::MTP_FACTOR)) * asuHitSegLen_;
    bool meetEnd = false;
    int64_t s2Start = sparseS2Start;
    int64_t s2 = sparseS2Start;
    int32_t token0Idx;
    int32_t token1Idx;
    int32_t slot0 = -1;
    int32_t slot1 = -1;

    uint32_t pingPong = 0;
    while ((s2 < sparseS2End) && !meetEnd) {
        int64_t dealRow = 0;

        int64_t blkStart[KVNZ_GATHER_DEPTH];
        int64_t blkRows[KVNZ_GATHER_DEPTH];
        for (uint32_t gi = 0U; gi < KVNZ_GATHER_DEPTH; ++gi) {
            blkStart[gi] = 0;
            blkRows[gi]  = 0;
        }
        uint32_t gHead     = 0U;
        uint32_t gTail     = 0U;
        uint32_t gInFlight = 0U;
        uint32_t gWarm     = KVNZ_GATHER_DEPTH - 1U;
        bool     gStop     = false;

        for (;;) {
            if (!gStop) {
                const uint32_t g = gTail;
                wbCurSlot_ = g;
                LocalTensor<KVInT> slotUb = this->stage0OutBuf[g].template Get<KVInT>();
                WaitFlag<HardEvent::MTE3_MTE2>(asuWbDoneId_[g]);
                WaitFlag<HardEvent::V_MTE2>(mte3ToMte2[g]);
                const int64_t st = s2Start;
                int64_t dr = 0;
                const int64_t capRows = static_cast<int64_t>(KVNZ_GATHER_ROWS);
                while (dr < capRows && dr < sparseCalSize && s2 < sparseS2End) {
                    GetRealCmpS2Idx(token0Idx, token1Idx, slot0, slot1, s2, runInfo, constInfo);
                    s2 += 2;
                    if (token0Idx == -1 && token1Idx == -1) { meetEnd = true; break; }
                    const uint32_t got = CopyInKvSparse(slotUb, dr, token0Idx, token1Idx,
                                                        slot0, slot1, runInfo, constInfo);
                    dr += got;
                    if (got < 2U) { meetEnd = true; break; }
                }
                SetFlag<HardEvent::MTE2_V>(mte2ToMte3[g]);
                blkStart[g] = st;
                blkRows[g]  = dr;
                s2Start    += dr;
                gTail = (g + 1U) % KVNZ_GATHER_DEPTH;
                gInFlight += 1U;
                if (meetEnd || s2 >= sparseS2End) { gStop = true; gWarm = 0U; }
            }

            if (gWarm > 0U) {
                gWarm -= 1U;
            } else if (gInFlight > 0U) {
                const uint32_t g = gHead;
                WaitFlag<HardEvent::MTE2_V>(mte2ToMte3[g]);
                LocalTensor<KVInT> slotUb = this->stage0OutBuf[g].template Get<KVInT>();
                if (blkRows[g] > 0) {
                    WriteKvUb2L1Nz(outputL1, slotUb, blkRows[g], blkStart[g], runInfo, constInfo);
                }
                for (uint32_t wi = 0U; wi < wbCnt_[g]; ++wi) {
                    AsuWriteBackMiss(slotUb, wbRow_[g][wi], wbSlot_[g][wi], constInfo);
                }
                wbCnt_[g] = 0U;
                SetFlag<HardEvent::MTE3_MTE2>(asuWbDoneId_[g]);
                SetFlag<HardEvent::V_MTE2>(mte3ToMte2[g]);
                gHead = (g + 1U) % KVNZ_GATHER_DEPTH;
                gInFlight -= 1U;
            }

            if (gInFlight == 0U) {
                break;
            }
        }
        pingPong ^= 1;
    }
#if (SFA_PHASEC_DIAG_DUMP == 1)
    if ((constInfo.aivIdx == 0U) && (constInfo.subBlockIdx == 0U)) {
        dbgCalls_ += 1;
        dbgGatherRows_ += (s2 - sparseS2Start);
        dbgWinSize_ += (sparseS2End - sparseS2Start);
        dbgMeet_ += meetEnd ? 1 : 0;
    }
#endif
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::CopyOutKvUb2Gm(
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm, LocalTensor<KVInT> kvOutUb,
    int64_t dealRow, int64_t s2StartIdx, const RunInfo &runInfo, ConstInfo &constInfo)
{
    GlobalTensor<Q_T> v0ResGmTensor = v0ResGm.template GetTensor<Q_T>();
#if KVQ_ENABLE
    LocalTensor<Q_T> stage = this->stage0OutBuf[2].template Get<Q_T>();
    WaitFlag<HardEvent::MTE3_V>(this->kvNzRingMte3ToV[0]);
#if (KVQ_GM_DIAG == 2)
    if (runInfo.boIdx >= 1) {
        Duplicate(stage, static_cast<Q_T>(1.0f), static_cast<int32_t>(dealRow * 576));
    } else {
        KvQuantDequantNdVf<Q_T, KVInT>((__ubuf__ Q_T *)stage.GetPhyAddr(),
                                       (__ubuf__ uint8_t *)kvOutUb.GetPhyAddr(),
                                       static_cast<uint32_t>(dealRow));
    }
#else
    KvQuantDequantNdVf<Q_T, KVInT>((__ubuf__ Q_T *)stage.GetPhyAddr(),
                                   (__ubuf__ uint8_t *)kvOutUb.GetPhyAddr(),
                                   static_cast<uint32_t>(dealRow));
#endif
    SetFlag<HardEvent::V_MTE3>(this->kvNzVToMte3);
    WaitFlag<HardEvent::V_MTE3>(this->kvNzVToMte3);
    DataCopy(v0ResGmTensor[s2StartIdx * 576], stage, dealRow * 576);
    SetFlag<HardEvent::MTE3_V>(this->kvNzRingMte3ToV[0]);
#else
    DataCopy(v0ResGmTensor[s2StartIdx * 576], kvOutUb, dealRow * 576);
#endif
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::CalSparseCalSizeGm(const RunInfo &runInfo,
    ConstInfo &constInfo)
{
    if (constInfo.gSize == 128U) {
        uint32_t aicIdx = constInfo.aivIdx >> 1U;
        uint32_t v0S2SizeFirstCore = CeilDiv(runInfo.s2RealSize, 2);
        uint32_t v0S2SizeSecondCore = runInfo.s2RealSize - v0S2SizeFirstCore;
        if (aicIdx % 2U == 0) {
            if (GetSubBlockIdx() == 0) {
                sparseCalSize = CeilDiv(v0S2SizeFirstCore, 2);
                sparseS2Start = 0;
            } else {
                sparseCalSize = v0S2SizeFirstCore - CeilDiv(v0S2SizeFirstCore, 2);
                sparseS2Start = CeilDiv(v0S2SizeFirstCore, 2);
            }
        } else {
            if (GetSubBlockIdx() == 0) {
                sparseCalSize = CeilDiv(v0S2SizeSecondCore, 2);
                sparseS2Start = v0S2SizeFirstCore;
            } else {
                sparseCalSize = v0S2SizeSecondCore - CeilDiv(v0S2SizeSecondCore, 2);
                sparseS2Start = v0S2SizeFirstCore + CeilDiv(v0S2SizeSecondCore, 2);
            }
        }
        sparseS2End = sparseS2Start + sparseCalSize;
    } else {
        int64_t s2PerVecLoop = 2LL;
        int64_t vecNum = 2LL;
        int64_t s2Loops = CeilDiv(CeilDiv(runInfo.s2RealSize, vecNum), s2PerVecLoop);
        sparseS2Start = GetSubBlockIdx() == 0 ? 0 : Min(s2Loops * s2PerVecLoop, runInfo.s2RealSize);
        sparseS2End = GetSubBlockIdx() == 0 ? Min(s2Loops * s2PerVecLoop, runInfo.s2RealSize) : runInfo.s2RealSize;
        sparseCalSize = sparseS2End - sparseS2Start;
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::ProcessVec0Gm(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
    const RunInfo &runInfo, ConstInfo &constInfo, int32_t startPos)
{
    blockSize = constInfo.oriBlockSize;
    maxBlockNumPerBatch = constInfo.oriMaxBlockNumPerBatch;

    CalSparseCalSizeGm(runInfo, constInfo);
#if KVQ_ENABLE
    asuTopkBase_ = static_cast<int32_t>(runInfo.s2LoopCount) * static_cast<int32_t>(constInfo.s2BaseSize);
    asuRowBase0_ = static_cast<int32_t>(runInfo.boIdx) * 2048 +
                   static_cast<int32_t>(runInfo.s1oIdx) * static_cast<int32_t>(constInfo.sparseBlockCount) -
                   static_cast<int32_t>(asuRowAnchor_);
#endif
    ProcessSparseKvGm(outputL1, v0ResGm, runInfo, constInfo, startPos);
    if constexpr (IS_SPLIT_G) {
        CrossCoreSetFlag<0, PIPE_MTE3>(15);
        CrossCoreWaitFlag<0, PIPE_MTE3>(15);
    }
    outputL1.SetCrossCore();
    v0ResGm.SetCrossCore();
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::ProcessSparseKvGm(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
    const RunInfo &runInfo, ConstInfo &constInfo, int32_t startPos)
{
    if (sparseCalSize == 0) {
        return;
    }

    asuHitSegLen_ = static_cast<int64_t>(maxBlockNumPerBatch) * static_cast<int64_t>(blockSize);
    asuHitSegBase_ = (static_cast<int64_t>(runInfo.boIdx) /
                      static_cast<int64_t>(asu_kv_core::MTP_FACTOR)) * asuHitSegLen_;
    bool meetEnd = false;
    int64_t s2Start = sparseS2Start;
    int64_t s2 = sparseS2Start;
    int32_t token0Idx;
    int32_t token1Idx;
    int32_t slot0 = -1;
    int32_t slot1 = -1;

    uint32_t pingPong = 0;
    while ((s2 < sparseS2End) && !meetEnd) {
        int64_t dealRow = 0;

        LocalTensor<KVInT> stage0OutUb = this->stage0OutBuf[pingPong].template Get<KVInT>();
        wbCurSlot_ = pingPong;
        WaitFlag<HardEvent::MTE3_MTE2>(gmMte3ToMte2[pingPong]);
        while (dealRow < Min(16, sparseCalSize) && s2 < sparseS2End) {
            GetRealCmpS2Idx(token0Idx, token1Idx, slot0, slot1, s2, runInfo, constInfo);
            s2 += 2;
            if (token0Idx == -1 && token1Idx == -1) {
                meetEnd = true;
                break;
            }
            const uint32_t got = CopyInKvSparse(stage0OutUb, dealRow, token0Idx, token1Idx,
                                                slot0, slot1, runInfo, constInfo);
            dealRow += got;
            if (got < 2U) {
                meetEnd = true;
                break;
            }
        }
        if (dealRow  == 0) {
            SetFlag<HardEvent::MTE3_MTE2>(gmMte3ToMte2[pingPong]);
            pingPong ^= 1;
            return;
        }
#if KVQ_ENABLE
        SetFlag<HardEvent::MTE2_V>(mte2ToMte3[pingPong]);
        WaitFlag<HardEvent::MTE2_V>(mte2ToMte3[pingPong]);
#else
        SetFlag<HardEvent::MTE2_MTE3>(gmMte2ToMte3[pingPong]);
        WaitFlag<HardEvent::MTE2_MTE3>(gmMte2ToMte3[pingPong]);
#endif

        CopyOutKvUb2Gm(v0ResGm, stage0OutUb, dealRow, s2Start, runInfo, constInfo);
        for (uint32_t wi = 0U; wi < wbCnt_[pingPong]; ++wi) {
            AsuWriteBackMiss(stage0OutUb, wbRow_[pingPong][wi], wbSlot_[pingPong][wi], constInfo);
        }
        wbCnt_[pingPong] = 0U;
        SetFlag<HardEvent::MTE3_MTE2>(gmMte3ToMte2[pingPong]);
        s2Start += dealRow;
        pingPong ^= 1;
    }
}

#if (KVNZ_FILL_P_HALF == 1)
#define KVNZ_DEBUG_FILL_P(unused, pTensor, runInfo) \
    Duplicate(pTensor, static_cast<Q_T>(0.5), \
              static_cast<int32_t>(s2BaseSize * ((runInfo).mRealSize + 15) / 16 * 16))
#else
#define KVNZ_DEBUG_FILL_P(unused, pTensor, runInfo) (void)0
#endif

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::ProcessVec1(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputBuf,
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm1ResBuf, RunInfo &runInfo,
    ConstInfo &constInfo)
{
    bmm1ResBuf.WaitCrossCore();
    LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
    LocalTensor<float> maxUb = this->softmaxMaxBuf[runInfo.multiCoreIdxMod2].template Get<float>();
#if SFA_BMM2_L0C_ACCUM
#else
    LocalTensor<float> expUb = this->softmaxExpBuf[runInfo.taskIdMod2].template Get<T>();
#endif
    int64_t stage1Offset = runInfo.taskIdMod2;
    auto stage1CastTensor = this->stage1OutQue[stage1Offset].template AllocTensor<Q_T>();

    LocalTensor<T> apiTmpBuffer = this->commonTBuf.template Get<T>();
    LocalTensor<T> mmRes = bmm1ResBuf.template GetTensor<T>();
#if SFA_BMM2_L0C_ACCUM
    LocalTensor<T> mRefUb = this->mRefBuf[runInfo.multiCoreIdxMod2].template Get<T>();
#endif

    if (runInfo.s2LoopCount == runInfo.s2LoopStart) {
        if (likely(runInfo.s2RealSize == 128)) {
            ProcessVec1Vf<T, Q_T, false, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::EQ_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize <= 64) {
            ProcessVec1Vf<T, Q_T, false, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_0_AND_LTE_64_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize,
                runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize < 128) {
            ProcessVec1Vf<T, Q_T, false, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_64_AND_LTE_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        }
    } else {
#if SFA_BMM2_L0C_ACCUM
        if (likely(runInfo.s2RealSize == 128)) {
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize,
                FaVectorApi::OriginNRange::EQ_128_SFA, true>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar, mRefUb);
        } else if (runInfo.s2RealSize <= 64) {
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize,
                FaVectorApi::OriginNRange::GT_0_AND_LTE_64_SFA, true>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar, mRefUb);
        } else if (runInfo.s2RealSize < 128) {
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize,
                FaVectorApi::OriginNRange::GT_64_AND_LTE_128_SFA, true>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar, mRefUb);
        }
#else
        if (likely(runInfo.s2RealSize == 128)) {
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::EQ_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize <= 64) {
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_0_AND_LTE_64_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize < 128) {
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_64_AND_LTE_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        }
#endif
    }
#if SFA_BMM2_L0C_ACCUM
    PipeBarrier<PIPE_V>();
    if (runInfo.s2LoopCount == runInfo.s2LoopStart) {
        Muls(mRefUb, maxUb, static_cast<T>(1), static_cast<int32_t>(runInfo.halfMRealSize));
#if (SFA_A2_REF_BIAS_ON == 1)
        Adds(mRefUb, mRefUb, static_cast<T>(SFA_A2_REF_BIAS_VAL), static_cast<int32_t>(runInfo.halfMRealSize));
#endif
    } else {
        Add(sumUb, sumUb, apiTmpBuffer, static_cast<int32_t>(runInfo.halfMRealSize));
    }
    PipeBarrier<PIPE_V>();
#if (SFA_A2_DIAG == 1)
    if (runInfo.s2LoopCount == runInfo.s2LoopLimit && GetBlockIdx() == 0 && GetSubBlockIdx() == 0) {
        PipeBarrier<PIPE_ALL>();
        float gMax = -1.0e30f;
        float lMin = 1.0e30f;
        float lMax = -1.0e30f;
        int32_t nOver = 0;
        for (int32_t r = 0; r < runInfo.halfMRealSize; ++r) {
            const float m0 = mRefUb.GetValue(r);
            const float mk = apiTmpBuffer.GetValue(64 + r);
            const float ss = sumUb.GetValue(r);
            const float g = mk - m0;
            if (g > gMax) { gMax = g; }
            if (g > 10.0f) { ++nOver; }
            if (ss < lMin) { lMin = ss; }
            if (ss > lMax) { lMax = ss; }
        }
        dbgGMax_ = gMax;
        dbgLMin_ = lMin;
        dbgLMax_ = lMax;
        dbgNOver_ = nOver;
        dbgM_ = static_cast<int32_t>(runInfo.halfMRealSize);
        dbgBlk_ = static_cast<int32_t>(runInfo.s2LoopLimit - runInfo.s2LoopStart + 1);
    }
#endif
#endif
    bmm1ResBuf.SetCrossCore();

    this->stage1OutQue[stage1Offset].template EnQue(stage1CastTensor);
    this->stage1OutQue[stage1Offset].template DeQue<Q_T>();

    KVNZ_DEBUG_FILL_P(placeHolderUnused, stage1CastTensor, runInfo);
    LocalTensor<Q_T> mm2AL1Tensor = outputBuf.GetTensor<Q_T>(s2BaseSize * constInfo.dSizeV);
    if (likely(runInfo.halfMRealSize != 0)) {
        DataCopy(mm2AL1Tensor[constInfo.subBlockIdx *             (BLOCK_BYTE / sizeof(Q_T)) * (runInfo.mRealSize - runInfo.halfMRealSize)],
            stage1CastTensor, {s2BaseSize / 16, (uint16_t)runInfo.halfMRealSize,
            (uint16_t)(vec1Srcstride - runInfo.halfMRealSize),
            (uint16_t)(Align16Func(runInfo.mRealSize) - runInfo.halfMRealSize)});
    }

    this->stage1OutQue[stage1Offset].template FreeTensor(stage1CastTensor);

    outputBuf.SetCrossCore();
#if SFA_BMM2_L0C_ACCUM
#else
    if (runInfo.s2LoopCount != runInfo.s2LoopStart) {
        SFAUpdateExpSumAndExpMax<T>(sumUb, maxUb, expUb, sumUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize);
    }
#endif
    if (constInfo.returnSoftmaxLse && runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        CopyFALseToGm(runInfo, constInfo);
    }
    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        AsuWritePartialStat(runInfo, constInfo);
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::ProcessVec2(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm2ResBuf, RunInfo &runInfo,
    ConstInfo &constInfo)
{
#if SFA_BMM2_L0C_ACCUM
    if (runInfo.s2LoopCount != runInfo.s2LoopLimit) {
        return;
    }
#endif
#if SFA_BMM2_FRAG_FIXPIPE
    constexpr uint32_t kFragD     = static_cast<uint32_t>(SFA_BMM2_FRAG_D);
    constexpr uint32_t kFragNum   = dVTemplateType / kFragD;
    constexpr uint32_t kFragElems = (s1BaseSize / CV_RATIO) * kFragD;
    static_assert(dVTemplateType % kFragD == 0, "dVTemplateType must be multiple of SFA_BMM2_FRAG_D");

    runInfo.vec2S1RealSize = runInfo.vec2S1BaseSize;
    runInfo.vec2MRealSize = runInfo.vec2MBaseSize;

    LocalTensor<T> mmFragBase = bmm2ResBuf.template GetTensor<T>();
    LocalTensor<T> oFragBase = this->stage2OutBuf.template Get<T>();

    WaitFlag<HardEvent::MTE3_V>(mte3ToVAttnOutId);
    for (uint32_t f = 0U; f < kFragNum; ++f) {
        bmm2ResBuf.WaitCrossCore();
        if (unlikely(runInfo.vec2MBaseSize == 0)) {
            bmm2ResBuf.SetCrossCore();
            continue;
        }
        LocalTensor<T> mmRes = mmFragBase[(f & 1U) * kFragElems];
        LocalTensor<T> oRes = oFragBase[f * kFragElems];
        if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStart)) {
            DataCopy(oRes, mmRes, runInfo.vec2MRealSize * kFragD);
        } else {
            LocalTensor<T> expUb = softmaxExpBuf[runInfo.taskIdMod2].template Get<T>();
            if (runInfo.s2LoopCount < runInfo.s2LoopLimit) {
                FlashUpdateNew<T, Q_T, OUTPUT_T, kFragD, false, false>(
                    oRes, mmRes, oRes, expUb, expUb, runInfo.vec2MRealSize, kFragD, 1.0, 1.0);
            } else {
                LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
                FlashUpdateLastNew<T, Q_T, OUTPUT_T, kFragD, false, false>(
                    oRes, mmRes, oRes, expUb, expUb, sumUb, runInfo.vec2MRealSize, kFragD, 1.0, 1.0);
            }
        }
        bmm2ResBuf.SetCrossCore();
    }

    if (runInfo.s2LoopCount == runInfo.s2LoopLimit && likely(runInfo.vec2MBaseSize != 0)) {
        if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStart)) {
            LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
            for (uint32_t f = 0U; f < kFragNum; ++f) {
                LocalTensor<T> oRes = oFragBase[f * kFragElems];
                LastDivNew<T, Q_T, OUTPUT_T, kFragD, false>(
                    oRes, oRes, sumUb, runInfo.vec2MRealSize, kFragD, 1.0);
            }
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t f = 0U; f < kFragNum; ++f) {
            LocalTensor<T> oRes = oFragBase[f * kFragElems];
            this->CopyOutAttentionOut(runInfo, constInfo, oRes, 0,
                runInfo.vec2MRealSize * static_cast<int64_t>(kFragD), static_cast<int64_t>(f) * kFragD);
        }
    }
    SetFlag<HardEvent::MTE3_V>(mte3ToVAttnOutId);
#else
    bmm2ResBuf.WaitCrossCore();
    if (unlikely(runInfo.vec2MBaseSize == 0)) {
        bmm2ResBuf.SetCrossCore();
        return;
    }

    runInfo.vec2S1RealSize = runInfo.vec2S1BaseSize;
    runInfo.vec2MRealSize = runInfo.vec2MBaseSize;
    int64_t vec2CalcSize = runInfo.vec2MRealSize * dTemplateAlign64;

    LocalTensor<T> vec2ResUb = this->stage2OutBuf.template Get<T>();
    LocalTensor<T> mmRes = bmm2ResBuf.template GetTensor<T>();

    WaitFlag<HardEvent::MTE3_V>(mte3ToVAttnOutId);
#if SFA_BMM2_L0C_ACCUM
    DataCopy(vec2ResUb, mmRes, vec2CalcSize);
#else
    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStart)) {
        DataCopy(vec2ResUb, mmRes, vec2CalcSize);
    } else {
        LocalTensor<T> expUb = softmaxExpBuf[runInfo.taskIdMod2].template Get<T>();
        if (runInfo.s2LoopCount < runInfo.s2LoopLimit) {
            FlashUpdateNew<T, Q_T, OUTPUT_T, dTemplateAlign64, false, false>(
                vec2ResUb, mmRes, vec2ResUb, expUb, expUb, runInfo.vec2MRealSize, dTemplateAlign64, 1.0, 1.0);
        } else {
            LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
            FlashUpdateLastNew<T, Q_T, OUTPUT_T, dTemplateAlign64, false, false>(
                vec2ResUb, mmRes, vec2ResUb, expUb, expUb, sumUb, runInfo.vec2MRealSize, dTemplateAlign64, 1.0, 1.0);
        }
    }
#endif

    bmm2ResBuf.SetCrossCore();
#if SFA_BMM2_L0C_ACCUM
    {
        LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
        LastDivNew<T, Q_T, OUTPUT_T, dTemplateAlign64, false>(
            vec2ResUb, vec2ResUb, sumUb, runInfo.vec2MRealSize, dTemplateAlign64, 1.0);
        PipeBarrier<PIPE_V>();
    }
    this->CopyOutAttentionOut(runInfo, constInfo, vec2ResUb, 0, vec2CalcSize);
#else
    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStart)) {
            LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
            LastDivNew<T, Q_T, OUTPUT_T, dTemplateAlign64, false>(
                vec2ResUb, vec2ResUb, sumUb, runInfo.vec2MRealSize, dTemplateAlign64, 1.0);
        }
        this->CopyOutAttentionOut(runInfo, constInfo, vec2ResUb, 0, vec2CalcSize);
    }
#endif
    SetFlag<HardEvent::MTE3_V>(mte3ToVAttnOutId);
#endif
}

TEMPLATES_DEF_NO_DEFAULT
template <typename VEC2_RES_T>
__aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::Bmm2DataCopyOut (RunInfo &runInfo, ConstInfo &constInfo,
    LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx, int64_t vec2CalcSize, int64_t dColOffset)
{
    int64_t dSizeAligned64 = (int64_t)dTemplateAlign64;

    const uint32_t nSegRun = S2SplitNum(constInfo);
    if (nSegRun > 1) {
        SetFlag<HardEvent::V_MTE3>(vToMte3AttnOutId);
        WaitFlag<HardEvent::V_MTE3>(vToMte3AttnOutId);
        GlobalTensor<float> pGm;
        DataCopyExtParams pParams;
#if SFA_BMM2_FRAG_FIXPIPE
        pGm.SetGlobalBuffer(PhaseCOutPtr<LAYOUT_T>(partialBase_, constInfo, runInfo.attentionOutOffset, nSegRun)
                            + dColOffset);
        pParams.blockLen = static_cast<uint32_t>(SFA_BMM2_FRAG_D) * sizeof(float);
        pParams.srcStride = 0;
        pParams.dstStride = static_cast<uint32_t>((constInfo.dSizeV - SFA_BMM2_FRAG_D) * sizeof(float));
#else
        pGm.SetGlobalBuffer(PhaseCOutPtr<LAYOUT_T>(partialBase_, constInfo, runInfo.attentionOutOffset, nSegRun));
        pParams.blockLen = constInfo.dSizeV * sizeof(float);
        pParams.srcStride = (dSizeAligned64 - constInfo.dSizeV) >> 4;
        pParams.dstStride = 0;
#endif
        pParams.blockCount = runInfo.vec2MRealSize;
        DataCopyPad(pGm, vec2ResUb, pParams);
        return;
    }

    LocalTensor<OUTPUT_T> attenOut;
    attenOut.SetAddr(vec2ResUb.address_);
    // bf16 尾数只有 8 bit，必须 CAST_RINT（就近偶舍入）；CAST_ROUND 会带来系统性正偏置。
    // fp16 保持 CAST_ROUND 不变，以保证既有 fp16 路径逐字节回归。
    if constexpr (IsSameType<OUTPUT_T, bfloat16_t>::value) {
        Cast(attenOut, vec2ResUb, RoundMode::CAST_RINT, vec2CalcSize);
    } else {
        Cast(attenOut, vec2ResUb, RoundMode::CAST_ROUND, vec2CalcSize);
    }
    SetFlag<HardEvent::V_MTE3>(vToMte3AttnOutId);
    WaitFlag<HardEvent::V_MTE3>(vToMte3AttnOutId);

    DataCopyExtParams dataCopyParams;
#if SFA_BMM2_FRAG_FIXPIPE
    dataCopyParams.blockLen = static_cast<uint32_t>(SFA_BMM2_FRAG_D) * sizeof(OUTPUT_T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = static_cast<uint32_t>(
        (constInfo.dSizeV - static_cast<int64_t>(SFA_BMM2_FRAG_D)) * static_cast<int64_t>(sizeof(OUTPUT_T))
        + constInfo.attentionOutStride);
#else
    dataCopyParams.blockLen = constInfo.dSizeV * sizeof(OUTPUT_T);
    dataCopyParams.srcStride = (dSizeAligned64 - constInfo.dSizeV) >> 4;
    dataCopyParams.dstStride = constInfo.attentionOutStride;
#endif
    dataCopyParams.blockCount = runInfo.vec2MRealSize;

    DataCopyPad(this->attentionOutGm[runInfo.attentionOutOffset + dColOffset], attenOut, dataCopyParams);
}

TEMPLATES_DEF_NO_DEFAULT
template <typename VEC2_RES_T>
__aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::CopyOutAttentionOut(
    RunInfo &runInfo, ConstInfo &constInfo, LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx,
    int64_t vec2CalcSize, int64_t dColOffset)
{
    this->Bmm2DataCopyOut(runInfo, constInfo, vec2ResUb, vec2S1Idx, vec2CalcSize, dColOffset);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline
void SFAVectorService<TEMPLATE_ARGS>::InitOutputSingleCore(ConstInfo &constInfo)
{
    uint32_t coreNum = ParticipatingAivNum() / CV_RATIO;
    uint64_t totalOutputSize = 0;

    if constexpr (LAYOUT_T == SFA_LAYOUT::BSND) {
        totalOutputSize = constInfo.bSize * constInfo.gSize * constInfo.s1Size * constInfo.dSizeV;
    } else if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
        totalOutputSize = constInfo.s1Size * constInfo.gSize * constInfo.dSizeV;
    }

    if (coreNum != 0) {
        uint64_t singleCoreSize = (totalOutputSize + (CV_RATIO * coreNum) - 1) / (CV_RATIO * coreNum);
        uint64_t tailSize = totalOutputSize - constInfo.aivIdx * singleCoreSize;
        uint64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;
        if (constInfo.aivIdx * singleCoreSize < totalOutputSize && singleInitOutputSize > 0) {
            matmul::InitOutput<OUTPUT_T>(
                this->attentionOutGm[constInfo.aivIdx * singleCoreSize], singleInitOutputSize, 0);
        }
    }

    if (constInfo.returnSoftmaxLse) {
        uint64_t totalReturnSoftmaxSize = 0;
        if constexpr (LAYOUT_T == SFA_LAYOUT::BSND) {
            totalReturnSoftmaxSize = constInfo.bSize *  constInfo.n2Size * constInfo.s1Size * constInfo.gSize;
        } else if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
            totalReturnSoftmaxSize = constInfo.n2Size * constInfo.s1Size * constInfo.gSize;
        }
        if (coreNum != 0 && totalReturnSoftmaxSize > 0) {
            uint64_t singleCoreSoftmaxSize = (totalReturnSoftmaxSize + (CV_RATIO * coreNum) - 1) / (CV_RATIO * coreNum);
            uint64_t tailSoftmaxSize = totalReturnSoftmaxSize - constInfo.aivIdx * singleCoreSoftmaxSize;
            uint64_t singleInitSoftmaxSize = tailSoftmaxSize < singleCoreSoftmaxSize ?
                                             tailSoftmaxSize : singleCoreSoftmaxSize;
            if (constInfo.aivIdx * singleCoreSoftmaxSize < totalReturnSoftmaxSize && singleInitSoftmaxSize > 0) {
                matmul::InitOutput<float>(this->softmaxSumGm[constInfo.aivIdx * singleCoreSoftmaxSize], singleInitSoftmaxSize, 0);
                matmul::InitOutput<float>(this->softmaxMaxGm[constInfo.aivIdx * singleCoreSoftmaxSize], singleInitSoftmaxSize, 0);
            }
        }
    }
    AsuZeroPartialStat(constInfo);
    SyncAll();
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline
void SFAVectorService<TEMPLATE_ARGS>::CleanOutput(__gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax,
                                                  __gm__ uint8_t *softmaxSum, ConstInfo &constInfo)
{
    if ASCEND_IS_AIV {
        this->attentionOutGm.SetGlobalBuffer((__gm__ OUTPUT_T *)attentionOut);
        this->softmaxSumGm.SetGlobalBuffer((__gm__ float *)(softmaxSum));
        this->softmaxMaxGm.SetGlobalBuffer((__gm__ float *)(softmaxMax));
        if (constInfo.needInit == 1) {
            InitOutputSingleCore(constInfo);
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline
void SFAVectorService<TEMPLATE_ARGS>::InitGlobalBuffer(__gm__ uint8_t *key, __gm__ uint8_t *value,
                                                       __gm__ uint8_t *keyRope, __gm__ uint8_t *sparseIndices,
                                                       __gm__ uint8_t *blockTable, __gm__ uint8_t *softmaxMax,
                                                       __gm__ uint8_t *softmaxSum)
{
    keyGm.SetGlobalBuffer((__gm__ KVInT *)(key));
    if constexpr (isPa) {
        blockTableGm.SetGlobalBuffer((__gm__ int32_t *)blockTable);;
    }
    sparseIndicesGm.SetGlobalBuffer((__gm__ int32_t *)sparseIndices);
    asuSlotOutGm_.SetGlobalBuffer((__gm__ int16_t *)sparseIndices);
    keyRopeGm.SetGlobalBuffer((__gm__ KVInT *)(keyRope));
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::SoftmaxInitBuffer()
{
    constexpr uint32_t softmaxBufSize = 256;
    tPipe->InitBuffer(softmaxSumBuf[0], softmaxBufSize);
    tPipe->InitBuffer(softmaxSumBuf[1], softmaxBufSize);
    tPipe->InitBuffer(softmaxMaxBuf[0], softmaxBufSize);
    tPipe->InitBuffer(softmaxMaxBuf[1], softmaxBufSize);
    tPipe->InitBuffer(softmaxExpBuf[0], softmaxBufSize);
    tPipe->InitBuffer(softmaxExpBuf[1], softmaxBufSize);
    tPipe->InitBuffer(mRefBuf[0], softmaxBufSize);
    tPipe->InitBuffer(mRefBuf[1], softmaxBufSize);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline
void SFAVectorService<TEMPLATE_ARGS>::CopyFALseToGm(RunInfo &runInfo, ConstInfo &constInfo)
{
    LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
    LocalTensor<float> maxUb = this->softmaxMaxBuf[runInfo.multiCoreIdxMod2].template Get<float>();

    size_t alignedSize = (sizeof(float) * runInfo.halfMRealSize + 31) / 32 * 32 / sizeof(float);

    int64_t lseOffset = runInfo.softmaxLseOffset;
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = sizeof(float) * runInfo.halfMRealSize;
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;

    WaitFlag<HardEvent::MTE3_V>(mte3ToVLseOutId);
    DataCopy(lseUb, maxUb, alignedSize);
    SetFlag<HardEvent::V_MTE3>(vToMte3LseOutId);
    WaitFlag<HardEvent::V_MTE3>(vToMte3LseOutId);
    DataCopyPad(this->softmaxMaxGm[lseOffset], lseUb, dataCopyParams);
    SetFlag<HardEvent::MTE3_V>(mte3ToVLseOutId);

    WaitFlag<HardEvent::MTE3_V>(mte3ToVLseOutId);
    DataCopy(lseUb, sumUb, alignedSize);
    SetFlag<HardEvent::V_MTE3>(vToMte3LseOutId);
    WaitFlag<HardEvent::V_MTE3>(vToMte3LseOutId);
    DataCopyPad(this->softmaxSumGm[lseOffset], lseUb, dataCopyParams);
    SetFlag<HardEvent::MTE3_V>(mte3ToVLseOutId);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::InitSinksBuffer(ConstInfo &constInfo)
{
    LocalTensor<T> sinksUb = this->sinksBuf.template Get<T>();
    const uint32_t maxN = constInfo.gSize;
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1U;
    dataCopyParams.blockLen = maxN * sizeof(T);
    dataCopyParams.srcStride = 0U;
    dataCopyParams.dstStride = 0U;
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(sinksUb, this->sinksGm, dataCopyParams, padParams);
    SetFlag<AscendC::HardEvent::MTE2_V>(SYNC_SINKS_BUF_FLAG);
    WaitFlag<AscendC::HardEvent::MTE2_V>(SYNC_SINKS_BUF_FLAG);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline
void SFAVectorService<TEMPLATE_ARGS>::InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo)
{
    SoftmaxInitBuffer();

    tPipe->InitBuffer(commonTBuf, 512);
    tPipe->InitBuffer(sinksBuf, 512);
    tPipe->InitBuffer(lseBuf, 512);
    lseUb = this->lseBuf.template Get<float>();

    tPipe->InitBuffer(asuSlotMissBuff_, 2048U * static_cast<uint32_t>(sizeof(int16_t)));
    asuSlotRowUb_ = asuSlotMissBuff_.template Get<int16_t>();
    asuSlotRow32Ub_ = asuSlotRowUb_.template ReinterpretCast<int32_t>();
    asuSlotRow32Ub_.SetSize(1024U);
    tPipe->InitBuffer(asuSrcAuxBuff_, 2048U * static_cast<uint32_t>(sizeof(int32_t)));
    asuSrcTokRowUb_ = asuSrcAuxBuff_.template Get<int32_t>();
    tPipe->InitBuffer(asuSrcBlkRowBuff_, ASU_SRC_BLK_ROW_MAX_ELEMS * static_cast<uint32_t>(sizeof(int32_t)));
    asuSrcBlkRowUb_ = asuSrcBlkRowBuff_.template Get<int32_t>();
    tPipe->InitBuffer(asuRtQBuff_, 2048U * static_cast<uint32_t>(sizeof(int16_t)));
    tPipe->InitBuffer(asuRtTmpBuff_, 2048U * static_cast<uint32_t>(sizeof(int16_t)));
    asuRtQ_ = asuRtQBuff_.template Get<int16_t>();
    asuRtTmp_ = asuRtTmpBuff_.template Get<int16_t>();
#if KVQ_ENABLE
    asuKvCopyParams_.blockCount = 1U;
    asuKvCopyParams_.blockLen   = static_cast<uint16_t>(kVkRowBytes >> 5);
    asuKvCopyParams_.srcStride  = 0U;
    asuKvCopyParams_.dstStride  = 0U;
    static_assert(sizeof(KVInT) == 1U, "external 656B source row assumes 1-byte KV element");
    asuKvSrcCopyParams_.blockCount = 1U;
    asuKvSrcCopyParams_.blockLen   = KVQ_SRC_ROW_BYTES;
    asuKvSrcCopyParams_.srcStride  = 0U;
    asuKvSrcCopyParams_.dstStride  = 0U;
    asuKvSrcPadParams_.isPad        = true;
    asuKvSrcPadParams_.leftPadding  = 0;
    asuKvSrcPadParams_.rightPadding = KVQ_IN_ROW_BYTES - KVQ_SRC_ROW_BYTES;
    asuKvSrcPadParams_.paddingValue = 0;
#endif

    asuMte2ToS_ = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_S>();

    asuMissWbId_ = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();

    asuCommitM2M3_ = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_MTE3>();
    asuCommitM3M2_ = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    tPipe->InitBuffer(asuCommitBuff_, ASU_HOST_COMMIT_UB);
    asuCommitUb_ = asuCommitBuff_.Get<int8_t>();

    if constexpr (IS_SPLIT_G) {
#if KVQ_ENABLE
        static_assert(200704U + 2U * KVNZ_GATHER_SLOT_BYTES + KVNZ_RING_SLOT_BYTES <= 262144U,
                      "fp8 UB budget (GM path: base 200704 + 2*ND + 1*staging)");
        tPipe->InitBuffer(stage0OutBuf[0], kVkRowBytes * KVNZ_GATHER_ROWS);
        tPipe->InitBuffer(stage0OutBuf[1], kVkRowBytes * KVNZ_GATHER_ROWS);
#else
        tPipe->InitBuffer(stage0OutBuf[0], 576U * 16U * sizeof(KV_T));
        tPipe->InitBuffer(stage0OutBuf[1], 576U * 16U * sizeof(KV_T));
#endif
#if KVQ_ENABLE
        tPipe->InitBuffer(stage0OutBuf[2], 576U * 16U * sizeof(Q_T));
#endif
        gmMte3ToMte2[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>();
        gmMte3ToMte2[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>();
        SetFlag<HardEvent::MTE3_MTE2>(gmMte3ToMte2[0]);
        SetFlag<HardEvent::MTE3_MTE2>(gmMte3ToMte2[1]);
        gmMte2ToMte3[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();
        gmMte2ToMte3[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();
    } else {
        for (uint32_t gi = 0U; gi < KVNZ_GATHER_DEPTH; ++gi) {
            tPipe->InitBuffer(stage0OutBuf[gi], KVNZ_GATHER_SLOT_BYTES);
        }
        for (uint32_t ri = 0U; ri < KVNZ_RING_DEPTH; ++ri) {
            tPipe->InitBuffer(stage0OutBuf[KVNZ_GATHER_DEPTH + ri], KVNZ_RING_SLOT_BYTES);
        }
    }

    tPipe->InitBuffer(stage1OutQue[0], 1, vec1Srcstride * s2BaseSize * sizeof(Q_T));
    tPipe->InitBuffer(stage1OutQue[1], 1, vec1Srcstride * s2BaseSize * sizeof(Q_T));
    tPipe->InitBuffer(stage2OutBuf, (s1BaseSize / CV_RATIO) * dTemplateAlign64 * sizeof(T));

    mte3ToVAttnOutId = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    mte3ToVLseOutId = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    SetFlag<HardEvent::MTE3_V>(mte3ToVAttnOutId);
    SetFlag<HardEvent::MTE3_V>(mte3ToVLseOutId);

    vToMte3AttnOutId = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
    vToMte3LseOutId = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();

    mte2ToV = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
    for (uint32_t gi = 0U; gi < KVNZ_GATHER_DEPTH; ++gi) {
        mte2ToMte3[gi] = GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>();
        mte3ToMte2[gi] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();
        SetFlag<HardEvent::V_MTE2>(mte3ToMte2[gi]);
        asuWbDoneId_[gi] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>();
        SetFlag<HardEvent::MTE3_MTE2>(asuWbDoneId_[gi]);
    }
    for (uint32_t ri = 0U; ri < KVNZ_RING_DEPTH; ++ri) {
        kvNzRingMte3ToV[ri] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
        SetFlag<HardEvent::MTE3_V>(kvNzRingMte3ToV[ri]);
    }
    kvNzVToMte3 = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::InitCubeVecSharedParams(
    CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx)
{

    auto &sparseAttnSharedkvBaseParams = this->tilingData->baseParams;
    sharedParams.bSize = sparseAttnSharedkvBaseParams.batchSize;
    sharedParams.n2Size = 1;
    sharedParams.gSize = sparseAttnSharedkvBaseParams.nNumOfQInOneGroup;
    sharedParams.s1Size = sparseAttnSharedkvBaseParams.qSeqSize;
    sharedParams.s2Size = sparseAttnSharedkvBaseParams.seqSize;
    sharedParams.sparseBlockCount = sparseAttnSharedkvBaseParams.sparseBlockCount;
    sharedParams.cmpRatio = 1;
    sharedParams.oriMaskMode = sparseAttnSharedkvBaseParams.sparseMode;
    sharedParams.oriWinLeft = -1;
    sharedParams.oriWinRight = 0;
    sharedParams.layoutType = sparseAttnSharedkvBaseParams.outputLayout;
    sharedParams.dSizeRope = 64;
    sharedParams.softmaxScale = sparseAttnSharedkvBaseParams.scaleValue;
    sharedParams.dSize = 512;
    sharedParams.dSizeVInput = 512;
    sharedParams.usedCoreNum = this->tilingData->singleCoreParams.usedCoreNum;

    if constexpr (isPa) {
        sharedParams.oriBlockSize = sparseAttnSharedkvBaseParams.blockSize;
        sharedParams.oriMaxBlockNumPerBatch = sparseAttnSharedkvBaseParams.maxBlockNumPerBatch;
    }

    sharedParams.isActualSeqLengthsNull = sparseAttnSharedkvBaseParams.isActualLenDimsNull;
    sharedParams.isActualSeqLengthsKVNull = sparseAttnSharedkvBaseParams.isActualLenDimsKVNull;
    sharedParams.returnSoftmaxLse = sparseAttnSharedkvBaseParams.returnSoftmaxLse;
    sharedParams.needInit = 0;
    for (uint32_t bIdx = 0; bIdx < sharedParams.bSize; bIdx++) {
        int64_t s2Size;
        if constexpr (KV_LAYOUT_T == SFA_LAYOUT::TND) {
            s2Size = bIdx == 0 ? actualSeqLengthsKVGm.GetValue(bIdx) :             actualSeqLengthsKVGm.GetValue(bIdx) - actualSeqLengthsKVGm.GetValue(bIdx - 1);
        } else {
            if (sharedParams.isActualSeqLengthsKVNull) {
                s2Size = sharedParams.s2Size;
            } else {
                s2Size = actualSeqLengthsKVGm.GetValue(bIdx);
            }
        }
        int64_t s1Size;
        if constexpr (LAYOUT_T == SFA_LAYOUT::TND) {
            s1Size = bIdx == 0 ? cuSeqlensQGm.GetValue(bIdx) :             cuSeqlensQGm.GetValue(bIdx) - cuSeqlensQGm.GetValue(bIdx - 1);
        } else {
            if (sharedParams.isActualSeqLengthsNull) {
                s1Size = sharedParams.s1Size;
            } else {
                s1Size = cuSeqlensQGm.GetValue(bIdx);
            }
        }
        if (s1Size > s2Size || (LAYOUT_T == SFA_LAYOUT::BSND && s1Size < sharedParams.s1Size)) {
            sharedParams.needInit = 1;
            break;
        }
    }

    if ASCEND_IS_AIV {
        if (subBlockIdx == 0) {
            auto tempTilingSSbuf = reinterpret_cast<__ssbuf__ uint32_t*>(0);
            auto tempTiling = reinterpret_cast<uint32_t *>(&sharedParams);
#pragma unroll
            for (int i = 0; i < sizeof(CVSharedParams) / sizeof(uint32_t); ++i, ++tempTilingSSbuf, ++tempTiling) {
                *tempTilingSSbuf = *tempTiling;
            }
            CrossCoreSetFlag<SYNC_MODE, PIPE_S>(15);
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void SFAVectorService<TEMPLATE_ARGS>::GetExtremeValue(
    T &negativeScalar)
{
    uint32_t tmp1 = NEGATIVE_MIN_VALUE_FP32;
    negativeScalar = *((float *)&tmp1);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline
void SFAVectorService<TEMPLATE_ARGS>::AsuSetPartialBase(__gm__ uint8_t *base)
{
    partialBase_ = base;
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline
void SFAVectorService<TEMPLATE_ARGS>::AsuWritePartialStat(RunInfo &runInfo, ConstInfo &constInfo)
{
    const uint32_t nSegRun = S2SplitNum(constInfo);
    if (nSegRun > 1) {
        if (partialBase_ == nullptr) {
            return;
        }
        LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
        LocalTensor<float> maxUb = this->softmaxMaxBuf[runInfo.multiCoreIdxMod2].template Get<float>();

        size_t alignedSize = (sizeof(float) * runInfo.halfMRealSize + 31) / 32 * 32 / sizeof(float);

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = sizeof(float) * runInfo.halfMRealSize;
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        GlobalTensor<float> maxGm;
        GlobalTensor<float> sumGm;
        maxGm.SetGlobalBuffer(PhaseCMaxPtr<LAYOUT_T>(partialBase_, constInfo, runInfo.softmaxLseOffset, nSegRun));
        sumGm.SetGlobalBuffer(PhaseCSumPtr<LAYOUT_T>(partialBase_, constInfo, runInfo.softmaxLseOffset, nSegRun));

        DataCopy(lseUb, maxUb, alignedSize);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(maxGm, lseUb, dataCopyParams);
        PipeBarrier<PIPE_ALL>();
        DataCopy(lseUb, sumUb, alignedSize);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(sumGm, lseUb, dataCopyParams);
        PipeBarrier<PIPE_ALL>();
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline
void SFAVectorService<TEMPLATE_ARGS>::AsuPhaseCMerge(__gm__ uint8_t *wsBase, ConstInfo &constInfo)
{
    const uint32_t nSeg = S2SplitNum(constInfo);
    if (nSeg >= 4U) {
        PhaseCMerge<OUTPUT_T, LAYOUT_T, 4U>(wsBase, this->attentionOutGm, constInfo, ParticipatingAivNum());
    } else if (nSeg == 2U) {
        PhaseCMerge<OUTPUT_T, LAYOUT_T, 2U>(wsBase, this->attentionOutGm, constInfo, ParticipatingAivNum());
    } else {
        PhaseCMerge<OUTPUT_T, LAYOUT_T, 1U>(wsBase, this->attentionOutGm, constInfo, ParticipatingAivNum());
    }
#if (SFA_PHASEC_DIAG_DUMP == 1)
    if ((constInfo.aivIdx == 0U) && (constInfo.subBlockIdx == 0U)) {
        TPipe dp;
        TBuf<TPosition::VECCALC> db;
        dp.InitBuffer(db, 64);
        LocalTensor<OUTPUT_T> t = db.Get<OUTPUT_T>();
        t.SetValue(0, static_cast<OUTPUT_T>(300));
        t.SetValue(1, static_cast<OUTPUT_T>(dbgCalls_));
        t.SetValue(2, static_cast<OUTPUT_T>(dbgGatherRows_));
        t.SetValue(3, static_cast<OUTPUT_T>(dbgWinSize_));
        t.SetValue(4, static_cast<OUTPUT_T>(dbgMeet_));
        t.SetValue(5, static_cast<OUTPUT_T>(dbgZeroCalls_));
        t.SetValue(6, static_cast<OUTPUT_T>(static_cast<int64_t>(GetBlockNum())));
        t.SetValue(7, static_cast<OUTPUT_T>(static_cast<int64_t>(constInfo.gSize)));
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams o;
        o.blockCount = 1;
        o.blockLen = static_cast<uint32_t>(8 * sizeof(OUTPUT_T));
        o.srcStride = 0;
        o.dstStride = 0;
        DataCopyPad(this->attentionOutGm[0], t, o);
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline
void SFAVectorService<TEMPLATE_ARGS>::AsuZeroPartialStat(ConstInfo &constInfo)
{
    const uint32_t nSegRun = S2SplitNum(constInfo);
    if (nSegRun > 1) {
        if (partialBase_ == nullptr) {
            return;
        }
        const int64_t lseElems = PhaseCLseElems<LAYOUT_T>(constInfo);
        const int64_t total = 2 * static_cast<int64_t>(nSegRun) * lseElems;
        if (total <= 0) {
            return;
        }
        const uint32_t aivNum = ParticipatingAivNum();
        if ((aivNum == 0U) || (constInfo.aivIdx >= aivNum)) {
            return;
        }
        const int64_t perAiv = (total + static_cast<int64_t>(aivNum) - 1) / static_cast<int64_t>(aivNum);
        const int64_t off = static_cast<int64_t>(constInfo.aivIdx) * perAiv;
        if (off >= total) {
            return;
        }
        int64_t cnt = total - off;
        if (cnt > perAiv) {
            cnt = perAiv;
        }
        GlobalTensor<float> statGm;
        statGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partialBase_) +
                               static_cast<int64_t>(nSegRun) * PhaseCOutElems<LAYOUT_T>(constInfo) + off);
        matmul::InitOutput<float>(statGm, static_cast<uint64_t>(cnt), 0);
    }
}

TEMPLATES_DEF class SFAVectorServiceDummy {
public:
    __aicore__ inline SFAVectorServiceDummy() {};
    __aicore__ inline void CleanOutput(__gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax,
                                       __gm__ uint8_t *softmaxSum, ConstInfo &constInfo) {}
    __aicore__ inline void AsuSetPartialBase(__gm__ uint8_t *) {}
    __aicore__ inline void AsuPhaseCMerge(__gm__ uint8_t *, ConstInfo &) {}
    __aicore__ inline void AsuWritePartialStat(RunInfo &, ConstInfo &) {}
    __aicore__ inline void AsuZeroPartialStat(ConstInfo &) {}
    __aicore__ inline void AsuSetSource(__gm__ uint8_t *, __gm__ uint8_t *, __gm__ uint8_t *,
                                        __gm__ uint8_t *, int64_t) {}
    __aicore__ inline void AsuSetOffloadRoute(int64_t, int64_t, int64_t) {}
    __aicore__ inline void AsuSetHostKv(int64_t, int64_t, int64_t, int64_t, int64_t, bool) {}
    __aicore__ inline void AsuPreloadSlotMissRow(uint32_t, int64_t) {}
    __aicore__ inline void InitGlobalBuffer(__gm__ uint8_t *key, __gm__ uint8_t *value,
                                            __gm__ uint8_t *keyRope, __gm__ uint8_t *sparseIndices,
                                            __gm__ uint8_t *blockTable, __gm__ uint8_t *softmaxMax,
                                            __gm__ uint8_t *softmaxSum) {}
    __aicore__ inline void InitVecBlock(TPipe *pipe, const SparseFlashAttentionTilingDataMla *__restrict tiling,
        CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx, __gm__ uint8_t *actualSeqLengthsQ,
        __gm__ uint8_t *actualSeqLengths) {};
    __aicore__ inline void InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo) {}
    __aicore__ inline void ProcessVec0Gm(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &, const RunInfo &, ConstInfo &, int32_t) {}
    __aicore__ inline void ProcessVec1(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputBuf,
        Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm1ResBuf, RunInfo &runInfo,
        ConstInfo &constInfo) {}

    using mm2ResPos = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    __aicore__ inline void ProcessVec2(mm2ResPos &bmm2ResBuf, RunInfo &runInfo,
        ConstInfo &constInfo) {}
    __aicore__ inline void A2DiagDump() {}
};
}
#endif
