#ifndef SFA_OFFLOAD_OPT_AUX_H
#define SFA_OFFLOAD_OPT_AUX_H

#include <cstdint>

namespace sfa_offload_opt_aux_fused {

struct Aux {

    uint32_t b1BatchSize;
    uint32_t b1SeqSize;
    uint32_t b1QSeqSize;
    int64_t  b1BlockSize;
    uint32_t b1MaxBlockNumPerBatch;
    float    b1ScaleValue;
    uint32_t b1NNumOfQInOneGroup;
    uint32_t b1ActualLenDimsQ;
    uint32_t b1ActualLenDimsKV;
    uint32_t b1OutputLayout;
    uint32_t b1SparseMode;
    int64_t  b1PreTokens;
    int64_t  b1NextTokens;
    uint32_t b1AttentionMode;
    uint32_t b1ReturnSoftmaxLse;
    int64_t  b1SparseBlockSize;
    uint32_t b1SparseBlockCount;
    uint32_t b1IsActualLenDimsNull;
    uint32_t b1IsActualLenDimsKVNull;
    uint32_t b1SplitS2;
    uint32_t b1AccumOutSize;
    uint32_t b1LogSumExpSize;
    uint32_t b1UsedCoreNum;
    uint32_t b1MmResUbSize;
    uint32_t b1Bmm2ResUbSize;
    uint32_t b1MBaseSize;
    uint32_t b1S2BaseSize;
    // FD accum 区的**行距**（= kernel 的 ConstInfo::headDim，arch22 是 constexpr 512）。
    // ★ 不要用 b1S2BaseSize 代替：s2BaseSize 是 s2 内层切块行数，与 headDim 只是"当前恰好
    //   都等于 512"。两者一旦分离，accum 区尺寸会算错 ⇒ lse 区与 accum 区重叠（静默数值错）。
    uint32_t b1HeadDim;
};

}

using SfaOffloadOptAux = sfa_offload_opt_aux_fused::Aux;

#endif
