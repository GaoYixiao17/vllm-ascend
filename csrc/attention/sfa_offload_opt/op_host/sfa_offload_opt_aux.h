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
};

}

using SfaOffloadOptAux = sfa_offload_opt_aux_fused::Aux;

#endif
