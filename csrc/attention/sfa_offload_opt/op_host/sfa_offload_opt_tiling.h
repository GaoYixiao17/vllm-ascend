#ifndef sfa_offload_opt_TILING_H
#define sfa_offload_opt_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(LiSegTilingData)
TILING_DATA_FIELD_DEF(uint32_t, bSize)
TILING_DATA_FIELD_DEF(uint32_t, n2Size)
TILING_DATA_FIELD_DEF(uint32_t, gSize)
TILING_DATA_FIELD_DEF(uint32_t, s1Size)
TILING_DATA_FIELD_DEF(uint32_t, s2Size)
TILING_DATA_FIELD_DEF(uint32_t, sparseCount)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint32_t, blockSize)
TILING_DATA_FIELD_DEF(uint32_t, maxBlockNumPerBatch)
TILING_DATA_FIELD_DEF(uint32_t, sparseMode)
TILING_DATA_FIELD_DEF(int64_t, preTokens)
TILING_DATA_FIELD_DEF(int64_t, nextTokens)
TILING_DATA_FIELD_DEF(uint32_t, returnValue)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(LiSegTilingDataOp, LiSegTilingData)

BEGIN_TILING_DATA_DEF(SfaOffloadOptB1BaseParams)
TILING_DATA_FIELD_DEF(uint32_t, batchSize)
TILING_DATA_FIELD_DEF(uint32_t, seqSize)
TILING_DATA_FIELD_DEF(uint32_t, qSeqSize)
TILING_DATA_FIELD_DEF(int64_t, blockSize)
TILING_DATA_FIELD_DEF(uint32_t, maxBlockNumPerBatch)
TILING_DATA_FIELD_DEF(float, scaleValue)
TILING_DATA_FIELD_DEF(uint32_t, nNumOfQInOneGroup)
TILING_DATA_FIELD_DEF(uint32_t, actualLenDimsQ)
TILING_DATA_FIELD_DEF(uint32_t, actualLenDimsKV)
TILING_DATA_FIELD_DEF(uint32_t, outputLayout)
TILING_DATA_FIELD_DEF(uint32_t, sparseMode)
TILING_DATA_FIELD_DEF(int64_t, preTokens)
TILING_DATA_FIELD_DEF(int64_t, nextTokens)
TILING_DATA_FIELD_DEF(uint32_t, attentionMode)
TILING_DATA_FIELD_DEF(uint32_t, returnSoftmaxLse)
TILING_DATA_FIELD_DEF(int64_t, sparseBlockSize)
TILING_DATA_FIELD_DEF(uint32_t, sparseBlockCount)
TILING_DATA_FIELD_DEF(uint32_t, isActualLenDimsNull)
TILING_DATA_FIELD_DEF(uint32_t, isActualLenDimsKVNull)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(SfaOffloadOptB1BaseParamsOp, SfaOffloadOptB1BaseParams)

BEGIN_TILING_DATA_DEF(SfaOffloadOptB1SingleCoreParams)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(SfaOffloadOptB1SingleCoreParamsOp, SfaOffloadOptB1SingleCoreParams)

BEGIN_TILING_DATA_DEF(SfaOffloadOptB1TensorSize)
TILING_DATA_FIELD_DEF(uint32_t, mmResUbSize);
TILING_DATA_FIELD_DEF(uint32_t, bmm2ResUbSize);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(SfaOffloadOptB1TensorSizeOp, SfaOffloadOptB1TensorSize)

BEGIN_TILING_DATA_DEF(SfaOffloadOptB1SplitKVParams)
TILING_DATA_FIELD_DEF(uint32_t, s2)
TILING_DATA_FIELD_DEF(uint32_t, accumOutSize)
TILING_DATA_FIELD_DEF(uint32_t, logSumExpSize)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(SfaOffloadOptB1SplitKVParamsOp, SfaOffloadOptB1SplitKVParams)

BEGIN_TILING_DATA_DEF(SfaOffloadOptB1InnerSplitParams)
TILING_DATA_FIELD_DEF(uint32_t, mBaseSize)
TILING_DATA_FIELD_DEF(uint32_t, s2BaseSize)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(SfaOffloadOptB1InnerSplitParamsOp, SfaOffloadOptB1InnerSplitParams)

BEGIN_TILING_DATA_DEF(SfaOffloadOptB1Tiling)
TILING_DATA_FIELD_DEF_STRUCT(SfaOffloadOptB1BaseParams, baseParams);
TILING_DATA_FIELD_DEF_STRUCT(SfaOffloadOptB1SplitKVParams, splitKVParams);
TILING_DATA_FIELD_DEF_STRUCT(SfaOffloadOptB1SingleCoreParams, singleCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(SfaOffloadOptB1TensorSize, singleCoreTensorSize);
TILING_DATA_FIELD_DEF_STRUCT(SfaOffloadOptB1InnerSplitParams, innerSplitParams);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(SfaOffloadOptB1TilingOp, SfaOffloadOptB1Tiling)

BEGIN_TILING_DATA_DEF(SfaOffloadOptTilingData)

    TILING_DATA_FIELD_DEF_STRUCT(LiSegTilingData, li);

    TILING_DATA_FIELD_DEF(uint32_t, offMembershipControlOffset);
    TILING_DATA_FIELD_DEF(uint32_t, offMembershipRowStride);
        TILING_DATA_FIELD_DEF(uint32_t, offKvCacheBlockSize);
    TILING_DATA_FIELD_DEF(uint32_t, offDstPad0);

    TILING_DATA_FIELD_DEF(uint32_t, b1BatchSize);
    TILING_DATA_FIELD_DEF(uint32_t, b1SeqSize);
    TILING_DATA_FIELD_DEF(uint32_t, b1QSeqSize);
    TILING_DATA_FIELD_DEF(int64_t, b1BlockSize);
    TILING_DATA_FIELD_DEF(uint32_t, b1MaxBlockNumPerBatch);
    TILING_DATA_FIELD_DEF(float, b1ScaleValue);
    TILING_DATA_FIELD_DEF(uint32_t, b1NNumOfQInOneGroup);
    TILING_DATA_FIELD_DEF(uint32_t, b1ActualLenDimsQ);
    TILING_DATA_FIELD_DEF(uint32_t, b1ActualLenDimsKV);
    TILING_DATA_FIELD_DEF(uint32_t, b1OutputLayout);
    TILING_DATA_FIELD_DEF(uint32_t, b1SparseMode);
    TILING_DATA_FIELD_DEF(int64_t, b1PreTokens);
    TILING_DATA_FIELD_DEF(int64_t, b1NextTokens);
    TILING_DATA_FIELD_DEF(uint32_t, b1AttentionMode);
    TILING_DATA_FIELD_DEF(uint32_t, b1ReturnSoftmaxLse);
TILING_DATA_FIELD_DEF(int64_t, b1SparseBlockSize);
TILING_DATA_FIELD_DEF(uint32_t, b1SparseBlockCount);
TILING_DATA_FIELD_DEF(uint32_t, b1SourceTableWidth);
TILING_DATA_FIELD_DEF(uint32_t, b1IsActualLenDimsNull);
    TILING_DATA_FIELD_DEF(uint32_t, b1IsActualLenDimsKVNull);
    TILING_DATA_FIELD_DEF(uint32_t, b1SplitS2);
    TILING_DATA_FIELD_DEF(uint32_t, b1AccumOutSize);
    TILING_DATA_FIELD_DEF(uint32_t, b1LogSumExpSize);
    TILING_DATA_FIELD_DEF(uint32_t, b1UsedCoreNum);
    TILING_DATA_FIELD_DEF(uint32_t, b1MmResUbSize);
    TILING_DATA_FIELD_DEF(uint32_t, b1Bmm2ResUbSize);
    TILING_DATA_FIELD_DEF(uint32_t, b1MBaseSize);
    TILING_DATA_FIELD_DEF(uint32_t, b1S2BaseSize);

    TILING_DATA_FIELD_DEF(uint64_t, wsOffSoftmaxMax);
    TILING_DATA_FIELD_DEF(uint64_t, wsOffSlot);

    TILING_DATA_FIELD_DEF(uint64_t, offHostKvAddress);
    TILING_DATA_FIELD_DEF(uint64_t, offHostBlockCount);
    TILING_DATA_FIELD_DEF(uint64_t, offDstPad1);
    END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SfaOffloadOpt, SfaOffloadOptTilingData)
}

#endif
