#ifndef FUSED_LIGHTNING_INDEXER_LOOKUP_KV_GATHER_SFA_TILING_DATA_H
#define FUSED_LIGHTNING_INDEXER_LOOKUP_KV_GATHER_SFA_TILING_DATA_H

#include <cstdint>

struct alignas(8) LiSegTilingData {
    uint32_t bSize;
    uint32_t n2Size;
    uint32_t gSize;
    uint32_t s1Size;
    uint32_t s2Size;
    uint32_t sparseCount;
    uint32_t usedCoreNum;
    uint32_t blockSize;
    uint32_t maxBlockNumPerBatch;
    uint32_t sparseMode;
    int64_t  preTokens;
    int64_t  nextTokens;
    uint32_t returnValue;
};

static_assert(sizeof(LiSegTilingData) == 64,
              "LiSegTilingData 必须 64B：框架对嵌套结构的登记尺寸 = 字段累计向上对齐到 8（60→64）");

struct alignas(8) SfaOffloadOptTilingData {
    LiSegTilingData li;

    uint32_t offMembershipControlOffset;
    uint32_t offMembershipRowStride;
    uint32_t offKvCacheBlockSize;
    // dtype 位域（原本是维持 256B 的占位字段）：bit[1:0] = Q_T(0 fp16 / 1 bf16)，
    // bit[3:2] = KVInT(0 fp8_e4m3 / 1 int8)。由 host 按实际 dtype 写入。
    uint32_t offDstPad0;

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
    uint32_t b1SourceTableWidth;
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

    uint64_t wsOffSoftmaxMax;
    uint64_t wsOffSlot;

    uint64_t offHostKvAddress;
    uint64_t offHostBlockCount;
    uint64_t offDstPad1;
};

static_assert(sizeof(SfaOffloadOptTilingData) == 256,
              "SfaOffloadOptTilingData 必须 256B：须与 host 侧 tiling.GetDataSize() 一致");

#endif
