#pragma once

#include <cstdint>

struct AsuB1BaseParamsView {
    uint32_t batchSize;
    uint32_t seqSize;
    uint32_t qSeqSize;
    int64_t  blockSize;
    uint32_t maxBlockNumPerBatch;
    float    scaleValue;
    uint32_t nNumOfQInOneGroup;
    uint32_t actualLenDimsQ;
    uint32_t actualLenDimsKV;
    uint32_t outputLayout;
    uint32_t sparseMode;
    int64_t  preTokens;
    int64_t  nextTokens;
    uint32_t attentionMode;
    uint32_t returnSoftmaxLse;
    int64_t  sparseBlockSize;
    uint32_t sparseBlockCount;
    uint32_t sourceTableWidth;      // host: b1SourceTableWidth（原视图漏了这一项，导致后面两个字段错位）
    uint32_t isActualLenDimsNull;
    uint32_t isActualLenDimsKVNull;
};

struct AsuB1SplitKVParamsView {
    uint32_t s2;
    uint32_t accumOutSize;
    uint32_t logSumExpSize;
};

struct AsuB1SingleCoreParamsView {
    uint32_t usedCoreNum;
};

struct AsuB1TensorSizeView {
    uint32_t mmResUbSize;
    uint32_t bmm2ResUbSize;
};

struct AsuB1InnerSplitParamsView {
    uint32_t mBaseSize;
    uint32_t s2BaseSize;
};

struct AsuB1TilingView {
    AsuB1BaseParamsView       baseParams;
    AsuB1SplitKVParamsView    splitKVParams;
    AsuB1SingleCoreParamsView singleCoreParams;
    AsuB1TensorSizeView       singleCoreTensorSize;
    AsuB1InnerSplitParamsView innerSplitParams;
    uint64_t                  wsOffSoftmaxMax;   // 必须保留：少了它，下面所有字段整体错位 8 字节
    // FD（s2 切核）partial / lse 区在 user workspace 里的偏移（host: wsOffSlot）。
    uint64_t                  wsOffPartial;
    // 尾部三个 64b 字段必须与 host SfaOffloadOptTilingData 保持同序，否则前面的偏移全错。
    uint64_t                  offHostKvAddress;
    uint64_t                  offHostBlockCount;
    uint64_t                  offDstPad1;      // A3: destination rows (high 32 bits), row bytes (low 32 bits).
};
