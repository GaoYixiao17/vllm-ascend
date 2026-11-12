// SPDX-License-Identifier: Apache-2.0
// dht_lookup.h
//
// DHT 查找相关常量和数据结构（与原版一致，无 RDMA 依赖）

#ifndef DHT_LOOKUP_H
#define DHT_LOOKUP_H

#include <cstdint>

// ========== DHT 查找相关常量 ==========
static constexpr uint32_t kDhtTopBits = 12;
static constexpr uint32_t kDhtShift = 64 - kDhtTopBits;
static constexpr uint32_t kModelIdCount = 8;
static constexpr uint32_t kNsIdRange = 64;
static constexpr uint32_t kMaxPeerCount = 8;
static constexpr uint32_t kNsidMapSize = kModelIdCount * 2;

// ========== Pack 相关常量 ==========
static constexpr uint32_t kQpCount = 8;
static constexpr uint32_t kBlocksPerFlag = 64;
static constexpr uint32_t kMaxSlotsPerPq = 32;
static constexpr uint32_t kMaxPqCount = kMaxPeerCount * kQpCount;
// UCM SQE batch entry = 9 dwords = 36 bytes（见 KV语义接口定义 1.6 Batch Store）
static constexpr uint32_t kAddrPairSize = 36;
static constexpr uint32_t kDataBlockBatchHeaderSize = 64;
static constexpr uint32_t kDataBlockBatchSize = kDataBlockBatchHeaderSize + kBlocksPerFlag * kAddrPairSize;
static constexpr uint32_t kMaxChunkCount = 2048;
static constexpr uint32_t kMaxCoreNum = 40;
static constexpr uint64_t kSendBufAreaASize =
    static_cast<uint64_t>(kMaxCoreNum) * kMaxPqCount * kMaxSlotsPerPq * kDataBlockBatchSize;
static constexpr uint32_t kMaxMrCount = 16;

// ========== Wait kernel 相关常量 ==========
static constexpr uint64_t kFlagSlotSize = 80;
static constexpr uint32_t kFlagSlotStatusOffset = 14;
static constexpr uint16_t kFlagSlotMagic = 0xBEEF;

// UCM SQE opcode（见 KV语义接口定义 1.6 opcode 定义页签）
static constexpr uint8_t kOpBatchPut  = 0x45;  // Batch Store
static constexpr uint8_t kOpBatchGet  = 0x46;  // Batch Retrieve

static constexpr int kAsuKeyNsShift = 32;
static constexpr uint64_t kAsuKeyNsMask  = 0xFFFFFFFFULL;
static constexpr uint64_t kAsuKeyReqMask = 0xFFFFFFFFULL;

// ========== 数据结构 ==========

struct BatchMeta {
    int64_t  model_id;
    int64_t  pd_flag;
    int64_t  pn_flag;
};

#pragma pack(push, 1)
struct block_key {
    uint64_t key_low;
    uint16_t key_high;
    uint16_t reserve;
};
#pragma pack(pop)
static_assert(sizeof(block_key) == 12, "block_key must be 12 bytes");

#pragma pack(push, 1)
// UCM SQE Batch Entry（9 dwords = 36 bytes）
// 见 KV语义接口定义 1.6 Batch Store/Batch Retrieve 页签
struct addr_pair {
    uint32_t offset;          // dword[0]: Offset
    uint8_t  key[16];         // dword[1-4]: Key (16 bytes, 低字节对齐)
    uint64_t hbm_addr;        // dword[5-6]: Buffer Address (u64)
    uint32_t length_mrkey0;   // dword[7]: MR_KEY[0][31:24] | Length[23:0]
    uint32_t mrkey1_type;     // dword[8]: Type=0x40[31:24] | MR_KEY[3:1][23:0]
};
#pragma pack(pop)
static_assert(sizeof(addr_pair) == 36, "addr_pair must be 36 bytes (UCM batch entry)");

#pragma pack(push, 1)
// UCM SQE Header（16 dwords = 64 bytes）
// 见 KV语义接口定义 1.6 Batch Store/Batch Retrieve 页签
struct data_block_batch_header {
    uint32_t dword0;          // [0]   CID[31:16] | PSDT=0x3[15:14] | Rflag[13] | reserved[12:8] | Opcode[7:0]
    uint32_t nsid;            // [1]   KV NS ID
    uint32_t dtype_dspec;     // [2]   DTYPE | DSPEC
    uint32_t resp_addr_lo;    // [3]   Response Buffer Address (low 32)
    uint32_t resp_addr_hi;    // [4]   Response Buffer Address (high 32)
    uint32_t resp_mrkey;      // [5]   Response Buffer MR_Key
    uint32_t dptr_buf_lo;     // [6]   DPTR.buffer = 0 (fixed)
    uint32_t dptr_buf_hi;     // [7]   DPTR.buffer = 0 (fixed)
    uint32_t dptr_len;        // [8]   DPTR.length = Batch Number * 36
    uint32_t dptr_type;       // [9]   DPTR.Type=0x1[31:24] | reserved=0[23:0]
    uint32_t batch_num;       // [10]  reserved[31:16] | Batch Number[15:0]
    uint32_t lr_rsvd;         // [11]  LR[31] | reserved
    uint32_t rsvd[4];         // [12-15] reserved = 0
};
#pragma pack(pop)
static_assert(sizeof(data_block_batch_header) == 64, "data_block_batch_header must be 64 bytes");

struct PackIO {
    int64_t  block_id;
    int64_t  mr_id;
    int64_t  mr_offset;
    int64_t  storage_offset;
    int64_t  block_length;
};

struct PerCoreAreaACounts {
    uint32_t counts[kMaxPqCount];
};
static_assert(sizeof(PerCoreAreaACounts) == 256, "PerCoreAreaACounts must be 256 bytes");

struct GlobalPackMeta {
    uint32_t totalChunkCount;
    uint32_t pqCount;
    uint32_t pad_[2];
};

struct PqSendInfo {
    uint32_t peerRankId;
    uint32_t qpIdx;
};

static constexpr uint32_t kDefaultQuietInterval = 8;

// ========== AscendC Dump Workspace ==========
static constexpr uint32_t kDumpCoreCount = 75;
static constexpr uint64_t kDumpUintSize  = 1ULL * 1024 * 1024;
static constexpr uint64_t kDumpWorkspaceSize = static_cast<uint64_t>(kDumpCoreCount) * kDumpUintSize;

// ========== Kernel 内部性能计时 ==========
static constexpr uint32_t kTimestampSlotCount = 10;

static constexpr uint32_t kTsIdxPhase1Init             = 0;
static constexpr uint32_t kTsIdxPhase1DedupLookupWrite  = 1;
static constexpr uint32_t kTsIdxPhase1WriteAreaACounts  = 2;
static constexpr uint32_t kTsIdxPhase1DcciFlush         = 3;
static constexpr uint32_t kTsIdxPipeBarrier              = 4;
static constexpr uint32_t kTsIdxPhase2ReadCounts         = 5;
static constexpr uint32_t kTsIdxPhase2Core0WriteMeta     = 6;
static constexpr uint32_t kTsIdxPhase2RdmaSend           = 7;
static constexpr uint32_t kTsIdxPhase2RdmaQuiet          = 8;
static constexpr uint32_t kTsIdxSpare                    = 9;

static constexpr const char* kTsLabel[kTimestampSlotCount] = {
    "Phase1Init",
    "Phase1DedupLookupWrite",
    "Phase1WriteAreaACounts",
    "Phase1DcciFlush",
    "PipeBarrier",
    "Phase2ReadCounts",
    "Phase2Core0WriteMeta",
    "Phase2RdmaSend",
    "Phase2RdmaQuiet",
    "Spare",
};

// ========== extern "C" kernel 声明 ==========
#ifndef __CCE_KERNEL_MODE__

#ifdef __cplusplus
extern "C" {
#endif

#ifdef __bisheng__
extern "C" __global__ __aicore__ void dht_lookup_kernel(__gm__ uint8_t* tilingBuf);
#else
#endif

void npu_mock_placeholder_async(void* stream,
                                 uint64_t addr,
                                 uint32_t elemCount,
                                 uint32_t blockNum);

void npu_dht_lookup_async(void* stream, uint32_t blockNum, uint8_t* tilingBuf);

void npu_aiv_wait_async(void* stream, uint8_t* flagBuf,
                         uint32_t stripeId, uint32_t flagCount,
                         uint32_t waitAivCount, uint32_t maxFlagsPerStripe,
                         uint8_t* dumpBuf);

#ifdef __cplusplus
}
#endif

#endif

#endif
