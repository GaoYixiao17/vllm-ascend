// SPDX-License-Identifier: Apache-2.0
// get_put_batch.cpp
//
// UB 版 GetPutBatch Kernel：将 npu_rdma::NpuRdmaSend 替换为 NIDS UdmaSendWithImm +
// UdmaQuiet。核心变化：
//   1. #include "device/udma_ops.h" 替代 npu_rdma_ops.h
//   2. Phase 2 SEND 改为 UdmaSendWithImm(info, peerIdx, qpIdx, srcAddr, tokenId, size, immQid)
//      + UdmaQuiet(info, peerIdx, qpIdx, 0)
//   3. 移除 TPipe/TBuf（UdmaSendWithImm 是纯 GM 数据面操作，不需要 UB 局部内存）
//   4. DCCI flush 由 UdmaSendWithImm 内部完成，不再单独调用 npu_rdma::dcci_cachelines

#include "kernel_operator.h"
#include "get_put_batch_common.h"
#include "dht_lookup.h"
#include "hash_table_ops.h"
// NIDS UB UDMA 原语（header-only，CCE inline）
#include "device/udma_ops.h"
#include "host_device/ub_internal_types.h"

using namespace AscendC;

namespace {

// DHT 原代码
__aicore__ inline uint64_t Rotl64(uint64_t v, uint32_t n)
{
    return (v << n) | (v >> (64 - n));
}

__aicore__ inline uint32_t ReadLE32(const void *p)
{
    const uint8_t *b = static_cast<const uint8_t *>(p);
    return static_cast<uint32_t>(b[0]) |
           (static_cast<uint32_t>(b[1]) << 8) |
           (static_cast<uint32_t>(b[2]) << 16) |
           (static_cast<uint32_t>(b[3]) << 24);
}

__aicore__ inline uint64_t ReadLE64(const void *p)
{
    const uint8_t *b = static_cast<const uint8_t *>(p);
    return static_cast<uint64_t>(b[0]) |
           (static_cast<uint64_t>(b[1]) << 8) |
           (static_cast<uint64_t>(b[2]) << 16) |
           (static_cast<uint64_t>(b[3]) << 24) |
           (static_cast<uint64_t>(b[4]) << 32) |
           (static_cast<uint64_t>(b[5]) << 40) |
           (static_cast<uint64_t>(b[6]) << 48) |
           (static_cast<uint64_t>(b[7]) << 56);
}

__aicore__ uint64_t Xxh3_64bits_8byte(uint64_t key)
{
    constexpr uint64_t PRIME_MX2 = 0x9FB21C651E98DF25ULL;
    const uint8_t kSecret8_23[16] = {
        0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
        0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb,
    };
    uint32_t input1 = ReadLE32(&key);
    uint32_t input2 = ReadLE32(reinterpret_cast<const uint8_t *>(&key) + 4);
    uint64_t input64 = static_cast<uint64_t>(input2) +
                       (static_cast<uint64_t>(input1) << 32);
    uint64_t bitflip = ReadLE64(kSecret8_23) ^ ReadLE64(kSecret8_23 + 8);
    uint64_t keyed = input64 ^ bitflip;
    keyed ^= Rotl64(keyed, 49) ^ Rotl64(keyed, 24);
    keyed *= PRIME_MX2;
    keyed ^= (keyed >> 35) + 8;
    keyed *= PRIME_MX2;
    keyed ^= (keyed >> 28);
    return keyed;
}

__aicore__ inline uint64_t AlignUp(uint64_t v, uint64_t align)
{
    return (v + align - 1) & ~(align - 1);
}

// UCM SQE FillBatchHeader — 按 KV语义接口定义 1.6 Batch Store/Retrieve 格式填写
// 见 xlsx "Batch Store" / "Batch Retrieve" 页签
__aicore__ void FillBatchHeader(__gm__ uint8_t *batchBase,
                                 uint64_t taskId,
                                 uint32_t nsid,
                                 uint32_t addrNum,
                                 uint64_t responseAddr,
                                 uint32_t responseMrKey,
                                 uint8_t opcode)
{
    // 清零整个 header
    for (uint32_t i = 0; i < kDataBlockBatchHeaderSize / sizeof(uint64_t); ++i) {
        *reinterpret_cast<__gm__ uint64_t *>(batchBase + i * 8) = 0;
    }
    __gm__ uint32_t *dw = reinterpret_cast<__gm__ uint32_t *>(batchBase);
    // dword[0]: CID[31:16] | PSDT=0x3[15:14] | Rflag=1[13] | reserved[12:8] | Opcode[7:0]
    // CID = taskId 低 16 位
    const uint16_t cid = static_cast<uint16_t>(taskId & 0xFFFFU);
    dw[0] = (static_cast<uint32_t>(cid) << 16)
          | (0x3U << 14)         // PSDT = 0x3 (固定填1)
          | (1U << 13)           // Rflag = 1 (RDMA Write 回复)
          | static_cast<uint32_t>(opcode);
    // dword[1]: KV NS ID
    dw[1] = nsid;
    // dword[2]: DTYPE | DSPEC = 0 (当前不使用多流)
    dw[2] = 0;
    // dword[3-4]: Response Buffer Address (u64)
    dw[3] = static_cast<uint32_t>(responseAddr & 0xFFFFFFFFU);
    dw[4] = static_cast<uint32_t>(responseAddr >> 32);
    // dword[5]: Response Buffer MR_Key
    dw[5] = responseMrKey;
    // dword[6-7]: DPTR.buffer = 0 (固定)
    dw[6] = 0;
    dw[7] = 0;
    // dword[8]: DPTR.length = Batch Number * 36
    dw[8] = addrNum * kAddrPairSize;
    // dword[9]: DPTR.Type=0x1[31:24] | reserved=0[23:0]
    dw[9] = (0x1U << 24);
    // dword[10]: Batch Number[15:0]
    dw[10] = static_cast<uint32_t>(addrNum);
    // dword[11-15]: 0 (已清零)
}
// UCM SQE FillBatchHeader END

enum class StripeState : int32_t { FREE = 0, RESERVED = 1, SUBMITTED = 2, ERROR = 3 };

enum DescriptorWord : uint32_t {
    DESC_TASK_ID = 0,
    DESC_MODEL_ID,
    DESC_PD_FLAG,
    DESC_MR_IDS_ADDR,
    DESC_BLOCK_IDS_ADDR,
    DESC_MR_OFFSETS_ADDR,
    DESC_STORAGE_OFFSETS_ADDR,
    DESC_BLOCK_LENGTHS_ADDR,
    DESC_BATCH_SIZE,
    DESC_STRIPE_ID,
    DESC_OPCODE,
    DESC_WORDS
};

struct PackAndSendArgs {
    uint32_t IOnums;
    uint8_t opcode;
    uint64_t blockIds;
    uint32_t modelId;
    uint32_t pdFlag;
    uint64_t taskId;
    uint32_t phase1CoreNum;
    uint32_t quietInterval;
    uint32_t stripeId;
    uint32_t maxFlagsPerStripe;
    uint64_t peerCount;
    // UB 核心：UdmaAivInfo device 地址
    uint64_t aivInfoAddr;
    // 三段式协商 controlId
    uint32_t controlId;
    // staging buffer 的 UB tokenId
    uint32_t stagingTokenId;
    // DHT Pack GM buffer 地址
    uint64_t cacheAddrTableAddr;
    uint64_t remoteKeyTableAddr;
    uint64_t nsidMapAddr;
    uint64_t sendBufAreaAAddr;
    uint64_t areaACountsAddr;
    uint64_t globalPackMetaAddr;
    uint64_t pqSendInfoAddr;
    uint64_t dumpWorkspaceAddr;
    uint64_t flagBufAddr;
    // flag buffer 的远端 rkey（server 用此 RDMA Write CQE 回复到 flagBufAddr）
    uint32_t flagBufRkey;
};

class GetPutBatchKernel {
public:
    __aicore__ inline GetPutBatchKernel() {}

    template <typename TilingData>
    __aicore__ inline void Init(
        GM_ADDR taskId, GM_ADDR modelId, GM_ADDR pdFlag,
        GM_ADDR ioNums, GM_ADDR opcode, GM_ADDR mrIds, GM_ADDR blockIds,
        GM_ADDR mrOffsets, GM_ADDR storageOffsets, GM_ADDR blockLengths,
        GM_ADDR hashTable, GM_ADDR errorCode, const TilingData &tilingData)
    {
        mrIdsAddr_ = mrIds;
        blockIdsAddr_ = blockIds;
        mrOffsetsAddr_ = mrOffsets;
        storageOffsetsAddr_ = storageOffsets;
        blockLengthsAddr_ = blockLengths;
        errorCodeAddr_ = errorCode;
        batchSize_ = tilingData.batch_size;
        phase1CoreNum_ = tilingData.phase1_core_num;
        quietInterval_ = tilingData.quiet_interval;
        maxFlagsPerStripe_ = tilingData.max_flags_per_stripe;
        peerCount_ = tilingData.peer_count;
        resourceReady_ = tilingData.resource_ready;
        stripeStatesAddr_ = tilingData.stripe_states_addr;
        stripeCount_ = tilingData.stripe_count;
        sendBufAddr_ = tilingData.send_buf_addr;
        sendBufBytes_ = tilingData.send_buf_bytes;
        cacheAddrTableAddr_ = tilingData.cache_addr_table_addr;
        remoteKeyTableAddr_ = tilingData.remote_key_table_addr;
        nsidMapAddr_ = tilingData.nsid_map_addr;
        sendBufAreaAAddr_ = tilingData.send_buf_area_a_addr;
        areaACountsAddr_ = tilingData.area_a_counts_addr;
        globalPackMetaAddr_ = tilingData.global_pack_meta_addr;
        pqSendInfoAddr_ = tilingData.pq_send_info_addr;
        dumpWorkspaceAddr_ = tilingData.dump_workspace_addr;
        flagBufAddr_ = tilingData.flag_buf_addr;
        flagBufRkey_ = tilingData.flag_buf_rkey;
        // UB 新增字段
        aivInfoAddr_ = tilingData.aiv_info_addr;
        controlId_ = tilingData.control_id;
        stagingTokenId_ = tilingData.staging_token_id;
        // 单边 URMA 读/写字段
        singleSidedEnabled_ = tilingData.single_sided_enabled;
        rdmaReadBlockSize_ = tilingData.rdma_read_block_size;
        rdmaWriteBlockSize_ = tilingData.rdma_write_block_size;
        // key→remoteOffset hash 表
        // ⚠️ hash 表 device VA 必须取自 kernel 参数 hashTable（aclnn runtime 直接从
        // device tensor 填充），不能用 tilingData.hash_table_addr——后者来自
        // tiling 阶段 GetInputTensor()->GetData<int64_t>()，可能返回 host staging
        // 指针而非 device VA，导致 kernel Put 写到错误地址、host 读不到。
        // 容量仍是 host 侧可计算的标量，从 tiling 读取无 device/host 指针歧义。
        hashTableAddr_ = reinterpret_cast<uint64_t>(hashTable);
        hashTableCapacity_ = tilingData.hash_table_capacity;
        // batch post SQE 数量（0=用路径默认值 GET=32/PUT=128）
        batchN_ = tilingData.batch_n;
        coreId_ = GetBlockIdx();
        coreNum_ = GetBlockNum();

        taskIdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(taskId), 1);
        modelIdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(modelId), 1);
        pdFlagGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(pdFlag), 1);
        ioNumsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(ioNums), 1);
        opcodeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(opcode), 1);
        blockLengthsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int64_t *>(blockLengths), batchSize_);
    }

    __aicore__ inline void WriteEarlyDiag(uint32_t diagCode, uint32_t extra0 = 0, uint32_t extra1 = 0)
    {
        if (coreId_ == 0 && dumpWorkspaceAddr_ != 0) {
            __gm__ uint32_t* dump =
                reinterpret_cast<__gm__ uint32_t*>(dumpWorkspaceAddr_);
            dump[0] = diagCode;           // early diag code
            dump[1] = coreId_;            // coreId
            dump[2] = coreNum_;           // coreNum
            dump[3] = resourceReady_;     // resourceReady
            dump[4] = extra0;
            dump[5] = extra1;
            dump[52] = 0xCAFE0000u;       // magic: early diag (moved from dump[31] to avoid u64 overlap)
        }
    }

    __aicore__ inline void Process()
    {
        // 路径诊断：用不同的 error_code 值区分提前返回路径
        // -5  = SubmitUbSend 失败（UB send 错误）
        // -51 = DHT batch send 路径要求单核（单边路径允许 blockDim>1）
        // -52 = resourceReady == 0
        // -53 = 参数校验失败
        // -54 = ValidateOwnedKeys 失败
        // -55 = AcquireStripe 失败
        // -56 = PackDescriptor 失败
        // -57 = SubmitUbSend 返回 false（内部诊断应已写入）
        // 注意：只有 core 0 写 -5 默认值。若所有核都写 -5，多核并行时非 core 0 的
        // -5 会在 core 0 的成功值（0/firstErr）之后覆盖 error_code（共享 GM 地址），
        // 导致 host 读到 -5 而非 0。具体错误路径（-52/-53/...）各自显式写 error_code，
        // -5 仅 core 0 作兜底默认值。
        if (coreId_ == 0) {
            get_put_batch_kernel::WriteErrorCode(errorCodeAddr_, get_put_batch_kernel::ErrorCode::ERR_INTERNAL);
        }
        if (resourceReady_ == 0) {
            // 所有核都写 -52（幂等）：若只让 core 0 写 -52 而其他核保留第 264 行
            // 的 -5 默认值，多核并行时非 core 0 的 -5 写入可能在 core 0 的 -52
            // 之后覆盖 error_code，导致 host 读到 -5 而非 -52。
            AscendC::GlobalTensor<int32_t> ec;
            ec.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(errorCodeAddr_), 1);
            ec.SetValue(0, -52);
            if (coreId_ == 0) {
                WriteEarlyDiag(0xE002);
            }
            return;
        }
        const int64_t ioNums = ioNumsGm_.GetValue(0);
        const int64_t opcode = opcodeGm_.GetValue(0);
        if (batchSize_ == 0 || stripeCount_ == 0 ||
            phase1CoreNum_ == 0 || maxFlagsPerStripe_ == 0 || peerCount_ == 0 ||
            ioNums <= 0 || ioNums > batchSize_ ||
            (opcode != static_cast<int64_t>(get_put_batch_kernel::Opcode::GET) &&
             opcode != static_cast<int64_t>(get_put_batch_kernel::Opcode::PUT))) {
            if (coreId_ == 0) {
                AscendC::GlobalTensor<int32_t> ec;
                ec.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(errorCodeAddr_), 1);
                ec.SetValue(0, -53);
                WriteEarlyDiag(0xE003, static_cast<uint32_t>(ioNums), static_cast<uint32_t>(opcode));
            }
            return;
        }
        ioNums_ = static_cast<uint32_t>(ioNums);
        opcode_ = static_cast<uint8_t>(opcode);

        // ── 单边 URMA 路径分发（支持多核并行：core c 处理 IO [c, c+coreNum, ...)）──
        // single_sided_enabled=1 时，GET 走 UdmaGet 直读 server 数据区，
        // PUT 走 UdmaPut 直写 server 数据区，不组 TaskDesc、不依赖 server dispatcher。
        // single_sided_enabled=0 时 fallback 到原 DHT batch send 路径（仅 core 0）。
        if (singleSidedEnabled_ != 0) {
            if (opcode_ == static_cast<uint8_t>(get_put_batch_kernel::Opcode::GET)) {
                DoSingleSidedRead();
                return;
            }
            if (opcode_ == static_cast<uint8_t>(get_put_batch_kernel::Opcode::PUT)) {
                DoSingleSidedWrite();
                return;
            }
        }

        // ── DHT batch send 路径：仅 core 0 执行（多核协调未验证）──
        // blockDim=8 时非 core 0 直接返回；core 0 单独走 DHT 路径。
        if (coreId_ != 0) {
            return;
        }

        if (!ValidateOwnedKeys()) {
            AscendC::GlobalTensor<int32_t> ec;
            ec.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(errorCodeAddr_), 1);
            ec.SetValue(0, -54);
            WriteEarlyDiag(0xE004);
            return;
        }
        if (!AcquireStripe()) {
            AscendC::GlobalTensor<int32_t> ec;
            ec.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(errorCodeAddr_), 1);
            ec.SetValue(0, -55);
            WriteEarlyDiag(0xE005);
            return;
        }
        if (!PackDescriptor()) {
            SetStripeState(StripeState::FREE);
            AscendC::GlobalTensor<int32_t> ec;
            ec.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(errorCodeAddr_), 1);
            ec.SetValue(0, -56);
            WriteEarlyDiag(0xE006);
            return;
        }
        if (!SubmitUbSend()) {
            SetStripeState(StripeState::ERROR);
            AscendC::GlobalTensor<int32_t> ec;
            ec.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(errorCodeAddr_), 1);
            ec.SetValue(0, -57);
            // SubmitUbSend() 内部已写 0xDEADBEEF magic UB 诊断到 dump workspace
            // 不调用 WriteEarlyDiag 以避免覆写内部诊断
            return;
        }
        SetStripeState(StripeState::SUBMITTED);
        Finish(get_put_batch_kernel::ErrorCode::SUCCESS);
    }

private:
    __aicore__ inline bool ValidateOwnedKeys()
    {
        for (uint32_t key = coreId_; key < ioNums_; key += coreNum_) {
            if (blockLengthsGm_.GetValue(key) < 0) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline bool AcquireStripe()
    {
        stripeStatesGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t *>(stripeStatesAddr_), stripeCount_);

        const uint64_t taskId = static_cast<uint64_t>(taskIdGm_.GetValue(0));
        const uint32_t preferred = static_cast<uint32_t>(taskId % stripeCount_);
        for (uint32_t probe = 0; probe < stripeCount_; ++probe) {
            const uint32_t index = (preferred + probe) % stripeCount_;
            if (stripeStatesGm_.GetValue(index) == static_cast<int32_t>(StripeState::FREE)) {
                stripeStatesGm_.SetValue(index, static_cast<int32_t>(StripeState::RESERVED));
                stripeId_ = index;
                return true;
            }
        }
        return false;
    }

    __aicore__ inline bool PackDescriptor()
    {
        const uint64_t bytesPerStripe = DESC_WORDS * sizeof(uint64_t);
        const uint64_t offset = static_cast<uint64_t>(stripeId_) * bytesPerStripe;
        if (offset + bytesPerStripe > sendBufBytes_) {
            return false;
        }
        descriptorGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint64_t *>(sendBufAddr_),
            stripeCount_ * DESC_WORDS);
        const uint32_t base = stripeId_ * DESC_WORDS;
        descriptorGm_.SetValue(base + DESC_TASK_ID, static_cast<uint64_t>(taskIdGm_.GetValue(0)));
        descriptorGm_.SetValue(base + DESC_MODEL_ID, static_cast<uint64_t>(modelIdGm_.GetValue(0)));
        descriptorGm_.SetValue(base + DESC_PD_FLAG, static_cast<uint64_t>(pdFlagGm_.GetValue(0)));
        descriptorGm_.SetValue(base + DESC_MR_IDS_ADDR, reinterpret_cast<uint64_t>(mrIdsAddr_));
        descriptorGm_.SetValue(base + DESC_BLOCK_IDS_ADDR, reinterpret_cast<uint64_t>(blockIdsAddr_));
        descriptorGm_.SetValue(base + DESC_MR_OFFSETS_ADDR, reinterpret_cast<uint64_t>(mrOffsetsAddr_));
        descriptorGm_.SetValue(base + DESC_STORAGE_OFFSETS_ADDR, reinterpret_cast<uint64_t>(storageOffsetsAddr_));
        descriptorGm_.SetValue(base + DESC_BLOCK_LENGTHS_ADDR, reinterpret_cast<uint64_t>(blockLengthsAddr_));
        descriptorGm_.SetValue(base + DESC_BATCH_SIZE, ioNums_);
        descriptorGm_.SetValue(base + DESC_STRIPE_ID, stripeId_);
        descriptorGm_.SetValue(base + DESC_OPCODE, opcode_);
        return true;
    }

    __aicore__ inline bool SubmitUbSend()
    {
        PackAndSendArgs args{};
        args.IOnums = ioNums_;
        args.opcode = opcode_;
        args.blockIds = reinterpret_cast<uint64_t>(blockIdsAddr_);
        args.modelId = static_cast<uint32_t>(modelIdGm_.GetValue(0));
        args.pdFlag = static_cast<uint32_t>(pdFlagGm_.GetValue(0));
        args.taskId = static_cast<uint64_t>(taskIdGm_.GetValue(0));
        args.phase1CoreNum = phase1CoreNum_;
        args.quietInterval = quietInterval_;
        args.stripeId = stripeId_;
        args.maxFlagsPerStripe = maxFlagsPerStripe_;
        args.peerCount = peerCount_;
        args.aivInfoAddr = aivInfoAddr_;
        args.controlId = controlId_;
        args.stagingTokenId = stagingTokenId_;
        args.cacheAddrTableAddr = cacheAddrTableAddr_;
        args.remoteKeyTableAddr = remoteKeyTableAddr_;
        args.nsidMapAddr = nsidMapAddr_;
        args.sendBufAreaAAddr = sendBufAreaAAddr_;
        args.areaACountsAddr = areaACountsAddr_;
        args.globalPackMetaAddr = globalPackMetaAddr_;
        args.pqSendInfoAddr = pqSendInfoAddr_;
        args.dumpWorkspaceAddr = dumpWorkspaceAddr_;
        args.flagBufAddr = flagBufAddr_;
        args.flagBufRkey = flagBufRkey_;

        // DHT Process
        uint32_t keyCount = args.IOnums;
        uint32_t phase1CoreNum = args.phase1CoreNum;
        uint32_t stripeId = args.stripeId;
        uint32_t maxFlagsPerStripe = args.maxFlagsPerStripe;
        uint8_t opcode = args.opcode;
        uint32_t peerCount = static_cast<uint32_t>(args.peerCount);
        // 实际每 peer 的 QP 数：直接读 UdmaAivInfo（device GM 侧权威值）。
        // ⚠️ 修复历史越界 bug：此前硬编码 kQpCount=8，但 client 实际建链 qpNum=1，
        //    导致 pqSendInfos[pqIdx].qpIdx≥1 时 SegEntry/WqEntry/ScqEntry
        //    按 peerIdx*qpNum+qpIdx 索引越界 → AICORE abnormal → 507035。
        const __gm__ umc::comm::UdmaAivInfo* aivQpInfo =
            reinterpret_cast<const __gm__ umc::comm::UdmaAivInfo*>(args.aivInfoAddr);
        const uint32_t aivQpNum = (aivQpInfo != nullptr && aivQpInfo->qpNum != 0)
            ? aivQpInfo->qpNum : 1u;
        uint32_t pqCount = peerCount * aivQpNum;
        uint32_t coreId = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        if (coreNum == 0) {
            coreNum = 1;
        }

        uint32_t segLen = (keyCount + phase1CoreNum - 1) / phase1CoreNum;
        uint32_t slotsPerPq = (segLen + kBlocksPerFlag - 1) / kBlocksPerFlag;
        if (slotsPerPq == 0) {
            slotsPerPq = 1;
        }
        if (slotsPerPq > kMaxSlotsPerPq) {
            slotsPerPq = kMaxSlotsPerPq;
        }

        // ==================== Phase 1: DHT Lookup + Pack ====================
        if (coreId < phase1CoreNum) {
            uint32_t start = coreId * segLen;
            uint32_t end = start + segLen;
            if (end > keyCount) {
                end = keyCount;
            }
            __gm__ const int64_t *keys =
                reinterpret_cast<__gm__ const int64_t *>(blockIdsAddr_);
            __gm__ const int64_t *mrIds =
                reinterpret_cast<__gm__ const int64_t *>(mrIdsAddr_);
            __gm__ const int64_t *mrOffsets =
                reinterpret_cast<__gm__ const int64_t *>(mrOffsetsAddr_);
            __gm__ const int64_t *storageOffsets =
                reinterpret_cast<__gm__ const int64_t *>(storageOffsetsAddr_);
            __gm__ const int64_t *blockLengths =
                reinterpret_cast<__gm__ const int64_t *>(blockLengthsAddr_);
            __gm__ const uint64_t *cacheAddrTable =
                reinterpret_cast<__gm__ const uint64_t *>(args.cacheAddrTableAddr);
            __gm__ const uint32_t *remoteKeyTable =
                reinterpret_cast<__gm__ const uint32_t *>(args.remoteKeyTableAddr);
            __gm__ uint8_t *sendBufAreaA =
                reinterpret_cast<__gm__ uint8_t *>(args.sendBufAreaAAddr);
            __gm__ PerCoreAreaACounts *areaACounts =
                reinterpret_cast<__gm__ PerCoreAreaACounts *>(args.areaACountsAddr);

            uint64_t localCacheAddr[kMaxMrCount];
            uint32_t localRemoteKey[kMaxMrCount];
            for (uint32_t m = 0; m < kMaxMrCount; ++m) {
                localCacheAddr[m] = cacheAddrTable[m];
                localRemoteKey[m] = remoteKeyTable[m];
            }
            uint32_t localCounts[kMaxPqCount];
            for (uint32_t pq = 0; pq < kMaxPqCount; ++pq) {
                localCounts[pq] = 0;
            }

            int64_t prevKey = 0;
            bool firstKey = true;
            uint32_t cachedPeer = 0;
            uint32_t cachedQp = 0;
            for (uint32_t i = start; i < end; ++i) {
                int64_t currentKey = keys[i];
                if (firstKey || currentKey != prevKey) {
                    uint64_t reqHash = Xxh3_64bits_8byte(static_cast<uint64_t>(currentKey));
                    cachedPeer = peerCount > 1
                        ? static_cast<uint32_t>(reqHash >> kDhtShift) % peerCount
                        : 0;
                    cachedQp = static_cast<uint32_t>(reqHash) % aivQpNum;
                    prevKey = currentKey;
                    firstKey = false;
                }
                uint32_t pqIdx = cachedPeer * aivQpNum + cachedQp;
                if (pqIdx >= kMaxPqCount) {
                    pqIdx = 0;
                }
                uint32_t slotSeq = localCounts[pqIdx] / kBlocksPerFlag;
                if (slotSeq >= slotsPerPq) {
                    continue;
                }
                uint32_t offsetInSlot = localCounts[pqIdx] % kBlocksPerFlag;
                uint32_t mrIdx = static_cast<uint32_t>(mrIds[i]);
                if (mrIdx >= kMaxMrCount) {
                    continue;
                }
                uint64_t hbmAddr = localCacheAddr[mrIdx] +
                                   static_cast<uint64_t>(mrOffsets[i]);
                // UCM SQE Batch Entry (9 dwords = 36 bytes)
                // dword[0]: Offset
                // dword[1-4]: Key (16 bytes, 低字节对齐)
                // dword[5-6]: Buffer Address (u64)
                // dword[7]: MR_KEY[0][31:24] | Length[23:0]
                // dword[8]: Type=0x40[31:24] | MR_KEY[3:1][23:0]
                uint32_t entryDw[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
                entryDw[0] = static_cast<uint32_t>(storageOffsets[i]);
                // Key: currentKey (int64_t) 放入 16 字节 key 区域低 8 字节，高 8 字节填 0
                {
                    uint64_t keyLo = static_cast<uint64_t>(currentKey);
                    entryDw[1] = static_cast<uint32_t>(keyLo & 0xFFFFFFFFU);
                    entryDw[2] = static_cast<uint32_t>(keyLo >> 32);
                    // entryDw[3], entryDw[4] = 0 (已初始化)
                }
                // Buffer Address
                entryDw[5] = static_cast<uint32_t>(hbmAddr & 0xFFFFFFFFU);
                entryDw[6] = static_cast<uint32_t>(hbmAddr >> 32);
                // Length (24-bit) | MR_KEY[0] (8-bit)
                uint32_t length = static_cast<uint32_t>(blockLengths[i]) & 0x00FFFFFFU;
                uint32_t mrKey = localRemoteKey[mrIdx];
                entryDw[7] = (mrKey & 0xFFU) << 24 | length;
                // Type=0x40 (Standard) | MR_KEY[3:1]
                entryDw[8] = (0x40U << 24) | ((mrKey >> 8) & 0x00FFFFFFU);

                uint64_t areaAChunkOffset =
                    static_cast<uint64_t>(coreId * pqCount * slotsPerPq +
                                          pqIdx * slotsPerPq + slotSeq) *
                    kDataBlockBatchSize;
                if (areaAChunkOffset + kDataBlockBatchHeaderSize +
                    static_cast<uint64_t>(offsetInSlot) * kAddrPairSize +
                    kAddrPairSize > kSendBufAreaASize) {
                    continue;
                }
                __gm__ uint32_t *dst32 = reinterpret_cast<__gm__ uint32_t *>(
                    sendBufAreaA + areaAChunkOffset + kDataBlockBatchHeaderSize +
                    static_cast<uint64_t>(offsetInSlot) * kAddrPairSize);
                for (uint32_t d = 0; d < 9; ++d) {
                    dst32[d] = entryDw[d];
                }
                localCounts[pqIdx] += 1;
            }

            // 填写 batch header 和 flag slot 地址
            const uint64_t stripeSize =
                static_cast<uint64_t>(maxFlagsPerStripe) * kFlagSlotSize;
            const uint64_t stripeBase = args.flagBufAddr +
                static_cast<uint64_t>(stripeId) * stripeSize;
            __gm__ const uint32_t *nsidMap =
                reinterpret_cast<__gm__ const uint32_t *>(args.nsidMapAddr);
            uint32_t modelId = static_cast<uint32_t>(modelIdGm_.GetValue(0));
            uint32_t pdFlag = static_cast<uint32_t>(pdFlagGm_.GetValue(0));
            uint32_t nsid = nsidMap[modelId * 2 + pdFlag];
            uint32_t maxPackNum = (keyCount + kBlocksPerFlag - 1) / kBlocksPerFlag;
            uint32_t curFlagIndex = coreId * peerCount * maxPackNum;
            for (uint32_t peerIdx = 0; peerIdx < peerCount; ++peerIdx) {
                for (uint32_t qidx = 0; qidx < aivQpNum; ++qidx) {
                    uint32_t pq = peerIdx * aivQpNum + qidx;
                    uint32_t totalCnt = localCounts[pq];
                    if (totalCnt == 0) {
                        continue;
                    }
                    uint64_t flagSlotAddr = stripeBase +
                        static_cast<uint64_t>(curFlagIndex) * kFlagSlotSize;
                    uint32_t numSlots =
                        (totalCnt + kBlocksPerFlag - 1) / kBlocksPerFlag;
                    for (uint32_t s = 0; s < numSlots; ++s) {
                        uint32_t addrNum = s < numSlots - 1
                            ? kBlocksPerFlag
                            : totalCnt - s * kBlocksPerFlag;
                        uint64_t off = static_cast<uint64_t>(
                            coreId * pqCount * slotsPerPq + pq * slotsPerPq + s) *
                            kDataBlockBatchSize;
                        FillBatchHeader(sendBufAreaA + off,
                                        static_cast<uint64_t>(taskIdGm_.GetValue(0)),
                                        nsid, addrNum,
                                        flagSlotAddr, args.flagBufRkey, opcode);
                    }
                    curFlagIndex += 1;
                }
            }

            // 写 per-core 计数并 DCCI flush
            __gm__ PerCoreAreaACounts *myCounts = &areaACounts[coreId];
            for (uint32_t pq = 0; pq < kMaxPqCount; ++pq) {
                myCounts->counts[pq] = pq < pqCount ? localCounts[pq] : 0;
            }
            // DCCI flush Area A counts — 使用 NIDS UDMA 的 DCCI 内联实现
#if defined(UMC_UDMA_REAL_IMPL) && UMC_UDMA_REAL_IMPL && (defined(__CCE__) || defined(__CCE_AICORE__))
            umc::udma::detail::DcciCachelines(
                reinterpret_cast<__gm__ uint8_t *>(myCounts),
                sizeof(PerCoreAreaACounts));
#endif
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        // ==================== Cross-core sync ====================
        AscendC::PipeBarrier<PIPE_ALL>();

        // ==================== Phase 2: UdmaSendWithImm ====================
        // 获取 UdmaAivInfo 指针（device GM 侧）
        const __gm__ umc::comm::UdmaAivInfo* aivInfo =
            reinterpret_cast<const __gm__ umc::comm::UdmaAivInfo*>(args.aivInfoAddr);

        uint32_t ubRetAccum = 0;
        // Phase 2：每个核负责一组 QP。当 blockDim >= aivQpNum 时，核 i 处理 QP i
        //（原逻辑）；当 blockDim < aivQpNum 时（如 blockDim=1），单核循环处理所有
        // QP，避免 QP 1-7 被静默跳过。
        uint32_t qpStart = coreId;
        uint32_t qpStep  = (coreNum >= aivQpNum) ? coreNum : 1;
        for (uint32_t myQpIdx = qpStart; myQpIdx < aivQpNum; myQpIdx += qpStep) {
            __gm__ const PerCoreAreaACounts *areaACounts =
                reinterpret_cast<__gm__ const PerCoreAreaACounts *>(args.areaACountsAddr);
            __gm__ uint8_t *sendBufAreaA =
                reinterpret_cast<__gm__ uint8_t *>(args.sendBufAreaAAddr);
            __gm__ PqSendInfo *pqSendInfos =
                reinterpret_cast<__gm__ PqSendInfo *>(args.pqSendInfoAddr);

            // 不再需要 TPipe/TBuf —— UdmaSendWithImm 是纯 GM 操作
            // 不再需要 npu_rdma::GetRdmaInfo —— 直接用 aivInfo 指针

            for (uint32_t peerIdx = 0; peerIdx < peerCount; ++peerIdx) {
                for (uint32_t coreIdx = 0; coreIdx < phase1CoreNum; ++coreIdx) {
                    uint32_t pqIdx = peerIdx * aivQpNum + myQpIdx;
                    uint32_t cnt = areaACounts[coreIdx].counts[pqIdx];
                    if (cnt == 0) {
                        continue;
                    }
                    uint32_t numSlots =
                        (cnt + kBlocksPerFlag - 1) / kBlocksPerFlag;
                    for (uint32_t s = 0; s < numSlots; ++s) {
                        uint64_t slotOffset = static_cast<uint64_t>(
                            coreIdx * pqCount * slotsPerPq +
                            pqIdx * slotsPerPq + s) * kDataBlockBatchSize;
                        __gm__ uint8_t *slotBase = sendBufAreaA + slotOffset;
                        uint32_t peerRankId = pqSendInfos[pqIdx].peerRankId;
                        uint32_t qpIdxVal = pqSendInfos[pqIdx].qpIdx;

                        // 计算本 slot 的实际 addrNum（最后一个 slot 可能不满）
                        uint32_t addrNum = (s < numSlots - 1)
                            ? kBlocksPerFlag
                            : cnt - s * kBlocksPerFlag;
                        // UCM SQE 总长度 = header(64) + entries(addrNum * 36)
                        // server 的 ParseUcmSqe 要求 byteLen 精确匹配
                        uint32_t sendLen = kDataBlockBatchHeaderSize +
                            addrNum * kAddrPairSize;

                        // ★ 核心替换：UdmaSendWithImm + UdmaQuiet
                        // imm = UdmaMakeQid(controlId, qpIdxVal)
                        const uint32_t immQid = umc::udma::UdmaMakeQid(
                            args.controlId, qpIdxVal);

                        // [PRE-SEND] 发送前 dump seg 配置，确认 device GM 侧实际值
                        if (coreId == 0 && args.dumpWorkspaceAddr != 0) {
                            __gm__ uint32_t* preDump =
                                reinterpret_cast<__gm__ uint32_t*>(args.dumpWorkspaceAddr + 512);
                            __gm__ umc::comm::UdmaSegInfo* preSeg =
                                umc::udma::detail::SegEntry(aivInfo, peerRankId, qpIdxVal);
                            preDump[0] = preSeg->tpn;
                            preDump[1] = preSeg->tid;
                            preDump[2] = preSeg->rmtTokenValue;
                            preDump[3] = preSeg->tokenValueValid;
                            preDump[4] = preSeg->rmtJettyType;
                            preDump[5] = peerRankId;
                            preDump[6] = qpIdxVal;
                            // eidAddr 指向的 EID 内容
                            __gm__ uint64_t* eidPtr =
                                reinterpret_cast<__gm__ uint64_t*>(preSeg->eidAddr);
                            __gm__ uint64_t* preDump64 =
                                reinterpret_cast<__gm__ uint64_t*>(args.dumpWorkspaceAddr + 512 + 32);
                            preDump64[0] = preSeg->addr;
                            preDump64[1] = preSeg->eidAddr;
                            preDump64[2] = eidPtr[0];  // EID low 64 (64-bit load)
                            preDump64[3] = eidPtr[1];  // EID high 64 (64-bit load)
                            // 也用 32-bit load 读 EID 做对比，验证 64-bit load 是否被拆分
                            {
                                __gm__ uint32_t* eid32 =
                                    reinterpret_cast<__gm__ uint32_t*>(preSeg->eidAddr);
                                __gm__ uint32_t* preDump32b =
                                    reinterpret_cast<__gm__ uint32_t*>(args.dumpWorkspaceAddr + 512 + 64);
                                preDump32b[0] = eid32[0];  // eidL lo
                                preDump32b[1] = eid32[1];  // eidL hi
                                preDump32b[2] = eid32[2];  // eidH lo
                                preDump32b[3] = eid32[3];  // eidH hi
                            }
                            // magic 标记 pre-send dump 已写入
                            preDump[7] = 0xABCD0000u;
                        }

                        int32_t rc = umc::udma::UdmaSendWithImm(
                            aivInfo, peerRankId, qpIdxVal,
                            reinterpret_cast<uint64_t>(slotBase),
                            args.stagingTokenId,
                            sendLen,
                            immQid);
                        if (rc == 0) {
                            // drain SCQ completion 确保 SEND 完成
                            // ★ 诊断模式：用 UdmaQuietDiag 替代 UdmaQuiet，捕获 CQE 详细信息
                            // UdmaQuietDiag 要求 __gm__ UdmaDiag*，需将 diag 放在 GM 上
                            // 使用 dumpWorkspace 偏移 256 处存放 UdmaDiag 结构体
                            __gm__ umc::udma::UdmaDiag* gmDiag = nullptr;
                            if (args.dumpWorkspaceAddr != 0) {
                                gmDiag = reinterpret_cast<__gm__ umc::udma::UdmaDiag*>(
                                    args.dumpWorkspaceAddr + 256);
                            }
                            rc = umc::udma::UdmaQuietDiag(
                                aivInfo, peerRankId, qpIdxVal,
                                /*timeoutUs=*/0, gmDiag);
                            if (rc != 0 && ubRetAccum == 0) {
                                ubRetAccum = static_cast<uint32_t>(rc);
                                // 写诊断信息到 dumpWorkspace（仅 core 0 写，避免多核竞争）
                                if (coreId == 0 && args.dumpWorkspaceAddr != 0) {
                                    __gm__ uint32_t* dump =
                                        reinterpret_cast<__gm__ uint32_t*>(args.dumpWorkspaceAddr);
                                    dump[0] = ubRetAccum;           // UB send error code
                                    dump[1] = gmDiag->hadError;
                                    dump[2] = gmDiag->cqeStatus;
                                    dump[3] = gmDiag->cqeSubStatus;
                                    dump[4] = gmDiag->cqeOpcode;
                                    dump[5] = gmDiag->cqeByteCnt;
                                    dump[6] = gmDiag->cqeTpn;
                                    dump[7] = gmDiag->cqeEntryIdx;
                                    dump[8] = gmDiag->cqeRmtIdx;
                                    dump[9] = gmDiag->wqHead;
                                    dump[10] = gmDiag->wqTail;
                                    dump[11] = gmDiag->wqeCnt;
                                    dump[12] = gmDiag->wqDepth;
                                    dump[13] = gmDiag->cqTail;
                                    dump[14] = gmDiag->cqDepth;
                                    dump[15] = gmDiag->expectIdx;
                                    dump[16] = gmDiag->sqeOpcode;
                                    dump[17] = gmDiag->sqeFlag;
                                    dump[18] = gmDiag->sqeTpId;
                                    dump[19] = gmDiag->sqeSegId;
                                    dump[20] = gmDiag->sqeSgeNum;
                                    dump[21] = gmDiag->sqeRmtTokenValue;
                                    dump[22] = gmDiag->sgeLen;
                                    dump[23] = gmDiag->sgeTokenId;
                                    dump[24] = gmDiag->segTpn;
                                    dump[25] = gmDiag->segTid;
                                    dump[26] = gmDiag->segRmtTokenValue;
                                    dump[27] = gmDiag->segRmtJettyType;
                                    // 64-bit fields at offset 28 (uint32_t slots)
                                    __gm__ uint64_t* dump64 =
                                        reinterpret_cast<__gm__ uint64_t*>(args.dumpWorkspaceAddr + 112);
                                    dump64[0] = gmDiag->sqeRmtAddr;
                                    dump64[1] = gmDiag->sqeEidL;
                                    dump64[2] = gmDiag->sqeEidH;
                                    dump64[3] = gmDiag->sgeVa;
                                    dump64[4] = gmDiag->segAddr;
                                    dump64[5] = gmDiag->segEidL;
                                    dump64[6] = gmDiag->segEidH;
                                    dump64[7] = gmDiag->segEidAddr;
                                    // 额外上下文：peerRankId, qpIdxVal, myQpIdx, coreIdx, s
                                    __gm__ uint32_t* ctx =
                                        reinterpret_cast<__gm__ uint32_t*>(args.dumpWorkspaceAddr + 176);
                                    ctx[0] = peerRankId;
                                    ctx[1] = qpIdxVal;
                                    ctx[2] = myQpIdx;
                                    ctx[3] = coreIdx;
                                    ctx[4] = s;
                                    ctx[5] = peerIdx;
                                    ctx[6] = sendLen;
                                    ctx[7] = addrNum;
                                    // magic = 0xDEADBEEF 标记诊断已写入
                                    // ⚠️ 之前 dump[31] (offset 124) 与 dump64[1] (sqeEidL, offset 120-127)
                                    //    高 32 位重叠 → sqeEidL 高 32 位被 0xDEADBEEF 覆盖！
                                    //    移到 offset 208 (所有字段之后) 避免重叠
                                    dump[52] = 0xDEADBEEFu;
                                }
                            }
                        } else {
                            // UdmaSendWithImm 本身返回非零（参数错或流控 PollCqNearSqWrap 错）
                            if (ubRetAccum == 0) {
                                ubRetAccum = static_cast<uint32_t>(rc);
                                if (coreId == 0 && args.dumpWorkspaceAddr != 0) {
                                    __gm__ uint32_t* dump =
                                        reinterpret_cast<__gm__ uint32_t*>(args.dumpWorkspaceAddr);
                                    dump[0] = ubRetAccum;   // SendWithImm error code
                                    dump[1] = 0xDEAD0001u;    // marker: SendWithImm failed
                                    dump[52] = 0xDEADBEEFu;
                                }
                            }
                        }
                    }
                }
            }
        }
        (void)args.quietInterval;
        return ubRetAccum == 0;
        // DHT Process END
    }

    __aicore__ inline void SetStripeState(StripeState state)
    {
        stripeStatesGm_.SetValue(stripeId_, static_cast<int32_t>(state));
    }

    __aicore__ inline void Finish(get_put_batch_kernel::ErrorCode errorCode)
    {
        get_put_batch_kernel::WriteErrorCode(errorCodeAddr_, errorCode);
    }

    // ── 单边 URMA 读：GET 路径 ──
    // 对每个 batch 元素：localBuf = cacheAddrTable[mrId] + mrOffset，
    // remoteOffset = hashTable.Lookup(blockId)；Lookup 未命中或 hash 表未传时 fallback 到 blockId*blockSize。
    // ⚠️ GET 与 PUT 的 fallback 公式必须完全对称，否则多核下读写地址不一致。
    // DHT hash(blockId) 路由得 peerIdx/qpIdx，
    // 调 UdmaGet 只 post SQE + doorbell，不 drain CQE。完成判断(CQE drain)由
    // npu_send_wait 算子负责。UdmaGet 内部有 SQ 深度流控，接近满时自动 quiet 腾空间。
    __aicore__ inline void DoSingleSidedRead()
    {
        __gm__ const int64_t* mrIds =
            reinterpret_cast<__gm__ const int64_t*>(mrIdsAddr_);
        __gm__ const int64_t* blockIds =
            reinterpret_cast<__gm__ const int64_t*>(blockIdsAddr_);
        __gm__ const int64_t* mrOffsets =
            reinterpret_cast<__gm__ const int64_t*>(mrOffsetsAddr_);
        __gm__ const int64_t* storageOffsets =
            reinterpret_cast<__gm__ const int64_t*>(storageOffsetsAddr_);
        __gm__ const int64_t* blockLengths =
            reinterpret_cast<__gm__ const int64_t*>(blockLengthsAddr_);
        __gm__ const uint64_t* cacheAddrTable =
            reinterpret_cast<__gm__ const uint64_t*>(cacheAddrTableAddr_);

        const __gm__ umc::comm::UdmaAivInfo* info =
            reinterpret_cast<const __gm__ umc::comm::UdmaAivInfo*>(aivInfoAddr_);
        __gm__ uint64_t* hashTable =
            reinterpret_cast<__gm__ uint64_t*>(hashTableAddr_);

        const uint32_t aivQpNum = info->qpNum > 0 ? info->qpNum : 1;
        const uint32_t qpIdx = coreId_ % aivQpNum;

        // 防御：单边路径要求 coreNum <= qpNum（1 core 独占 1 QP）。
        // 多核共享同一 QP 时 FillSqeAndSge 的 SQ head 推进非原子，会导致 SQE 覆盖 +
        // wqeCnt 失真，累积后 send_wait 的 PollCqUntil 等不到足够 CQE → 0x3002。
        // 超限直接报错，避免诡异的 round N 0x3002。
        if (coreNum_ > aivQpNum) {
            if (coreId_ == 0) {
                AscendC::GlobalTensor<int32_t> ec;
                ec.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(errorCodeAddr_), 1);
                ec.SetValue(0, static_cast<int32_t>(0xBAD4));
            }
            return;
        }

        int32_t firstErr = 0;
        // ── batch 快路径：单 peer 时攒批 post，1 次 doorbell 发 N 条 SQE ──
        // batchN_: 0=默认 32；[1,256]=UMC_BATCH_N 环境变量显式配置（无需重编译调参）。
        // 栈数组按上限 kMaxBatchN=256 分配，effectiveBatchN 控制实际提交粒度，
        // 未访问的栈 slot 不进 cache，故大上限不影响小 batch 性能。
        if (peerCount_ == 1) {
            constexpr uint32_t kMaxBatchN = 256;
            const uint32_t kBatchN = (batchN_ >= 1 && batchN_ <= kMaxBatchN)
                ? batchN_ : 32;
            alignas(64) uint64_t localBufs[kMaxBatchN];
            alignas(64) uint64_t remoteOffsets[kMaxBatchN];
            alignas(64) uint32_t  sizes[kMaxBatchN];
            uint32_t  batchCnt = 0;
            const uint32_t peerIdx = 0;

            for (uint32_t i = coreId_; i < ioNums_; i += coreNum_) {
                const uint64_t mrId     = static_cast<uint64_t>(mrIds[i]);
                const uint64_t blockId  = static_cast<uint64_t>(blockIds[i]);
                const uint64_t mrOffset = static_cast<uint64_t>(mrOffsets[i]);
                const int64_t  storageOffset = storageOffsets[i];
                const uint32_t size     = static_cast<uint32_t>(blockLengths[i]);

                const uint64_t localBuf = cacheAddrTable[mrId] + mrOffset;
                // remoteOffset = 块起始地址 + 块内偏移
                //   块起始地址：hash 表命中用表内值，未命中/未传 fallback blockId*blockSize
                //   块内偏移：storageOffset（调用方保证 >= 0，< block_size）
                uint64_t blockBase;
                if (hashTable != nullptr && hashTableCapacity_ >= 4) {
                    const uint64_t found = hash_table::Lookup(hashTable, hashTableCapacity_, blockId);
                    if (found == 0) {
                        if (firstErr == 0) firstErr = 0xBAD3;  // GET Lookup 未命中
                        continue;
                    }
                    blockBase = found;
                } else {
                    blockBase = blockId * rdmaReadBlockSize_;
                }
                const uint64_t remoteOffset = blockBase + static_cast<uint64_t>(storageOffset);

                localBufs[batchCnt]     = localBuf;
                remoteOffsets[batchCnt] = remoteOffset;
                sizes[batchCnt]         = size;
                ++batchCnt;

                if (batchCnt >= kBatchN) {
                    int32_t rc = umc::udma::UdmaGetBatch(
                        info, peerIdx, qpIdx,
                        localBufs, remoteOffsets, sizes, batchCnt);
                    if (rc != 0 && firstErr == 0) firstErr = rc;
                    batchCnt = 0;
                }
            }
            if (batchCnt > 0) {
                int32_t rc = umc::udma::UdmaGetBatch(
                    info, peerIdx, qpIdx,
                    localBufs, remoteOffsets, sizes, batchCnt);
                if (rc != 0 && firstErr == 0) firstErr = rc;
            }
        } else {
            // ── 多 peer fallback：逐条 post ──
            for (uint32_t i = coreId_; i < ioNums_; i += coreNum_) {
                const uint64_t mrId     = static_cast<uint64_t>(mrIds[i]);
                const uint64_t blockId  = static_cast<uint64_t>(blockIds[i]);
                const uint64_t mrOffset = static_cast<uint64_t>(mrOffsets[i]);
                const int64_t  storageOffset = storageOffsets[i];
                const uint32_t size     = static_cast<uint32_t>(blockLengths[i]);

                const uint64_t localBuf = cacheAddrTable[mrId] + mrOffset;
                uint64_t blockBase;
                if (hashTable != nullptr && hashTableCapacity_ >= 4) {
                    const uint64_t found = hash_table::Lookup(hashTable, hashTableCapacity_, blockId);
                    if (found == 0) {
                        if (firstErr == 0) firstErr = 0xBAD3;  // GET Lookup 未命中
                        continue;
                    }
                    blockBase = found;
                } else {
                    blockBase = blockId * rdmaReadBlockSize_;
                }
                const uint64_t remoteOffset = blockBase + static_cast<uint64_t>(storageOffset);
                const uint64_t hash = Xxh3_64bits_8byte(blockId);
                const uint32_t peerIdx = static_cast<uint32_t>(hash % peerCount_);

                int32_t rc = umc::udma::UdmaGet(info, peerIdx, qpIdx,
                                                localBuf, remoteOffset, size);
                if (rc != 0 && firstErr == 0) firstErr = rc;
            }
        }

        if (coreId_ == 0) {
            AscendC::GlobalTensor<int32_t> ec;
            ec.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(errorCodeAddr_), 1);
            ec.SetValue(0, firstErr);
        }
    }

    // ── 单边 URMA 写：PUT 路径 ──
    // offset 语义：core 0 用 hash_table::Insert 从 meta slot 递增分配 MR 内 offset
    // （从 rdmaWriteBlockSize_ 起，每 key +blockSize），保证 offset 永远在 server MR 内。
    // 多核同步：core 0 串行 Insert 全部 key 后 DCCI flush + 写 barrier flag，
    //           其他 core 轮询 flag 后查表得 offset 做 RDMA 写。
    // 表满（slot 耗尽）→ Insert 返回 0 → firstErr 记 0xBAD1。
    // 只 post SQE + doorbell，不 drain CQE（异步语义）。
    // 前提：server 侧 seg access 包含远端可写权限。
    __aicore__ inline void DoSingleSidedWrite()
    {
        __gm__ const int64_t* mrIds =
            reinterpret_cast<__gm__ const int64_t*>(mrIdsAddr_);
        __gm__ const int64_t* blockIds =
            reinterpret_cast<__gm__ const int64_t*>(blockIdsAddr_);
        __gm__ const int64_t* mrOffsets =
            reinterpret_cast<__gm__ const int64_t*>(mrOffsetsAddr_);
        __gm__ const int64_t* blockLengths =
            reinterpret_cast<__gm__ const int64_t*>(blockLengthsAddr_);
        __gm__ const uint64_t* cacheAddrTable =
            reinterpret_cast<__gm__ const uint64_t*>(cacheAddrTableAddr_);

        const __gm__ umc::comm::UdmaAivInfo* info =
            reinterpret_cast<const __gm__ umc::comm::UdmaAivInfo*>(aivInfoAddr_);
        __gm__ uint64_t* hashTable =
            reinterpret_cast<__gm__ uint64_t*>(hashTableAddr_);

        const uint32_t aivQpNum = info->qpNum > 0 ? info->qpNum : 1;
        const uint32_t qpIdx = coreId_ % aivQpNum;

        // 防御：单边路径要求 coreNum <= qpNum（1 core 独占 1 QP），原因同 DoSingleSidedRead。
        if (coreNum_ > aivQpNum) {
            if (coreId_ == 0) {
                AscendC::GlobalTensor<int32_t> ec;
                ec.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(errorCodeAddr_), 1);
                ec.SetValue(0, static_cast<int32_t>(0xBAD4));
            }
            return;
        }

        // ── Phase 0: core 0 串行 Insert 全部 key 分配 MR 内 offset ──
        // Insert 从 meta slot nextOffset 递增分配，offset 永远 >= blockSize 且在 MR 内。
        // 表已有上一轮数据时，Insert 幂等（key 已存在返回旧 offset），新 key 从 nextOffset 继续分配。
        int32_t insertErr = 0;
        const bool useHashTable = (hashTable != nullptr && hashTableCapacity_ >= 4);
        if (useHashTable) {
            if (coreId_ == 0) {
                for (uint32_t i = 0; i < ioNums_; ++i) {
                    const uint64_t blockId = static_cast<uint64_t>(blockIds[i]);
                    const uint64_t offset = hash_table::Insert(
                        hashTable, hashTableCapacity_, blockId, rdmaWriteBlockSize_);
                    if (offset == 0 && insertErr == 0) {
                        insertErr = 0xBAD1;  // hash 表 slot 耗尽
                    }
                }
                // DCCI flush hash 表让其他核可见
            #if defined(UMC_UDMA_REAL_IMPL) && UMC_UDMA_REAL_IMPL && (defined(__CCE__) || defined(__CCE_AICORE__))
                umc::udma::detail::DcciCachelines(
                    reinterpret_cast<__gm__ uint8_t*>(hashTable),
                    hashTableCapacity_ * 16);  // [capacity, 2] uint64
            #endif
                // 写 barrier flag（dumpWorkspace offset 56*4=224B，避开诊断区 8192B）
                if (dumpWorkspaceAddr_ != 0) {
                    __gm__ uint32_t* barrierFlag =
                        reinterpret_cast<__gm__ uint32_t*>(dumpWorkspaceAddr_ + 56 * 4);
                    *barrierFlag = 0x53F1u;  // "INSERT_DONE"
                #if defined(UMC_UDMA_REAL_IMPL) && UMC_UDMA_REAL_IMPL && (defined(__CCE__) || defined(__CCE_AICORE__))
                    umc::udma::detail::DcciCachelines(
                        reinterpret_cast<__gm__ uint8_t*>(barrierFlag), 64);
                #endif
                }
            } else {
                // 其他 core 轮询 barrier flag
                if (dumpWorkspaceAddr_ != 0) {
                    __gm__ volatile uint32_t* barrierFlag =
                        reinterpret_cast<__gm__ volatile uint32_t*>(dumpWorkspaceAddr_ + 56 * 4);
                #if defined(UMC_UDMA_REAL_IMPL) && UMC_UDMA_REAL_IMPL && (defined(__CCE__) || defined(__CCE_AICORE__))
                    while (*barrierFlag != 0x53F1u) {
                        umc::udma::detail::DcciCachelines(
                            reinterpret_cast<__gm__ uint8_t*>(
                                const_cast<__gm__ uint32_t*>(barrierFlag)), 64);
                    }
                #else
                    while (*barrierFlag != 0x53F1u) {}
                #endif
                }
            }
        }

        int32_t firstErr = insertErr;
        // ── batch 快路径：单 peer 时攒批 post，1 次 doorbell 发 N 条 SQE ──
        // batchN_: 0=默认 128；[1,256]=UMC_BATCH_N 环境变量显式配置。
        if (peerCount_ == 1) {
            constexpr uint32_t kMaxBatchN = 256;
            const uint32_t kBatchN = (batchN_ >= 1 && batchN_ <= kMaxBatchN)
                ? batchN_ : 128;
            alignas(64) uint64_t localBufs[kMaxBatchN];
            alignas(64) uint64_t remoteOffsets[kMaxBatchN];
            alignas(64) uint32_t  sizes[kMaxBatchN];
            uint32_t  batchCnt = 0;
            const uint32_t peerIdx = 0;

            for (uint32_t i = coreId_; i < ioNums_; i += coreNum_) {
                const uint64_t mrId     = static_cast<uint64_t>(mrIds[i]);
                const uint64_t blockId  = static_cast<uint64_t>(blockIds[i]);
                const uint64_t mrOffset = static_cast<uint64_t>(mrOffsets[i]);
                const uint32_t size     = static_cast<uint32_t>(blockLengths[i]);

                const uint64_t localBuf = cacheAddrTable[mrId] + mrOffset;
                uint64_t remoteOffset;
                if (useHashTable) {
                    // Insert 刚填完表，Lookup 必然命中；未命中=表满/异常，跳过避免越界写
                    remoteOffset = hash_table::Lookup(hashTable, hashTableCapacity_, blockId);
                    if (remoteOffset == 0) {
                        if (firstErr == 0) firstErr = 0xBAD2;  // Lookup 未命中
                        continue;
                    }
                } else {
                    remoteOffset = blockId * rdmaWriteBlockSize_;
                }

                localBufs[batchCnt]     = localBuf;
                remoteOffsets[batchCnt] = remoteOffset;
                sizes[batchCnt]         = size;
                ++batchCnt;

                if (batchCnt >= kBatchN) {
                    int32_t rc = umc::udma::UdmaPutBatch(
                        info, peerIdx, qpIdx,
                        localBufs, remoteOffsets, sizes, batchCnt);
                    if (rc != 0 && firstErr == 0) firstErr = rc;
                    batchCnt = 0;
                }
            }
            if (batchCnt > 0) {
                int32_t rc = umc::udma::UdmaPutBatch(
                    info, peerIdx, qpIdx,
                    localBufs, remoteOffsets, sizes, batchCnt);
                if (rc != 0 && firstErr == 0) firstErr = rc;
            }
        } else {
            // ── 多 peer fallback：逐条 post ──
            for (uint32_t i = coreId_; i < ioNums_; i += coreNum_) {
                const uint64_t mrId     = static_cast<uint64_t>(mrIds[i]);
                const uint64_t blockId  = static_cast<uint64_t>(blockIds[i]);
                const uint64_t mrOffset = static_cast<uint64_t>(mrOffsets[i]);
                const uint32_t size     = static_cast<uint32_t>(blockLengths[i]);

                const uint64_t localBuf = cacheAddrTable[mrId] + mrOffset;
                uint64_t remoteOffset;
                if (useHashTable) {
                    remoteOffset = hash_table::Lookup(hashTable, hashTableCapacity_, blockId);
                    if (remoteOffset == 0) {
                        if (firstErr == 0) firstErr = 0xBAD2;  // Lookup 未命中
                        continue;
                    }
                } else {
                    remoteOffset = blockId * rdmaWriteBlockSize_;
                }
                const uint64_t hash = Xxh3_64bits_8byte(blockId);
                const uint32_t peerIdx = static_cast<uint32_t>(hash % peerCount_);

                int32_t rc = umc::udma::UdmaPut(info, peerIdx, qpIdx,
                                                localBuf, remoteOffset, size);
                if (rc != 0 && firstErr == 0) firstErr = rc;
            }
        }

        // ── 诊断：core 0 读回 Insert 后的 hash 表前 8 slot ──
        if (coreId_ == 0 && useHashTable && dumpWorkspaceAddr_ != 0) {
            // ── 诊断：记录 Put 前的关键参数 + 前 8 个 blockIds ──
            // dump layout (offset from dumpWorkspaceAddr_, uint64_t):
            //   [1024] magic 0xHASH0001
            //   [1025] hashTableAddr_ (kernel 参数 cast)
            //   [1026] blockIdsAddr_
            //   [1027] ioNums_ | hashTableCapacity_<<32
            //   [1028] rdmaWriteBlockSize_ | coreNum_<<32
            //   [1029..1036] blockIds[0..7] (Insert 前读)
            //   [1037] magic 0xHASH0002 (Insert 后)
            //   [1038..1045] hashTable slot[0..7] key (Insert 后读)
            //   [1046..1053] hashTable slot[0..7] offset (Insert 后读)
            //   [1054] firstKey, [1055] HashSlot, [1056] slot.key, [1057] slot.offset
            //   [1058] insertErr
            __gm__ uint64_t* dbg = reinterpret_cast<__gm__ uint64_t*>(dumpWorkspaceAddr_ + 1024 * 8);
            dbg[0] = 0x484153480001ULL;  // "HASH0001"
            dbg[1] = hashTableAddr_;
            dbg[2] = reinterpret_cast<uint64_t>(blockIdsAddr_);
            dbg[3] = static_cast<uint64_t>(ioNums_) | (static_cast<uint64_t>(hashTableCapacity_) << 32);
            dbg[4] = static_cast<uint64_t>(rdmaWriteBlockSize_) | (static_cast<uint64_t>(coreNum_) << 32);
            for (uint32_t i = 0; i < 8 && i < ioNums_; ++i) {
                dbg[5 + i] = static_cast<uint64_t>(blockIds[i]);
            }
            // ── 诊断：Insert 后读回前 8 个 slot + firstKey slot ──
            // 注意：dbg[12] 已被 blockIds[7] 占用，magic_post 移到 dbg[34]
            for (uint32_t s = 0; s < 8; ++s) {
                dbg[13 + s] = hashTable[s * 2];      // slot key
                dbg[21 + s] = hashTable[s * 2 + 1];  // slot offset
            }
            if (ioNums_ > 0) {
                const uint64_t firstKey = static_cast<uint64_t>(blockIds[0]);
                const uint32_t slot = hash_table::HashSlot(firstKey, hashTableCapacity_);
                dbg[29] = firstKey;
                dbg[30] = slot;
                dbg[31] = hashTable[slot * 2];
                dbg[32] = hashTable[slot * 2 + 1];
            }
            dbg[33] = static_cast<uint64_t>(insertErr);
            dbg[34] = 0x484153480002ULL;  // "HASH0002" (移到末尾避免与 blockIds[7] 冲突)
        }

        // 多核：只有 core 0 写 error code（避免多核竞争同一 GM 地址）
        if (coreId_ == 0) {
            AscendC::GlobalTensor<int32_t> ec;
            ec.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(errorCodeAddr_), 1);
            ec.SetValue(0, firstErr);
        }
    }

    GM_ADDR mrIdsAddr_ = nullptr;
    GM_ADDR blockIdsAddr_ = nullptr;
    GM_ADDR mrOffsetsAddr_ = nullptr;
    GM_ADDR storageOffsetsAddr_ = nullptr;
    GM_ADDR blockLengthsAddr_ = nullptr;
    GM_ADDR errorCodeAddr_ = nullptr;
    uint32_t batchSize_ = 0;
    uint32_t phase1CoreNum_ = 8;
    uint32_t quietInterval_ = 0;
    uint32_t maxFlagsPerStripe_ = 0;
    uint64_t peerCount_ = 1;
    uint32_t resourceReady_ = 0;
    uint64_t stripeStatesAddr_ = 0;
    uint32_t stripeCount_ = 0;
    uint64_t sendBufAddr_ = 0;
    uint64_t sendBufBytes_ = 0;
    uint64_t cacheAddrTableAddr_ = 0;
    uint64_t remoteKeyTableAddr_ = 0;
    uint64_t nsidMapAddr_ = 0;
    uint64_t sendBufAreaAAddr_ = 0;
    uint64_t areaACountsAddr_ = 0;
    uint64_t globalPackMetaAddr_ = 0;
    uint64_t pqSendInfoAddr_ = 0;
    uint64_t dumpWorkspaceAddr_ = 0;
    uint64_t flagBufAddr_ = 0;
    uint32_t flagBufRkey_ = 0;
    // UB 新增
    uint64_t aivInfoAddr_ = 0;
    uint32_t controlId_ = 0;
    uint32_t stagingTokenId_ = 0;
    // 单边 URMA 读/写
    uint32_t singleSidedEnabled_ = 0;
    uint32_t rdmaReadBlockSize_ = 4096;
    uint32_t rdmaWriteBlockSize_ = 4096;
    // key→remoteOffset hash 表
    uint64_t hashTableAddr_ = 0;
    uint32_t hashTableCapacity_ = 0;
    // batch post SQE 数量（0=用路径默认值 GET=32/PUT=128，[1,256]=显式配置）
    uint32_t batchN_ = 0;
    uint32_t ioNums_ = 0;
    uint32_t coreId_ = 0;
    uint32_t coreNum_ = 1;
    uint32_t stripeId_ = 0;
    uint8_t opcode_ = 0;
    GlobalTensor<int64_t> taskIdGm_, modelIdGm_, pdFlagGm_, ioNumsGm_, opcodeGm_;
    GlobalTensor<int64_t> blockLengthsGm_;
    GlobalTensor<int32_t> stripeStatesGm_;
    GlobalTensor<uint64_t> descriptorGm_;
};

}  // namespace

extern "C" __global__ __aicore__ void get_put_batch(
    GM_ADDR taskId, GM_ADDR modelId, GM_ADDR pdFlag, GM_ADDR ioNums,
    GM_ADDR opcode, GM_ADDR mrIds, GM_ADDR blockIds,
    GM_ADDR mrOffsets, GM_ADDR storageOffsets, GM_ADDR blockLengths,
    GM_ADDR hashTable, GM_ADDR errorCode,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    GetPutBatchKernel op;
    op.Init(taskId, modelId, pdFlag, ioNums, opcode, mrIds, blockIds,
            mrOffsets, storageOffsets, blockLengths, hashTable, errorCode, tilingData);
    op.Process();
}
