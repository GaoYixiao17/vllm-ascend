// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
//
// DsaKvGather — UB 数据通路版 plan kernel。
//
// 本 kernel 只做算法：判定 TopK 中哪些 token 的 KV 不在 resident 池里，把它们
// 翻译成 GetPutBatch 能消费的搬运描述符（mr_ids / block_ids / mr_offsets /
// block_lengths）与 key→remoteOffset hash 表项。真正的数据搬运由随后的
// GetPutBatch（单边 UdmaGet）+ SendWait（UdmaQuiet）完成。
//
// 与旧版的差异只有一处：旧的 CopyPayload（host→UB→device 的 DataCopyPad）
// 换成 WriteDescriptor。miss 判定、token→page→物理块→槽位映射、ready 回写
// 全部逐字保留。

#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t TOPK = 2048, LANES = 8, RANKS = TOPK / LANES;
constexpr uint32_t BUFFER_BYTES = 4096;
// 每 lane 最多一次预留多少条描述符。一个 lane 覆盖 RANKS=256 个 rank，
// 每个 rank 至多产生 1 个 miss，K/V 各一条描述符。
constexpr uint32_t PLANE_COUNT = 2;
constexpr uint32_t MAX_DESC_PER_JOB = RANKS * PLANE_COUNT;
// 标量写 GM 是 cacheline 级读-改-写，多核写同一 cacheline 内的不同下标会
// 互相覆盖。因此每个核按 DESC_ALIGN 对齐预留区间，并用 DataCopyPad 从 UB
// 整段发布；同时 hash 表 key 取偶数（key = 2*(i+1)），使 8 条描述符的 hash
// 行恰好占满整数个 cacheline，相邻核的区间不共享 cacheline。
constexpr uint32_t DESC_ALIGN = 8;
constexpr uint32_t HASH_KEY_STRIDE = 4;
constexpr uint32_t HASH_CAPACITY_FACTOR = 8;
// UB 里六条 plane 连续排布：前 5 条每条描述符占 1 个 int64，第 6 条（hash）
// 每条描述符占 HASH_KEY_STRIDE 个 int64。
constexpr uint32_t PLANE_SLOTS = 5 + HASH_KEY_STRIDE;
constexpr uint32_t RANK_BLOCK = 16, BLOCKS_PER_LANE = RANKS / RANK_BLOCK;
constexpr int16_t PRIVATE_PLAN = 0x5A52;
class KernelDsaKvGather {
public:
    __aicore__ inline void Init(GM_ADDR query, GM_ADDR prefix, GM_ADDR table, GM_ADDR member,
                               GM_ADDR key, GM_ADDR value, GM_ADDR ready, GM_ADDR ioNums,
                               GM_ADDR mrIds, GM_ADDR blockIds, GM_ADDR mrOffsets,
                               GM_ADDR blockLengths, GM_ADDR hashTable,
                               const DsaKvGatherTilingData &data) {
        d = data;
        q.SetGlobalBuffer((__gm__ int32_t *)query);
        p.SetGlobalBuffer((__gm__ int32_t *)prefix);
        t.SetGlobalBuffer((__gm__ int32_t *)table);
        m.SetGlobalBuffer((__gm__ int16_t *)member);
        out.SetGlobalBuffer((__gm__ int16_t *)ready);
        memberBytes.SetGlobalBuffer((__gm__ uint8_t *)member);
        readyBytes.SetGlobalBuffer((__gm__ uint8_t *)ready);
        ioNumsPtr = (__gm__ int64_t *)ioNums;
        ioNumsGm.SetGlobalBuffer(ioNumsPtr, 2);
        mrIdsGm.SetGlobalBuffer((__gm__ int64_t *)mrIds, d.maxIo);
        blockIdsGm.SetGlobalBuffer((__gm__ int64_t *)blockIds, d.maxIo);
        mrOffsetsGm.SetGlobalBuffer((__gm__ int64_t *)mrOffsets, d.maxIo);
        blockLengthsGm.SetGlobalBuffer((__gm__ int64_t *)blockLengths, d.maxIo);
        // hash 表是 [4*maxIo, 2] int64，共 8*maxIo 个元素。
        hashGm.SetGlobalBuffer((__gm__ int64_t *)hashTable, static_cast<uint64_t>(d.maxIo) * HASH_CAPACITY_FACTOR);
        pipe.InitBuffer(meta, 2 * BUFFER_BYTES);
        pipe.InitBuffer(compaction, BUFFER_BYTES);
        pipe.InitBuffer(pageTable, (d.columns * sizeof(int32_t) + 31) / 32 * 32);
        pipe.InitBuffer(descBuf, MAX_DESC_PER_JOB * sizeof(int64_t) * PLANE_SLOTS);
        SetFlag<HardEvent::MTE3_MTE2>(1);
        SetFlag<HardEvent::MTE3_MTE2>(2);
    }
    __aicore__ inline void Drain() {
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
    __aicore__ inline void CopyBytes(GlobalTensor<uint8_t> dst, GlobalTensor<uint8_t> src, uint32_t bytes) {
        auto local = meta.Get<uint8_t>();
        DataCopyExtParams copy{1, bytes, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(local, src, copy, pad);
        SetFlag<HardEvent::MTE2_MTE3>(0); WaitFlag<HardEvent::MTE2_MTE3>(0);
        DataCopyPad(dst, local, copy);
        Drain();
    }
    // 一个 job 的 miss 先攒在 UB，最后按对齐区间整段发布。
    __aicore__ inline void ResetBatch() { batchCount = 0; }
    // 把一条 KV 记录（可选一条 RoPE 记录）记入本 job 的待发布批次。
    // remoteOffset 是 host 池在服务端导出段内的字节偏移（旧版这里是 CPU 指针）。
    __aicore__ inline void StageDescriptor(uint32_t count, uint32_t slot, uint64_t source) {
        if (batchCount + count > MAX_DESC_PER_JOB) { return; }
        const uint64_t keyOffset = d.hostK + source * d.kBytes;
        const uint64_t valueOffset = d.hostV + source * d.vBytes;
        StageOne(d.keyMrId, keyOffset, slot * d.kBytes, d.kBytes);
        if (count > 1) { StageOne(d.valueMrId, valueOffset, slot * d.vBytes, d.vBytes); }
    }
    __aicore__ inline void StageOne(uint32_t mrId, uint64_t remoteOffset,
                                    uint64_t localOffset, uint32_t bytes) {
        const uint32_t i = batchCount++;
        Plane(0).SetValue(i, static_cast<int64_t>(mrId));
        Plane(4).SetValue(i, static_cast<int64_t>(remoteOffset));
        Plane(2).SetValue(i, static_cast<int64_t>(localOffset));
        Plane(3).SetValue(i, static_cast<int64_t>(bytes));
    }
    // 按 DESC_ALIGN 对齐预留区间并整段发布。标量写 GM 是 cacheline 级
    // 读-改-写，多核写同一 cacheline 会互相覆盖；对齐后每个核独占自己的
    // cacheline，且用 DataCopyPad 一次写完，不再触发读-改-写。
    __aicore__ inline void PublishBatch() {
        if (batchCount == 0) { return; }
        const uint32_t reserve = (batchCount + DESC_ALIGN - 1) / DESC_ALIGN * DESC_ALIGN;
        const uint32_t base = static_cast<uint32_t>(AtomicAdd(ioNumsPtr, static_cast<int64_t>(reserve)));
        if (base + reserve > d.maxIo) {
            AtomicAdd(ioNumsPtr, -static_cast<int64_t>(reserve));
            AtomicAdd(ioNumsPtr + 1, static_cast<int64_t>(batchCount));
            return;
        }
        // 未用满的尾部写 -1（长度 -1 不会被 GetPutBatch 当作有效搬运：
        // 长度来自描述符，调用方只消费 [0, io_nums) 前缀，这里仅保证
        // 区间内容确定，便于调试）。
        for (uint32_t i = batchCount; i < reserve; ++i) {
            Plane(0).SetValue(i, -1);
            Plane(4).SetValue(i, -1);
            Plane(2).SetValue(i, -1);
            Plane(3).SetValue(i, -1);
        }
        // key / hash 行依赖发布后才确定的 base，这里补齐。
        // hash 每条描述符占 4 个 int64（32 字节）：[key, remoteOffset, 0, 0]，
        // 与 PublishHash 的 32 字节块粒度对齐。
        for (uint32_t i = 0; i < reserve; ++i) {
            const int64_t key = static_cast<int64_t>(2 * (static_cast<uint64_t>(base) + i + 1));
            const bool live = i < batchCount;
            Plane(1).SetValue(i, live ? key : -1);
            Plane(5).SetValue(i * HASH_KEY_STRIDE, live ? key : 0);
            Plane(5).SetValue(i * HASH_KEY_STRIDE + 1, live ? Plane(4).GetValue(i) : 0);
            Plane(5).SetValue(i * HASH_KEY_STRIDE + 2, 0);
            Plane(5).SetValue(i * HASH_KEY_STRIDE + 3, 0);
        }
        PublishPlane(mrIdsGm, Plane(0), base, reserve);
        PublishPlane(blockIdsGm, Plane(1), base, reserve);
        PublishPlane(mrOffsetsGm, Plane(2), base, reserve);
        PublishPlane(blockLengthsGm, Plane(3), base, reserve);
        PublishHash(base, reserve);
        // 尾部填充不属于有效描述符，把计数收回 batchCount。
        AtomicAdd(ioNumsPtr, -static_cast<int64_t>(reserve - batchCount));
    }
    __aicore__ inline void PublishPlane(GlobalTensor<int64_t> dst, LocalTensor<int64_t> src,
                                        uint32_t base, uint32_t count) {
        DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(int64_t)), 0, 0, 0};
        SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
        DataCopyPad(dst[base], src, copy);
        SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);
    }
    // hash 表用偶数 key 直接寻址：key = 2*(i+1)，capacity = 4*maxIo 行
    // （= 8*maxIo 个 int64）。Lookup 用 slot = key & (capacity-2) 定位，
    // 所以第 i 条描述符的 hash 项必须落在行 key_i = 2*(base+i+1) 上。
    // key 为偶数且 < capacity-2，因此 slot == key，首次探测即命中。
    // 每条描述符占 2 行 = 32 字节，正好是 DataCopyPad 的 blockLen 粒度，
    // 且相邻描述符的目的区间首尾相接，一次连续写即可。
    __aicore__ inline void PublishHash(uint32_t base, uint32_t count) {
        const uint64_t firstRow = 2 * (static_cast<uint64_t>(base) + 1);
        constexpr uint32_t kEntryBytes = HASH_KEY_STRIDE * sizeof(int64_t);
        DataCopyExtParams copy{static_cast<uint16_t>(count), kEntryBytes, 0, 0, 0};
        SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
        DataCopyPad(hashGm[firstRow * 2], Plane(5), copy);
        SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);
    }
    __aicore__ inline void Process() {
        auto codes = meta.Get<int16_t>();
        auto tokens = meta.Get<int32_t>()[BUFFER_BYTES / sizeof(int32_t)];
        auto header = meta.Get<int16_t>()[1024];
        auto pages = pageTable.Get<int32_t>();
        auto codeFloat = compaction.Get<float>();
        auto rankIds = compaction.Get<int32_t>()[RANKS];
        auto missRanks = compaction.Get<int32_t>()[2 * RANKS];
        auto mask = compaction.Get<uint8_t>()[3 * RANKS * sizeof(int32_t)];
        descLocal = descBuf.Get<int64_t>();
        const uint32_t begin = d.control - TOPK, planWidth = d.control + 16;
        for (uint32_t job = GetBlockIdx(); job < d.rows * LANES; job += GetBlockNum()) {
            const uint32_t row = job / LANES, lane = job % LANES, rank = lane * RANK_BLOCK;
            const uint64_t base = static_cast<uint64_t>(row) * planWidth;
            // Each lane owns disjoint prefix and signed-route ranges. No
            // shared plan mutation, global barrier or preparation kernel.
            const uint32_t prefixWords = begin / LANES;
            CopyBytes(readyBytes[(base + lane * prefixWords) * 2],
                      memberBytes[(base + lane * prefixWords) * 2], prefixWords * 2);
            DataCopy(header, m[base + d.control], 16);
            SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
            const int32_t pool = header.GetValue(4), stride = header.GetValue(6);
            if (lane == 0) {
                header.SetValue(7, PRIVATE_PLAN);
                SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
                DataCopy(out[base + d.control], header, 16);
                Drain();
            }
            // Interleave aligned 16-rank blocks: misses clustered at the
            // end of TopK still use every lane, without overlapping stores.
            DataCopyExtParams routeCopy{BLOCKS_PER_LANE, RANK_BLOCK * sizeof(int16_t),
                                       (LANES - 1) * RANK_BLOCK * sizeof(int16_t), 0, 0};
            DataCopyExtParams tokenCopy{BLOCKS_PER_LANE, RANK_BLOCK * sizeof(int32_t),
                                       (LANES - 1) * RANK_BLOCK * sizeof(int32_t), 0, 0};
            DataCopyPad(codes, m[base + begin + rank], routeCopy, DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
            Cast(codeFloat, codes, RoundMode::CAST_NONE, RANKS);
            CreateVecIndex(rankIds, static_cast<int32_t>(0), RANKS);
            PipeBarrier<PIPE_V>();
            CompareScalar(mask, codeFloat, 0.0f, CMPMODE::LT, RANKS);
            PipeBarrier<PIPE_V>();
            uint64_t missCount = 0;
            GatherMaskParams gatherParams;
            gatherParams.repeatTimes = 1;
            gatherParams.src0BlockStride = 1;
            gatherParams.src0RepeatStride = 8;
            gatherParams.src1RepeatStride = 0;
            GatherMask(missRanks.ReinterpretCast<float>(), rankIds.ReinterpretCast<float>(),
                       mask.ReinterpretCast<uint32_t>(), true, RANKS, gatherParams, missCount);
            SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
            ResetBatch();
            if (missCount != 0 && pool >= 0) {
                DataCopyPad(pages, t[static_cast<uint64_t>(row) * d.columns],
                            DataCopyExtParams{1, static_cast<uint32_t>(d.columns * sizeof(int32_t)), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                DataCopyPad(tokens, q[static_cast<uint64_t>(row) * TOPK + rank], tokenCopy,
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
                const int32_t cut = p.GetValue(row);
                for (uint32_t item = 0; item < static_cast<uint32_t>(missCount); ++item) {
                    const uint32_t i = static_cast<uint32_t>(missRanks.GetValue(item));
                    const int32_t code = codes.GetValue(i), token = tokens.GetValue(i);
                    if (code >= 0 || pool < 0 || token < 0 || token >= cut) { continue; }
                    const uint32_t column = token / d.pageSize;
                    if (column >= d.columns) { continue; }
                    const int32_t page = pages.GetValue(column);
                    if (page < 0 || static_cast<uint32_t>(page) >= d.hostPages) { continue; }
                    const uint64_t source = static_cast<uint64_t>(page) * d.pageSize + token % d.pageSize;
                    const uint64_t slot = static_cast<uint64_t>(pool) * stride - code - 1;
                    if (slot >= d.hotTokens) { continue; }
                    StageDescriptor(d.vBytes != 0 ? PLANE_COUNT : 1, static_cast<uint32_t>(slot), source);
                    codes.SetValue(i, -code);
                }
            }
            PublishBatch();
            SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
            DataCopyExtParams routeStore{BLOCKS_PER_LANE, RANK_BLOCK * sizeof(int16_t),
                                        0, (LANES - 1) * RANK_BLOCK * sizeof(int16_t), 0};
            DataCopyPad(out[base + begin + rank], codes, routeStore);
            Drain();
        }
        // 描述符与 hash 表项由标量写落到 GM，交给后续 GetPutBatch 前必须刷 cache。
        DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(mrIdsGm);
        DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(blockIdsGm);
        DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(mrOffsetsGm);
        DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(blockLengthsGm);
        DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(hashGm);
        DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(ioNumsGm);
        WaitFlag<HardEvent::MTE3_MTE2>(1);
        WaitFlag<HardEvent::MTE3_MTE2>(2);
    }
private:
    DsaKvGatherTilingData d;
    TPipe pipe;
    TBuf<TPosition::VECCALC> meta, pageTable, compaction, descBuf;
    // 六条描述符数组在 UB 里连续排布，用偏移切片访问。
    LocalTensor<int64_t> descLocal;
    uint32_t batchCount = 0;
    __aicore__ inline LocalTensor<int64_t> Plane(uint32_t index) const {
        // 第 6 条 plane 是 hash 行，每条描述符占 HASH_KEY_STRIDE 个槽。
        const uint32_t offset = index < 5 ? index * MAX_DESC_PER_JOB
                                          : 5 * MAX_DESC_PER_JOB;
        return descLocal[offset];
    }
    GlobalTensor<int32_t> q, p, t;
    GlobalTensor<int16_t> m, out;
    GlobalTensor<uint8_t> memberBytes, readyBytes;
    GlobalTensor<int64_t> ioNumsGm;
    __gm__ int64_t *ioNumsPtr = nullptr;
    GlobalTensor<int64_t> mrIdsGm, blockIdsGm, mrOffsetsGm, blockLengthsGm, hashGm;
};
}
extern "C" __global__ __aicore__ void dsa_kv_gather(GM_ADDR query, GM_ADDR prefix, GM_ADDR table,
    GM_ADDR membership, GM_ADDR key, GM_ADDR value, GM_ADDR ioNums, GM_ADDR mrIds,
    GM_ADDR blockIds, GM_ADDR mrOffsets, GM_ADDR blockLengths, GM_ADDR hashTable,
    GM_ADDR keyOut, GM_ADDR valueOut, GM_ADDR ready, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)keyOut; (void)valueOut; (void)workspace;
    GET_TILING_DATA(data, tiling);
    KernelDsaKvGather op;
    op.Init(query, prefix, table, membership, key, value, ready, ioNums, mrIds, blockIds,
            mrOffsets, blockLengths, hashTable, data);
    op.Process();
}
