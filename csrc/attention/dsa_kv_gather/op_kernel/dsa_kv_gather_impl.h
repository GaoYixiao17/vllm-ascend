#pragma once
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr uint32_t TOPK = 2048, LANES = 8, RANKS = TOPK / LANES;
constexpr uint32_t BUFFER_BYTES = 4096;
constexpr uint32_t PAYLOAD_BYTES = 8192;
constexpr uint32_t RANK_BLOCK = 16, BLOCKS_PER_LANE = RANKS / RANK_BLOCK;
constexpr int16_t PRIVATE_PLAN = 0x5A52;
template<class Remote>
class KernelDsaKvGather {
public:
    __aicore__ inline void Init(GM_ADDR query, GM_ADDR prefix, GM_ADDR table, GM_ADDR member,
                               GM_ADDR key, GM_ADDR value, GM_ADDR ready,
                               const DsaKvGatherTilingData &data, Remote *transport = nullptr) {
        remote = transport;
        d = data;
        q.SetGlobalBuffer((__gm__ int32_t *)query);
        p.SetGlobalBuffer((__gm__ int32_t *)prefix);
        t.SetGlobalBuffer((__gm__ int32_t *)table);
        m.SetGlobalBuffer((__gm__ int16_t *)member);
        out.SetGlobalBuffer((__gm__ int16_t *)ready);
        memberBytes.SetGlobalBuffer((__gm__ uint8_t *)member);
        readyBytes.SetGlobalBuffer((__gm__ uint8_t *)ready);
        k.SetGlobalBuffer((__gm__ uint8_t *)key);
        if constexpr (!Remote::ENABLED) { hk.SetGlobalBuffer((__gm__ uint8_t *)d.hostK); }
        if (d.vBytes != 0) {
            v.SetGlobalBuffer((__gm__ uint8_t *)value);
            if constexpr (!Remote::ENABLED) { hv.SetGlobalBuffer((__gm__ uint8_t *)d.hostV); }
        }
        pipe.InitBuffer(meta, 2 * BUFFER_BYTES);
        pipe.InitBuffer(compaction, BUFFER_BYTES);
        pipe.InitBuffer(payload, 2 * PAYLOAD_BYTES);
        pipe.InitBuffer(pageTable, (d.columns * sizeof(int32_t) + 31) / 32 * 32);
        if constexpr (Remote::ENABLED) { remote->InitBuffer(pipe); }
        SetFlag<HardEvent::MTE3_MTE2>(1);
        SetFlag<HardEvent::MTE3_MTE2>(2);
    }
    __aicore__ inline void Drain() {
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
    __aicore__ inline void CopyBytes(GlobalTensor<uint8_t> dst, GlobalTensor<uint8_t> src, uint32_t bytes) {
        auto local = payload.Get<uint8_t>();
        DataCopyExtParams copy{1, bytes, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(local, src, copy, pad);
        SetFlag<HardEvent::MTE2_MTE3>(0); WaitFlag<HardEvent::MTE2_MTE3>(0);
        DataCopyPad(dst, local, copy);
        Drain();
    }
    __aicore__ inline void CopyPayload(uint64_t slot, uint64_t source) {
        if constexpr (Remote::ENABLED) { remote->Read(slot, source); return; }
        const uint32_t buffer = nextBuffer++ % 2;
        const event_t event = static_cast<event_t>(buffer + 1);
        WaitFlag<HardEvent::MTE3_MTE2>(event);
        auto local = payload.Get<uint8_t>()[buffer * PAYLOAD_BYTES];
        const uint32_t ropeOffset = (d.kBytes + 31) / 32 * 32;
        DataCopyExtParams keyCopy{1, d.kBytes, 0, 0, 0};
        DataCopyExtParams ropeCopy{1, d.vBytes, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(local, hk[source * d.kBytes], keyCopy, pad);
        if (d.vBytes != 0) { DataCopyPad(local[ropeOffset], hv[source * d.vBytes], ropeCopy, pad); }
        SetFlag<HardEvent::MTE2_MTE3>(event); WaitFlag<HardEvent::MTE2_MTE3>(event);
        DataCopyPad(k[slot * d.kBytes], local, keyCopy);
        if (d.vBytes != 0) { DataCopyPad(v[slot * d.vBytes], local[ropeOffset], ropeCopy); }
        SetFlag<HardEvent::MTE3_MTE2>(event);
    }
    __aicore__ inline void PublishHeader(LocalTensor<int16_t> header, uint64_t base, bool compactPrefix) {
        header.SetValue(7, PRIVATE_PLAN);
        SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
        DataCopy(out[base + d.control], header, 16);
        if (compactPrefix) { DataCopy(out[base], header[16], 32); }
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
        const uint32_t begin = d.control - TOPK, planWidth = d.control + 16;
        for (uint32_t job = GetBlockIdx(); job < d.rows * LANES; job += GetBlockNum()) {
            const uint32_t row = job / LANES, lane = job % LANES, rank = lane * RANK_BLOCK;
            const uint64_t base = static_cast<uint64_t>(row) * planWidth;
            // Each lane owns disjoint prefix and signed-route ranges. No
            // shared plan mutation, global barrier or preparation kernel.
            const uint32_t prefixWords = begin / LANES;
            // Narrow plans have a single aligned 64-byte prefix. Lane zero
            // stages it beside the header while MTE2 fetches the route blocks.
            const bool compactPrefix = Remote::ENABLED && begin == 32;
            auto prefix = meta.Get<int16_t>()[1024 + 16];
            if (compactPrefix) {
                if (lane == 0) { DataCopy(prefix, m[base], 32); }
            } else {
                CopyBytes(readyBytes[(base + lane * prefixWords) * 2],
                          memberBytes[(base + lane * prefixWords) * 2], prefixWords * 2);
            }
            DataCopy(header, m[base + d.control], 16);
            if constexpr (!Remote::ENABLED) {
                SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
                if (lane == 0) {
                    PublishHeader(header, base, false);
                    Drain();
                }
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
            const int32_t pool = header.GetValue(4), stride = header.GetValue(6);
            if constexpr (Remote::ENABLED) {
                if (lane == 0) { PublishHeader(header, base, compactPrefix); }
            }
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
                    CopyPayload(slot, source);
                    codes.SetValue(i, -code);
                }
            }
            SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
            DataCopyExtParams routeStore{BLOCKS_PER_LANE, RANK_BLOCK * sizeof(int16_t),
                                        0, (LANES - 1) * RANK_BLOCK * sizeof(int16_t), 0};
            DataCopyPad(out[base + begin + rank], codes, routeStore);
            Drain();
        }
        WaitFlag<HardEvent::MTE3_MTE2>(1);
        WaitFlag<HardEvent::MTE3_MTE2>(2);
    }
private:
    Remote *remote = nullptr;
    DsaKvGatherTilingData d;
    TPipe pipe;
    TBuf<TPosition::VECCALC> meta, payload, pageTable, compaction;
    uint32_t nextBuffer = 0;
    GlobalTensor<int32_t> q, p, t;
    GlobalTensor<int16_t> m, out;
    GlobalTensor<uint8_t> k, v, hk, hv, memberBytes, readyBytes;
};
}
