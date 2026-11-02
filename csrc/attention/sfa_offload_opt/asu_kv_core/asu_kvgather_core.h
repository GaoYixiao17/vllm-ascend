#ifndef ASU_KVGATHER_CORE_H
#define ASU_KVGATHER_CORE_H

#include "kernel_operator.h"
#include "asu_kv_core_policy.h"

using namespace AscendC;

namespace asu_kv_core {

template <typename TilingT, typename KvT, typename RopeT, bool ResidentInit,
          typename MissMaskT, KvMissSource MissSource>
class AsuKvGatherCore {
public:
    __aicore__ inline void Init(const KvgBindings& b,
                                const TilingT* tiling,
                                uint32_t aivBase,
                                uint32_t activeAivNum,
                                TPipe* pipe)
    {
        tiling_ = tiling;
        pipe_ = pipe;

        aivBase_ = aivBase;
        activeAivNum_ = activeAivNum;
        destinationKvGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ KvT*>(b.destinationKvCache));
        destinationRopeGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ RopeT*>(b.destinationKRope));
        destinationBlockTableGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(b.destinationBlockTable));
        sourceKvGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ KvT*>(b.sourceKvCache));
        sourceRopeGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ RopeT*>(b.sourceKRope));
        sourceBlockTableGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(b.sourceBlockTable));
        reqPoolEntriesGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(b.reqPoolEntries));
        tokenPositionsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(b.tokenPositions));
        destinationSlotsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int16_t*>(b.destinationSlots));

        if constexpr (MissSource == KvMissSource::GmMask) {
            missMaskGm_.SetGlobalBuffer(
                reinterpret_cast<__gm__ MissMaskT*>(b.missMask));
        }

        const uint32_t part_query =
            tiling_->queryCount / tiling_->partitionCount;
        padSeg_ = (part_query + 15U) & ~15U;

        if constexpr (MissSource == KvMissSource::GmMask) {
            pipe_->InitBuffer(maskBuf_, padSeg_ * sizeof(MissMaskT));
        }
        pipe_->InitBuffer(tokenBuf_, padSeg_ * sizeof(int32_t));
        pipe_->InitBuffer(slotBuf_, padSeg_ * sizeof(int16_t));

        pipe_->InitBuffer(srcOffBuf_, padSeg_ * sizeof(int32_t));
        pipe_->InitBuffer(dstOffBuf_, padSeg_ * sizeof(int32_t));

        pipe_->InitBuffer(kvBuf_[0], tiling_->kvRecordElements * sizeof(KvT));
        pipe_->InitBuffer(kvBuf_[1], tiling_->kvRecordElements * sizeof(KvT));
        pipe_->InitBuffer(kvBuf_[2], tiling_->kvRecordElements * sizeof(KvT));
        pipe_->InitBuffer(kvBuf_[3], tiling_->kvRecordElements * sizeof(KvT));
        pipe_->InitBuffer(ropeBuf_[0], tiling_->ropeRecordElements * sizeof(RopeT));
        pipe_->InitBuffer(ropeBuf_[1], tiling_->ropeRecordElements * sizeof(RopeT));
        pipe_->InitBuffer(ropeBuf_[2], tiling_->ropeRecordElements * sizeof(RopeT));
        pipe_->InitBuffer(ropeBuf_[3], tiling_->ropeRecordElements * sizeof(RopeT));

        const uint32_t kvCount32 = tiling_->kvRecordElements / 2U;
        const uint32_t ropeCount32 = tiling_->ropeRecordElements / 2U;
        const uint32_t zeroCount32 =
            (kvCount32 > ropeCount32) ? kvCount32 : ropeCount32;
        pipe_->InitBuffer(zeroBuf_, zeroCount32 * sizeof(int32_t));

        if (tiling_->sourceTableWidth > 0U &&
            tiling_->sourceTableWidth <= B2_BLK_ROW_MAX_ELEMS &&
            tiling_->destinationTableWidth > 0U &&
            tiling_->destinationTableWidth <= B2_BLK_ROW_MAX_ELEMS) {
            const uint32_t srcBytes =
                ((tiling_->sourceTableWidth * static_cast<uint32_t>(sizeof(int32_t)) + 31U) / 32U) * 32U;
            const uint32_t dstBytes =
                ((tiling_->destinationTableWidth * static_cast<uint32_t>(sizeof(int32_t)) + 31U) / 32U) * 32U;
            pipe_->InitBuffer(srcBlkRowBuf_, srcBytes);
            pipe_->InitBuffer(dstBlkRowBuf_, dstBytes);
            srcBlkRowUb_ = srcBlkRowBuf_.Get<int32_t>();
            dstBlkRowUb_ = dstBlkRowBuf_.Get<int32_t>();
            blkRowsOn_ = true;
        }

        {
            auto zeroLocal = zeroBuf_.Get<int32_t>();
            zeroLocal.SetSize(zeroCount32);
            Duplicate(zeroLocal, static_cast<int32_t>(0), zeroCount32);
        }

        const uint32_t blocks_per_part = part_query / INTERLEAVE_SIZE;

        tokenIlParams_.blockCount = blocks_per_part;
        tokenIlParams_.blockLen =
            INTERLEAVE_SIZE * sizeof(int32_t) / 32U;
        tokenIlParams_.srcStride =
            (tiling_->partitionCount - 1U) * tokenIlParams_.blockLen;
        tokenIlParams_.dstStride = 0U;
        slotIlParams_.blockCount = blocks_per_part;
        slotIlParams_.blockLen =
            INTERLEAVE_SIZE * sizeof(int16_t) / 32U;
        slotIlParams_.srcStride =
            (tiling_->partitionCount - 1U) * slotIlParams_.blockLen;
        slotIlParams_.dstStride = 0U;

        if constexpr (MissSource == KvMissSource::GmMask) {
            if constexpr (sizeof(MissMaskT) == 1U) {
                maskIlParams_.blockCount = blocks_per_part;
                maskIlParams_.blockLen = INTERLEAVE_SIZE * sizeof(MissMaskT);
                maskIlParams_.srcStride =
                    (tiling_->partitionCount - 1U) * INTERLEAVE_SIZE * sizeof(MissMaskT);
                maskIlParams_.dstStride = 0U;
            } else {
                maskIlParams_.blockCount = blocks_per_part;
                maskIlParams_.blockLen = INTERLEAVE_SIZE * sizeof(MissMaskT) / 32U;
                maskIlParams_.srcStride =
                    (tiling_->partitionCount - 1U) * maskIlParams_.blockLen;
                maskIlParams_.dstStride = 0U;
            }
        }

    }

    __aicore__ inline void Process()
    {

        const uint32_t core_id = GetBlockIdx() - aivBase_;
        const uint32_t block_num = activeAivNum_;

        const uint32_t partition_count = tiling_->partitionCount;
        const uint32_t part = core_id % partition_count;
        const uint32_t req_id_start = core_id / partition_count;
        const uint32_t req_id_step = block_num / partition_count;
        const uint32_t part_query = tiling_->queryCount / partition_count;

        uint32_t query_start;
        if constexpr (ResidentInit) {
            query_start = part * part_query;
        } else {
            query_start = part * INTERLEAVE_SIZE;
        }
        if constexpr (ResidentInit) {
            ProcessResident(req_id_start, req_id_step,
                            query_start, part_query);
        } else {
            ProcessDense(req_id_start, req_id_step,
                         query_start, part_query);
        }

    }

private:

    __aicore__ inline void ProcessResident(uint32_t req_id_start,
                                           uint32_t req_id_step,
                                           uint32_t query_start,
                                           uint32_t part_query)
    {
        auto kv_local = kvBuf_[0].Get<KvT>();
        auto rope_local = ropeBuf_[0].Get<RopeT>();
        kv_local.SetSize(tiling_->kvRecordElements);
        rope_local.SetSize(tiling_->ropeRecordElements);

        for (uint32_t req_id = req_id_start;
             req_id < tiling_->reqNum;
             req_id += req_id_step) {
            const int32_t pool_entry = reqPoolEntriesGm_.GetValue(req_id);
            const bool valid_pool_entry =
                pool_entry >= 0 &&
                static_cast<uint32_t>(pool_entry) <
                    tiling_->sourcePoolCapacity;

            PreloadBlkRows(req_id, pool_entry);
            for (uint32_t query_id = query_start;
                 query_id < query_start + part_query;
                 ++query_id) {

                if (valid_pool_entry && ResidentMissGate(query_id, req_id)) {
                    const int32_t token = tokenPositionsGm_.GetValue(query_id);

                    const int32_t slot = ResidentSlot(query_id);
                    if (token >= 0 && slot >= 0) {
                        const uint64_t source_token_offset =
                            GetSourceTokenOffset(token, pool_entry);
                        const uint64_t destination_token_offset =
                            GetDestinationTokenOffset(slot, req_id);
                        if (source_token_offset != kInvalidTokenOffset &&
                            destination_token_offset != kInvalidTokenOffset) {
                            DataCopy(
                                kv_local,
                                sourceKvGm_[source_token_offset *
                                            tiling_->kvRecordElements],
                                tiling_->kvRecordElements);
                            DataCopy(
                                rope_local,
                                sourceRopeGm_[source_token_offset *
                                              tiling_->ropeRecordElements],
                                tiling_->ropeRecordElements);

                            SyncPipelines<HardEvent::MTE2_MTE3, 4, 5>(query_id);
                            DataCopy(
                                destinationKvGm_[destination_token_offset *
                                                 tiling_->kvRecordElements],
                                kv_local,
                                tiling_->kvRecordElements);
                            DataCopy(
                                destinationRopeGm_[
                                    destination_token_offset *
                                    tiling_->ropeRecordElements],
                                rope_local,
                                tiling_->ropeRecordElements);
                            SyncPipelines<HardEvent::MTE3_MTE2, 4, 5>(query_id);
                        }
                    }
                }
            }
        }
    }

    __aicore__ inline void RingStep(
        uint32_t t, uint32_t kvLen, uint32_t rpLen, uint32_t kv32N, uint32_t rp32N,
        uint32_t m,
        LocalTensor<KvT>& kvT, LocalTensor<RopeT>& rpT,
        LocalTensor<int32_t>& kv32T, LocalTensor<int32_t>& rp32T,
        LocalTensor<int32_t>& zeroT,
        LocalTensor<int32_t>& srcOffT, LocalTensor<int32_t>& dstOffT,
        event_t evL, event_t evV, event_t evS)
    {
        WaitFlag<HardEvent::MTE2_V>(evL);
        Add(kv32T, kv32T, zeroT, kv32N);
        Add(rp32T, rp32T, zeroT, rp32N);
        SetFlag<HardEvent::V_MTE3>(evV);
        WaitFlag<HardEvent::V_MTE3>(evV);
        const uint64_t dstOff = static_cast<uint64_t>(dstOffT.GetValue(t));
        DataCopy(destinationKvGm_[dstOff * kvLen], kvT, kvLen);
        DataCopy(destinationRopeGm_[dstOff * rpLen], rpT, rpLen);

        PipeBarrier<PIPE_MTE3>();
        SetFlag<HardEvent::MTE3_MTE2>(evS);
        if (t + 4U < m) {

            WaitFlag<HardEvent::MTE3_MTE2>(evS);
            const uint64_t sN = static_cast<uint64_t>(srcOffT.GetValue(t + 4U));
            DataCopy(kvT, sourceKvGm_[sN * kvLen], kvLen);
            DataCopy(rpT, sourceRopeGm_[sN * rpLen], rpLen);
            SetFlag<HardEvent::MTE2_V>(evL);
        }
    }

    __aicore__ inline void CollectMissCandidate(
        int16_t v, uint32_t i,
        LocalTensor<int32_t>& tokenT,
        LocalTensor<int32_t>& srcOffT,
        LocalTensor<int32_t>& dstOffT,
        int32_t pool_entry, uint32_t req_id, uint32_t& miss_count)
    {
        if (v > static_cast<int16_t>(-2)) {
            return;
        }
        const int32_t token = tokenT.GetValue(i);
        const int32_t slot = -static_cast<int32_t>(v) - 2;
        if (token < 0 || slot < 0) {
            return;
        }
        const uint64_t source_token_offset = GetSourceTokenOffset(token, pool_entry);
        const uint64_t destination_token_offset =
            GetDestinationTokenOffset(slot, req_id);
        if (source_token_offset == kInvalidTokenOffset ||
            destination_token_offset == kInvalidTokenOffset) {
            return;
        }
        srcOffT.SetValue(miss_count, static_cast<int32_t>(source_token_offset));
        dstOffT.SetValue(miss_count, static_cast<int32_t>(destination_token_offset));
        ++miss_count;
    }

    __aicore__ inline void ProcessDense(uint32_t req_id_start,
                                        uint32_t req_id_step,
                                        uint32_t query_start,
                                        uint32_t part_query)
    {

        const uint32_t align_seg = part_query;

        const uint32_t core_id = GetBlockIdx() - aivBase_;
        auto tokenLocal = tokenBuf_.Get<int32_t>();
        auto slotLocal = slotBuf_.Get<int16_t>();

        LocalTensor<MissMaskT> maskLocal;
        if constexpr (MissSource == KvMissSource::GmMask) {
            maskLocal = maskBuf_.template Get<MissMaskT>();
        }
        for (uint32_t req_id = req_id_start;
             req_id < tiling_->reqNum;
             req_id += req_id_step) {

            const uint64_t pair_begin =
                static_cast<uint64_t>(req_id) * tiling_->queryCount +
                query_start;
            tokenLocal.SetSize(align_seg);
            slotLocal.SetSize(align_seg);

            if (align_seg > 0U) {

                if constexpr (MissSource == KvMissSource::GmMask) {
                    maskLocal.SetSize(align_seg);
                    if constexpr (sizeof(MissMaskT) == 1U) {

                        DataCopyPadExtParams<MissMaskT> maskPadParams;
                        maskPadParams.isPad = false;
                        maskPadParams.leftPadding = 0;
                        maskPadParams.rightPadding = 0;
                        maskPadParams.paddingValue = static_cast<MissMaskT>(0);
                        DataCopyPad(maskLocal, missMaskGm_[pair_begin],
                                    maskIlParams_, maskPadParams);
                    } else {
                        DataCopy(maskLocal, missMaskGm_[pair_begin], maskIlParams_);
                    }
                }
                DataCopy(tokenLocal, tokenPositionsGm_[pair_begin], tokenIlParams_);
                DataCopy(slotLocal, destinationSlotsGm_[pair_begin], slotIlParams_);
            }

            SyncPipelines<HardEvent::MTE2_S, 6, 7>(req_id);

            const int32_t pool_entry = reqPoolEntriesGm_.GetValue(req_id);
            const bool valid_pool_entry =
                pool_entry >= 0 &&
                static_cast<uint32_t>(pool_entry) <
                    tiling_->sourcePoolCapacity;

            PreloadBlkRows(req_id, pool_entry);

            auto srcOffLocal = srcOffBuf_.Get<int32_t>();
            auto dstOffLocal = dstOffBuf_.Get<int32_t>();
            srcOffLocal.SetSize(padSeg_);
            dstOffLocal.SetSize(padSeg_);
            uint32_t miss_count = 0;

            if (valid_pool_entry) {
              if constexpr (MissSource == KvMissSource::GmMask) {

                for (uint32_t i = 0U; i < part_query; ++i) {
                    const int32_t maskVal = maskLocal.GetValue(i);
                    if (maskVal == 0) {
                        continue;
                    }
                    const int32_t token = tokenLocal.GetValue(i);
                    const int32_t slot = static_cast<int32_t>(slotLocal.GetValue(i));
                    if (token < 0 || slot < 0) {
                        continue;
                    }
                    const uint64_t source_token_offset =
                        GetSourceTokenOffset(token, pool_entry);
                    const uint64_t destination_token_offset =
                        GetDestinationTokenOffset(slot, req_id);
                    if (source_token_offset == kInvalidTokenOffset ||
                        destination_token_offset == kInvalidTokenOffset) {
                        continue;
                    }
                    srcOffLocal.SetValue(miss_count,
                                         static_cast<int32_t>(source_token_offset));
                    dstOffLocal.SetValue(miss_count,
                                         static_cast<int32_t>(destination_token_offset));
                    ++miss_count;
                }
              } else {
                auto slot32Local = slotLocal.template ReinterpretCast<int32_t>();
                const uint32_t n_words = part_query >> 1U;
                slot32Local.SetSize(n_words);
                uint32_t w = 0U;
                for (; w + 4U <= n_words; w += 4U) {
                    const int32_t q0 = slot32Local.GetValue(w);
                    const int32_t q1 = slot32Local.GetValue(w + 1U);
                    const int32_t q2 = slot32Local.GetValue(w + 2U);
                    const int32_t q3 = slot32Local.GetValue(w + 3U);
                    const uint32_t e0 = w << 1U;
                    CollectMissCandidate(static_cast<int16_t>(q0), e0,
                                         tokenLocal, srcOffLocal, dstOffLocal,
                                         pool_entry, req_id, miss_count);
                    CollectMissCandidate(static_cast<int16_t>(q0 >> 16), e0 + 1U,
                                         tokenLocal, srcOffLocal, dstOffLocal,
                                         pool_entry, req_id, miss_count);
                    CollectMissCandidate(static_cast<int16_t>(q1), e0 + 2U,
                                         tokenLocal, srcOffLocal, dstOffLocal,
                                         pool_entry, req_id, miss_count);
                    CollectMissCandidate(static_cast<int16_t>(q1 >> 16), e0 + 3U,
                                         tokenLocal, srcOffLocal, dstOffLocal,
                                         pool_entry, req_id, miss_count);
                    CollectMissCandidate(static_cast<int16_t>(q2), e0 + 4U,
                                         tokenLocal, srcOffLocal, dstOffLocal,
                                         pool_entry, req_id, miss_count);
                    CollectMissCandidate(static_cast<int16_t>(q2 >> 16), e0 + 5U,
                                         tokenLocal, srcOffLocal, dstOffLocal,
                                         pool_entry, req_id, miss_count);
                    CollectMissCandidate(static_cast<int16_t>(q3), e0 + 6U,
                                         tokenLocal, srcOffLocal, dstOffLocal,
                                         pool_entry, req_id, miss_count);
                    CollectMissCandidate(static_cast<int16_t>(q3 >> 16), e0 + 7U,
                                         tokenLocal, srcOffLocal, dstOffLocal,
                                         pool_entry, req_id, miss_count);
                }
                for (; w < n_words; ++w) {
                    const int32_t q = slot32Local.GetValue(w);
                    const uint32_t e = w << 1U;
                    CollectMissCandidate(static_cast<int16_t>(q), e,
                                         tokenLocal, srcOffLocal, dstOffLocal,
                                         pool_entry, req_id, miss_count);
                    CollectMissCandidate(static_cast<int16_t>(q >> 16), e + 1U,
                                         tokenLocal, srcOffLocal, dstOffLocal,
                                         pool_entry, req_id, miss_count);
                }
                if ((part_query & 1U) != 0U) {
                    const uint32_t last = part_query - 1U;
                    CollectMissCandidate(slotLocal.GetValue(last), last, tokenLocal,
                                         srcOffLocal, dstOffLocal, pool_entry,
                                         req_id, miss_count);
                }
              }
            }

            const uint32_t m = miss_count;
            const uint32_t kvLen = tiling_->kvRecordElements;
            const uint32_t ropeLen = tiling_->ropeRecordElements;
            auto kv0 = kvBuf_[0].Get<KvT>();
            auto kv1 = kvBuf_[1].Get<KvT>();
            auto rp0 = ropeBuf_[0].Get<RopeT>();
            auto rp1 = ropeBuf_[1].Get<RopeT>();
            kv0.SetSize(kvLen);
            kv1.SetSize(kvLen);
            rp0.SetSize(ropeLen);
            rp1.SetSize(ropeLen);

            constexpr event_t EV_L0 = static_cast<event_t>(0);
            constexpr event_t EV_L1 = static_cast<event_t>(1);
            constexpr event_t EV_L2 = static_cast<event_t>(2);
            constexpr event_t EV_L3 = static_cast<event_t>(3);
            constexpr event_t EV_V0 = static_cast<event_t>(0);
            constexpr event_t EV_V1 = static_cast<event_t>(1);
            constexpr event_t EV_V2 = static_cast<event_t>(2);
            constexpr event_t EV_V3 = static_cast<event_t>(3);
            constexpr event_t EV_S0 = static_cast<event_t>(0);
            constexpr event_t EV_S1 = static_cast<event_t>(1);
            constexpr event_t EV_S2 = static_cast<event_t>(2);
            constexpr event_t EV_S3 = static_cast<event_t>(3);
            const uint32_t kv32N = kvLen / 2U;
            const uint32_t rp32N = ropeLen / 2U;
            const uint32_t z32N = (kv32N > rp32N) ? kv32N : rp32N;
            auto zeroI32 = zeroBuf_.Get<int32_t>();
            zeroI32.SetSize(z32N);

            auto kvA = kvBuf_[0].Get<KvT>();
            auto kvB = kvBuf_[1].Get<KvT>();
            auto kvC = kvBuf_[2].Get<KvT>();
            auto kvD = kvBuf_[3].Get<KvT>();
            auto rpA = ropeBuf_[0].Get<RopeT>();
            auto rpB = ropeBuf_[1].Get<RopeT>();
            auto rpC = ropeBuf_[2].Get<RopeT>();
            auto rpD = ropeBuf_[3].Get<RopeT>();
            kvA.SetSize(kvLen); kvB.SetSize(kvLen); kvC.SetSize(kvLen); kvD.SetSize(kvLen);
            rpA.SetSize(ropeLen); rpB.SetSize(ropeLen); rpC.SetSize(ropeLen); rpD.SetSize(ropeLen);
            auto kv32A = kvA.template ReinterpretCast<int32_t>();
            auto kv32B = kvB.template ReinterpretCast<int32_t>();
            auto kv32C = kvC.template ReinterpretCast<int32_t>();
            auto kv32D = kvD.template ReinterpretCast<int32_t>();
            auto rp32A = rpA.template ReinterpretCast<int32_t>();
            auto rp32B = rpB.template ReinterpretCast<int32_t>();
            auto rp32C = rpC.template ReinterpretCast<int32_t>();
            auto rp32D = rpD.template ReinterpretCast<int32_t>();
            kv32A.SetSize(kv32N); kv32B.SetSize(kv32N); kv32C.SetSize(kv32N); kv32D.SetSize(kv32N);
            rp32A.SetSize(rp32N); rp32B.SetSize(rp32N); rp32C.SetSize(rp32N); rp32D.SetSize(rp32N);

            if (m > 0U) {
                const uint64_t s0 = static_cast<uint64_t>(srcOffLocal.GetValue(0U));
                DataCopy(kvA, sourceKvGm_[s0 * kvLen], kvLen);
                DataCopy(rpA, sourceRopeGm_[s0 * ropeLen], ropeLen);
                SetFlag<HardEvent::MTE2_V>(EV_L0);
            }
            if (m > 1U) {
                const uint64_t s1 = static_cast<uint64_t>(srcOffLocal.GetValue(1U));
                DataCopy(kvB, sourceKvGm_[s1 * kvLen], kvLen);
                DataCopy(rpB, sourceRopeGm_[s1 * ropeLen], ropeLen);
                SetFlag<HardEvent::MTE2_V>(EV_L1);
            }
            if (m > 2U) {
                const uint64_t s2 = static_cast<uint64_t>(srcOffLocal.GetValue(2U));
                DataCopy(kvC, sourceKvGm_[s2 * kvLen], kvLen);
                DataCopy(rpC, sourceRopeGm_[s2 * ropeLen], ropeLen);
                SetFlag<HardEvent::MTE2_V>(EV_L2);
            }
            if (m > 3U) {
                const uint64_t s3 = static_cast<uint64_t>(srcOffLocal.GetValue(3U));
                DataCopy(kvD, sourceKvGm_[s3 * kvLen], kvLen);
                DataCopy(rpD, sourceRopeGm_[s3 * ropeLen], ropeLen);
                SetFlag<HardEvent::MTE2_V>(EV_L3);
            }

            if (miss_count == 0U) {
                continue;
            }

            uint32_t t = 0U;
            for (; t + 3U < m; t += 4U) {
                RingStep(t,        kvLen, ropeLen, kv32N, rp32N, m,
                         kvA, rpA, kv32A, rp32A, zeroI32, srcOffLocal, dstOffLocal,
                         EV_L0, EV_V0, EV_S0);
                RingStep(t + 1U,   kvLen, ropeLen, kv32N, rp32N, m,
                         kvB, rpB, kv32B, rp32B, zeroI32, srcOffLocal, dstOffLocal,
                         EV_L1, EV_V1, EV_S1);
                RingStep(t + 2U,   kvLen, ropeLen, kv32N, rp32N, m,
                         kvC, rpC, kv32C, rp32C, zeroI32, srcOffLocal, dstOffLocal,
                         EV_L2, EV_V2, EV_S2);
                RingStep(t + 3U,   kvLen, ropeLen, kv32N, rp32N, m,
                         kvD, rpD, kv32D, rp32D, zeroI32, srcOffLocal, dstOffLocal,
                         EV_L3, EV_V3, EV_S3);
            }
            if (t < m) {
                RingStep(t,        kvLen, ropeLen, kv32N, rp32N, m,
                         kvA, rpA, kv32A, rp32A, zeroI32, srcOffLocal, dstOffLocal,
                         EV_L0, EV_V0, EV_S0);
            }
            if (t + 1U < m) {
                RingStep(t + 1U,   kvLen, ropeLen, kv32N, rp32N, m,
                         kvB, rpB, kv32B, rp32B, zeroI32, srcOffLocal, dstOffLocal,
                         EV_L1, EV_V1, EV_S1);
            }
            if (t + 2U < m) {
                RingStep(t + 2U,   kvLen, ropeLen, kv32N, rp32N, m,
                         kvC, rpC, kv32C, rp32C, zeroI32, srcOffLocal, dstOffLocal,
                         EV_L2, EV_V2, EV_S2);
            }

            for (uint32_t j = 0U; j < 4U; ++j) {
                if (j >= m) {
                    break;
                }
                const uint32_t idx = (m - 1U - j) & 3U;
                if (idx == 0U) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EV_S0);
                } else if (idx == 1U) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EV_S1);
                } else if (idx == 2U) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EV_S2);
                } else {
                    WaitFlag<HardEvent::MTE3_MTE2>(EV_S3);
                }
            }

        }
    }

    __aicore__ inline bool ResidentMissGate(uint32_t query_id, uint32_t req_id) const {
        if constexpr (MissSource == KvMissSource::SlotEncoding) {
            return A2IsNewAlloc(destinationSlotsGm_.GetValue(query_id));
        } else {
            return missMaskGm_.GetValue(req_id) != 0;
        }
    }

    __aicore__ inline int32_t ResidentSlot(uint32_t query_id) const {
        const int16_t v = destinationSlotsGm_.GetValue(query_id);
        if constexpr (MissSource == KvMissSource::SlotEncoding) {
            return A2Decode(v);
        } else {
            return static_cast<int32_t>(v);
        }
    }

    __aicore__ inline uint64_t GetSourceTokenOffset(int32_t token,
                                                    int32_t pool_entry)
    {
        if (token < 0) {
            return kInvalidTokenOffset;
        }
        const uint32_t source_logical_block =
            static_cast<uint32_t>(token) / tiling_->blockSize;
        const uint32_t source_block_offset =
            static_cast<uint32_t>(token) % tiling_->blockSize;
        if (source_logical_block >= tiling_->sourceTableWidth) {
            return kInvalidTokenOffset;
        }

        int32_t source_physical_block;
        if (blkRowsOn_ && pool_entry == loadedPoolEntry_) {
            source_physical_block = srcBlkRowUb_.GetValue(source_logical_block);
        } else {
            source_physical_block = sourceBlockTableGm_.GetValue(
                static_cast<uint64_t>(pool_entry) * tiling_->sourceTableWidth +
                source_logical_block);
        }
        if (source_physical_block < 0 ||
            static_cast<uint32_t>(source_physical_block) >=
                tiling_->sourcePhysicalBlockCount) {
            return kInvalidTokenOffset;
        }
        return (static_cast<uint64_t>(source_physical_block) *
                    tiling_->blockSize +
                source_block_offset);
    }

    __aicore__ inline uint64_t GetDestinationTokenOffset(int32_t slot,
                                                         uint32_t req_id)
    {
        if (slot < 0) {
            return kInvalidTokenOffset;
        }
        const uint32_t destination_logical_block =
            static_cast<uint32_t>(slot) / tiling_->blockSize;
        const uint32_t destination_block_offset =
            static_cast<uint32_t>(slot) % tiling_->blockSize;
        if (destination_logical_block >= tiling_->destinationTableWidth) {
            return kInvalidTokenOffset;
        }

        int32_t destination_physical_block;
        if (blkRowsOn_ && req_id == loadedReqId_) {
            destination_physical_block = dstBlkRowUb_.GetValue(destination_logical_block);
        } else {
            destination_physical_block = destinationBlockTableGm_.GetValue(
                static_cast<uint64_t>(req_id) *
                    tiling_->destinationTableWidth +
                destination_logical_block);
        }
        if (destination_physical_block < 0 ||
            static_cast<uint32_t>(destination_physical_block) >=
                tiling_->destinationPhysicalBlockCount) {
            return kInvalidTokenOffset;
        }
        return (static_cast<uint64_t>(destination_physical_block) *
                    tiling_->blockSize +
                destination_block_offset);
    }

    __aicore__ inline void PreloadBlkRows(uint32_t req_id, int32_t pool_entry)
    {
        if (!blkRowsOn_) {
            return;
        }
        {

            DataCopyParams cp;
            cp.blockCount = 1U;
            cp.blockLen = tiling_->destinationTableWidth * static_cast<uint32_t>(sizeof(int32_t)) / 32U;
            cp.srcStride = 0U;
            cp.dstStride = 0U;
            DataCopy(
                dstBlkRowUb_,
                destinationBlockTableGm_[static_cast<uint64_t>(req_id) * tiling_->destinationTableWidth],
                cp);
        }
        if (pool_entry >= 0 &&
            static_cast<uint32_t>(pool_entry) < tiling_->sourcePoolCapacity) {

            DataCopyParams cp;
            cp.blockCount = 1U;
            cp.blockLen = tiling_->sourceTableWidth * static_cast<uint32_t>(sizeof(int32_t)) / 32U;
            cp.srcStride = 0U;
            cp.dstStride = 0U;
            DataCopy(
                srcBlkRowUb_,
                sourceBlockTableGm_[static_cast<uint64_t>(pool_entry) * tiling_->sourceTableWidth],
                cp);
            loadedPoolEntry_ = pool_entry;
        } else {
            loadedPoolEntry_ = -1;
        }
        loadedReqId_ = req_id;

        SyncPipelines<HardEvent::MTE2_S, 4, 5>(req_id);
    }

    template <HardEvent event, uint8_t ID_A, uint8_t ID_B>
    __aicore__ inline void SyncPipelines(uint32_t pp)
    {
        const event_t event_id = static_cast<event_t>((pp & 1U) ? ID_B : ID_A);
        SetFlag<event>(event_id);
        WaitFlag<event>(event_id);
    }

    static constexpr uint64_t kInvalidTokenOffset =
        static_cast<uint64_t>(-1);

    static constexpr uint32_t B2_BLK_ROW_MAX_ELEMS = 1024U;

    const TilingT* tiling_;
    TPipe* pipe_;
    uint32_t padSeg_ = 0U;
    DataCopyParams tokenIlParams_;
    DataCopyParams slotIlParams_;

    TBuf<TPosition::VECCALC> maskBuf_;
    typename MissCopyTraits<MissMaskT>::ParamsT maskIlParams_;
    GlobalTensor<MissMaskT> missMaskGm_;
    TBuf<TPosition::VECCALC> tokenBuf_;
    TBuf<TPosition::VECCALC> slotBuf_;
    TBuf<TPosition::VECCALC> srcOffBuf_;
    TBuf<TPosition::VECCALC> dstOffBuf_;
    TBuf<TPosition::VECCALC> kvBuf_[4];
    TBuf<TPosition::VECCALC> ropeBuf_[4];
    TBuf<TPosition::VECCALC> zeroBuf_;

    TBuf<TPosition::VECCALC> srcBlkRowBuf_;
    TBuf<TPosition::VECCALC> dstBlkRowBuf_;

    LocalTensor<int32_t> srcBlkRowUb_;
    LocalTensor<int32_t> dstBlkRowUb_;
    bool blkRowsOn_ = false;
    uint32_t loadedReqId_ = 0xFFFFFFFFU;
    int32_t loadedPoolEntry_ = -1;
    uint32_t aivBase_ = 0U;
    uint32_t activeAivNum_ = 0U;
    GlobalTensor<KvT> destinationKvGm_;
    GlobalTensor<RopeT> destinationRopeGm_;
    GlobalTensor<int32_t> destinationBlockTableGm_;
    GlobalTensor<KvT> sourceKvGm_;
    GlobalTensor<RopeT> sourceRopeGm_;
    GlobalTensor<int32_t> sourceBlockTableGm_;
    GlobalTensor<int32_t> reqPoolEntriesGm_;
    GlobalTensor<int32_t> tokenPositionsGm_;
    GlobalTensor<int16_t> destinationSlotsGm_;
};

}

#endif
