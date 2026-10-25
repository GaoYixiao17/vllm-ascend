#include "kernel_operator.h"

#if (__CCE_AICORE__ == 310)
#include "arch35/dsa_lookup_simt.h"
#endif

using namespace AscendC;

namespace {

// 几何随 MTP 变化（SLOT_COUNT / FREE_SLOT_COUNT / FREE_HEAD_STRIDE / ROWS_PER_REQUEST），
// 由 tiling 从 mtp 属性 + 输入张量 shape 派生后作为 runtime 成员传入（见 Init）。
// 每行 free 与每段 free 是设计不变量，固定 2048 / 1024。
constexpr uint32_t FREE_SLOT_PER_ROW = 2048U;
constexpr uint32_t FREE_SLOT_HALF = FREE_SLOT_PER_ROW / 2U;  // 1024（每核 free 段）
constexpr uint32_t QUERY_COUNT = 2U * 1024U;
constexpr uint32_t QUERY_HALF = 1U * 1024U;
// Stream the forward index in 16K-entry tiles; a tile also fits all physical slots.
constexpr uint32_t INDEX_TILE_BITS = 14U;
constexpr uint32_t INDEX_TILE_LEN = 1U << INDEX_TILE_BITS;
constexpr uint32_t MAX_QUERY_ROWS = 4U;
constexpr uint32_t MAX_METADATA_ROWS = 512U;
constexpr uint32_t FREE_HEAD_SEG_STRIDE = 16U;  // 每段 head 独占一个 64B cache line（16 int32）
constexpr uint32_t PREDICTION_START_OFFSET = 1U;
constexpr uint32_t RECONCILE_REQUIRED_OFFSET = 2U;
constexpr uint32_t PLAN_STORAGE = 16400U;
constexpr uint32_t PLAN_CONTROL = 16384U;
constexpr uint32_t PLAN_BEGIN = PLAN_CONTROL - QUERY_COUNT;
// Each TopK half publishes its own (miss count, safe marker).
constexpr uint32_t PLAN_MISS_DESCRIPTOR = PLAN_BEGIN - 32U;
constexpr int16_t PLAN_MISS_READY = 0x5A4E;
constexpr int16_t PLAN_SHARED_PREFETCH_READY = 0x5A51;
constexpr uint32_t PLAN_STATUS = QUERY_COUNT + 16U;
constexpr uint32_t PLAN_PAGE = 128U;
constexpr int16_t PLAN_READY = 0x5A4D;
constexpr int16_t PLAN_EXTERNAL = 0x5A45;
constexpr int16_t PLAN_DIRECT = 0x5A44;
constexpr int16_t ROW_PRIVATE_PLAN = 0x5A52;
constexpr int16_t CURRENT_KV_DESCRIPTOR_MARKER = 0x5A57;
constexpr int32_t NOT_FOUND = -1;
constexpr uint32_t LOOKUP_PHASE_SHIFT = 3U;
constexpr uint32_t LOOKUP_PHASE_MASK = 3U;
constexpr uint32_t LOOKUP_PHASE_NORMAL = 0U;
constexpr uint32_t LOOKUP_PHASE_PREDICT = 1U;
constexpr uint32_t LOOKUP_PHASE_RECONCILE = 2U;
constexpr uint32_t PENDING_TAG = 1U << 31U;
constexpr uint32_t REFERENCE_BIT = 1U << 30U;
constexpr uint32_t TOKEN_ID_MASK = REFERENCE_BIT - 1U;
constexpr int32_t DENSE_ROW_MODE = 1;
constexpr int32_t SPARSE_ROW_MODE = 2;
// Each physical half owns disjoint free slots. Query rows allocate their
// misses independently; Maintain commits one persistent copy per token.
template <bool COMPACT_PLAN>
class KernelDsaLookup {
public:
    __aicore__ inline KernelDsaLookup() {}

    __aicore__ inline void Init(GM_ADDR tokenPositionToResidentSlot,
                                GM_ADDR residentSlotToTokenPosition,
                                GM_ADDR freeResidentSlots,
                                GM_ADDR freeListState,
                                GM_ADDR requestPoolIndices,
                                GM_ADDR topkTokenPositions,
                                GM_ADDR requestModes,
                                GM_ADDR sequenceTailBlockStarts,
                                GM_ADDR residentTailBlockStarts,
                                GM_ADDR residentSlots,
                                GM_ADDR missMask,
                                GM_ADDR attentionSlots,
                                GM_ADDR planRows, GM_ADDR planMembership, GM_ADDR planIndices,
                                GM_ADDR planTable, GM_ADDR planLengths, GM_ADDR planStatus,
                                uint32_t planTokens, uint32_t cacheStride,
                                uint32_t numRequests,
                                uint32_t poolCapacity,
                                uint32_t indexWidth,
                                uint32_t rowsPerRequest,
                                uint32_t rowsPerGroup,
                                uint32_t slotCount,
                                uint32_t freeSlotCount,
                                uint32_t freeHeadStride,
                                TPipe* pipe)
    {
        planTokens_ = planTokens;
        cacheStride_ = cacheStride;
        planRowsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planRows), numRequests);
        planMembershipGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(planMembership));
        planIndicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planIndices));
        planTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planTable));
        planLengthsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planLengths));
        planStatusGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(planStatus));
        pipe_ = pipe;
        numRequests_ = numRequests;
        poolCapacity_ = poolCapacity;
        indexWidth_ = indexWidth;
        indexTileCount_ = indexWidth_ / INDEX_TILE_LEN;
        rowsPerRequest_ = rowsPerRequest;
        rowsPerGroup_ = rowsPerGroup;
        slotCount_ = slotCount;
        freeSlotCount_ = freeSlotCount;
        freeHeadStride_ = freeHeadStride;

        tokenPositionToResidentSlotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tokenPositionToResidentSlot),
            static_cast<uint64_t>(poolCapacity_) * indexWidth_);
        residentSlotToTokenPositionGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(residentSlotToTokenPosition),
            static_cast<uint64_t>(poolCapacity_) * slotCount_);
        freeResidentSlotsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(freeResidentSlots),
            static_cast<uint64_t>(poolCapacity_) * freeSlotCount_);
        freeListStateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(freeListState),
            static_cast<uint64_t>(poolCapacity_) * freeHeadStride_);
        requestPoolIndicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(requestPoolIndices), numRequests_);
        topkTokenPositionsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topkTokenPositions),
            static_cast<uint64_t>(numRequests_) * QUERY_COUNT);
        requestModesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(requestModes), numRequests_);
        sequenceTailBlockStartsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(sequenceTailBlockStarts), numRequests_);
        residentTailBlockStartsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(residentTailBlockStarts), numRequests_);
        residentSlotsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(residentSlots),
            static_cast<uint64_t>(numRequests_) * QUERY_COUNT);
        missMaskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(missMask),
            static_cast<uint64_t>(numRequests_) * QUERY_COUNT);
        attentionSlotsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(attentionSlots),
            static_cast<uint64_t>(numRequests_) * QUERY_COUNT);

        if (planTokens_ != 0U) { pipe_->InitBuffer(planBuf_, QUERY_HALF * sizeof(int16_t)); }
        pipe_->InitBuffer(queryBuf_, rowsPerGroup_ * QUERY_HALF * sizeof(int32_t));
        pipe_->InitBuffer(freeResidentSlotsBuf_, FREE_SLOT_HALF * sizeof(int32_t));
        pipe_->InitBuffer(tokenPositionToResidentSlotBufA_, INDEX_TILE_LEN * sizeof(int32_t));
        pipe_->InitBuffer(outBuf_, rowsPerGroup_ * QUERY_HALF * sizeof(int32_t));
        pipe_->InitBuffer(missBuf_, QUERY_HALF * sizeof(int32_t));
        pipe_->InitBuffer(deltaBuf_, rowsPerGroup_ * QUERY_HALF * sizeof(int32_t));
        pipe_->InitBuffer(clampBuf_, rowsPerGroup_ * QUERY_HALF * sizeof(int32_t));
        pipe_->InitBuffer(helperBuf_, rowsPerGroup_ * QUERY_HALF * sizeof(int32_t));
        pipe_->InitBuffer(maskBuf_, rowsPerGroup_ * QUERY_HALF * sizeof(uint8_t));
        pipe_->InitBuffer(historyMaskBuf_, rowsPerGroup_ * QUERY_HALF * sizeof(uint8_t));
        pipe_->InitBuffer(mappedTailBuf_, rowsPerGroup_ * QUERY_HALF * sizeof(int32_t));
        metadataStride_ = numRequests_ <= MAX_METADATA_ROWS ? numRequests_ : 8U;
        pipe_->InitBuffer(metadataBuf_,
                          static_cast<uint64_t>(metadataStride_) * 4U * sizeof(int32_t));
    }

    __aicore__ inline void InitPreparation(GM_ADDR rawTopk, GM_ADDR rawIds,
        GM_ADDR rawLengths, GM_ADDR rawCumulative, GM_ADDR rawTable,
        GM_ADDR prepared, uint32_t mode, uint32_t columns, uint32_t idWordStride, uint32_t writeHost) {
        prepareMode_ = mode & 3U;
        lookupPhase_ = (mode >> LOOKUP_PHASE_SHIFT) & LOOKUP_PHASE_MASK;
        writeHost_ = writeHost;
        idWordStride_ = idWordStride;
        tableColumns_ = columns;
        if (mode == 0U) { return; }
        rawTopkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rawTopk));
        rawIdsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rawIds));
        rawLengthsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rawLengths));
        rawCumulativeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rawCumulative));
        rawTableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rawTable));
        auto ptr = reinterpret_cast<__gm__ int32_t*>(prepared);
        topkTokenPositionsGm_.SetGlobalBuffer(ptr); ptr += numRequests_ * QUERY_COUNT;
        requestPoolIndicesGm_.SetGlobalBuffer(ptr); ptr += numRequests_;
        requestModesGm_.SetGlobalBuffer(ptr); ptr += numRequests_;
        sequenceTailBlockStartsGm_.SetGlobalBuffer(ptr); ptr += numRequests_;
        residentTailBlockStartsGm_.SetGlobalBuffer(ptr); ptr += numRequests_;
        planRowsGm_.SetGlobalBuffer(ptr); ptr += numRequests_;
        maintainModesGm_.SetGlobalBuffer(ptr); ptr += numRequests_;
        compactQueryGm_.SetGlobalBuffer(ptr); ptr += planTokens_ * QUERY_COUNT;
        currentSlotsGm_.SetGlobalBuffer(ptr); ptr += planTokens_;
        commonGm_.SetGlobalBuffer(ptr); ptr += planTokens_ * 6U;
        compactTableGm_.SetGlobalBuffer(ptr);
        if (lookupPhase_ == LOOKUP_PHASE_RECONCILE) {
            const uint64_t offset = numRequests_ * (QUERY_COUNT + 6U) +
                planTokens_ * (QUERY_COUNT + 7U + tableColumns_);
            ptr = reinterpret_cast<__gm__ int32_t*>(prepared) + (offset + 7U) / 8U * 8U;
            leaderPlanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(ptr));
        }
    }

    __aicore__ inline uint32_t TailPageSize() const {
        const uint32_t extra = cacheStride_ > slotCount_ ? cacheStride_ - slotCount_ : 0U;
        const uint32_t page = extra / 3U;
        return prepareMode_ != 0U && extra == 3U * page && page >= rowsPerRequest_ &&
            (page & (page - 1U)) == 0U ? page : 0U;
    }

    __aicore__ inline int32_t HistoryBoundary(uint32_t row) {
        return ReadMetadata(TailPageSize() != 0U ? residentTailBlockStartsGm_ :
            sequenceTailBlockStartsGm_, TailPageSize() != 0U ? 3U : 2U, row);
    }

    __aicore__ inline int32_t ReadRawPool(uint32_t request) {
        if (idWordStride_ == 2U && rawIdsGm_.GetValue(request * 2U + 1U) != 0) { return NOT_FOUND; }
        const int32_t id = rawIdsGm_.GetValue(request * idWordStride_);
        return id > 0 && static_cast<uint32_t>(id) <= poolCapacity_ ? id - 1 : NOT_FOUND;
    }

    // UB blocks are 32 bytes; GM strides below are bytes. Store the six
    // row fields together without touching another core's adjacent row.
    __aicore__ inline void StoreRowMetadata(uint32_t row, int32_t pool,
        int32_t mode, int32_t prefix, int32_t token, int32_t maintainMode) {
        auto scratch = missBuf_.Get<int32_t>();
        constexpr uint32_t BLOCK = 32U / sizeof(int32_t);
        scratch.SetValue(0, pool);
        scratch.SetValue(BLOCK, mode);
        scratch.SetValue(2U * BLOCK, prefix);
        const uint32_t page = TailPageSize();
        scratch.SetValue(3U * BLOCK, page != 0U ?
            prefix / static_cast<int32_t>(page) * page : static_cast<int32_t>(slotCount_));
        scratch.SetValue(4U * BLOCK, token);
        scratch.SetValue(5U * BLOCK, maintainMode);
        SyncPipelines<HardEvent::S_MTE3>();
        DataCopyExtParams p{6U, sizeof(int32_t), 0U,
            (numRequests_ - 1U) * static_cast<uint32_t>(sizeof(int32_t)), 0U};
        DataCopyPad(requestPoolIndicesGm_[row], scratch, p);
        DrainOutputs();
    }

    __aicore__ inline void StoreTokenMetadata(uint32_t token, int32_t slot,
        int32_t length, int32_t idLow, int32_t idHigh, int32_t prefix,
        int32_t visible, int32_t cumulative) {
        auto scratch = missBuf_.Get<int32_t>();
        constexpr uint32_t BLOCK = 32U / sizeof(int32_t);
        const uint32_t stride = (planTokens_ - 1U) * sizeof(int32_t);
        scratch.SetValue(0, slot);
        scratch.SetValue(BLOCK, length);
        SyncPipelines<HardEvent::S_MTE3>();
        // current_slots immediately precedes the common threshold array.
        DataCopyExtParams pair{2U, sizeof(int32_t), 0U, stride, 0U};
        DataCopyPad(currentSlotsGm_[token], scratch, pair);
        DrainOutputs();
        scratch.SetValue(0, idLow);
        scratch.SetValue(1, idHigh);
        SyncPipelines<HardEvent::S_MTE3>();
        DataCopyExtParams id{1U, 2U * sizeof(int32_t), 0U, 0U, 0U};
        DataCopyPad(commonGm_[planTokens_ + token * 2U], scratch, id);
        DrainOutputs();
        scratch.SetValue(0, prefix);
        scratch.SetValue(BLOCK, visible);
        scratch.SetValue(2U * BLOCK, cumulative);
        SyncPipelines<HardEvent::S_MTE3>();
        DataCopyExtParams triple{3U, sizeof(int32_t), 0U, stride, 0U};
        DataCopyPad(commonGm_[3U * planTokens_ + token], scratch, triple);
        DrainOutputs();
    }

    __aicore__ inline void Prepare() {
        auto values = queryBuf_.Get<int32_t>();
        auto scratch = helperBuf_.Get<int32_t>();
        auto other = deltaBuf_.Get<int32_t>();
        auto mask = maskBuf_.Get<uint8_t>();
        const uint32_t requests = numRequests_ / rowsPerRequest_;
        // A compressed prediction carries one query per request. Keep the
        // full Q-row state layout and original cumulative lengths so history
        // and tail boundaries remain identical to formal Lookup.
        const bool anchorPrediction = lookupPhase_ == LOOKUP_PHASE_PREDICT &&
            rowsPerRequest_ > 1U && planTokens_ == requests;
        // All source metadata is immutable. Each job owns one TopK half.
        for (uint32_t job = GetBlockIdx(); job < numRequests_ * 2U; job += GetBlockNum()) {
            const uint32_t row = job / 2U, half = job % 2U;
            const uint32_t req = row / rowsPerRequest_, local = row % rowsPerRequest_;
            const int32_t start = req == 0U ? 0 : rawCumulativeGm_.GetValue(req - 1U);
            const int32_t end = rawCumulativeGm_.GetValue(req);
            const int32_t token = anchorPrediction ? static_cast<int32_t>(req) : start + local;
            const bool present = anchorPrediction ? local == 0U :
                token >= 0 && token < end && static_cast<uint32_t>(token) < planTokens_;
            const int32_t pool = ReadRawPool(req);
            const int32_t length = rawLengthsGm_.GetValue(req);
            const int32_t prefix = length > end - start ? length - (end - start) : 0;
            const int32_t limit = length - (end - start) + local + 1;
            const bool active = present && (!anchorPrediction || end > start) &&
                pool >= 0 && static_cast<uint32_t>(pool) < poolCapacity_;
            if (active && limit > 0) {
                DataCopy(values, rawTopkGm_[static_cast<uint64_t>(token) * QUERY_COUNT + half * QUERY_HALF], QUERY_HALF);
                SyncPipelines<HardEvent::MTE2_V>();
                const int32_t upper = limit < static_cast<int32_t>(indexWidth_)
                    ? limit - 1 : static_cast<int32_t>(indexWidth_ - 1U);
                Relu(scratch, values, QUERY_HALF);
                Adds(other, scratch, -upper, QUERY_HALF);
                Relu(other, other, QUERY_HALF);
                Sub(scratch, scratch, other, QUERY_HALF);
                Compare(mask, values, scratch, CMPMODE::EQ, QUERY_HALF);
                Duplicate(other, NOT_FOUND, QUERY_HALF);
                PipeBarrier<PIPE_V>();
                auto vf = values.ReinterpretCast<float>();
                auto nf = other.ReinterpretCast<float>();
                Select(vf, mask, vf, nf, SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
            } else { Duplicate(values, NOT_FOUND, QUERY_HALF); }
            SyncPipelines<HardEvent::V_MTE3>();
            DataCopy(topkTokenPositionsGm_[static_cast<uint64_t>(row) * QUERY_COUNT + half * QUERY_HALF], values, QUERY_HALF);
            if (present) {
                DataCopy(compactQueryGm_[static_cast<uint64_t>(token) * QUERY_COUNT + half * QUERY_HALF], values, QUERY_HALF);
            }
            DrainOutputs();
            if (half != 0U) { continue; }
            StoreRowMetadata(row, active ? pool : NOT_FOUND,
                active ? SPARSE_ROW_MODE : 0, active ? prefix : 0,
                present ? token : NOT_FOUND, active ? 3 : 0);
            if (!present) { continue; }
            const uint32_t page = TailPageSize();
            const int32_t position = prefix + local;
            const int32_t current = page != 0U ? slotCount_ + ((position / page) % 2U) * 2U * page + position % page :
                slotCount_ + local;
            const int32_t sink = token / rowsPerRequest_ * cacheStride_ + slotCount_ +
                (page != 0U ? page + token % page : rowsPerRequest_ + token % rowsPerRequest_);
            const int32_t rawId = rawIdsGm_.GetValue(req * idWordStride_);
            StoreTokenMetadata(token,
                active ? pool * cacheStride_ + current : sink,
                length, rawId,
                idWordStride_ == 2U ? rawIdsGm_.GetValue(req * 2U + 1U) : (rawId < 0 ? -1 : 0),
                prefix, limit, token + 1);
#if (__CCE_AICORE__ == 310)
            if (lookupPhase_ == LOOKUP_PHASE_RECONCILE) {
                auto pendingSlots = planBuf_.Get<int16_t>();
                Duplicate(pendingSlots, static_cast<int16_t>(0), QUERY_HALF);
                SyncPipelines<HardEvent::V_MTE3>();
                const uint64_t planBase = static_cast<uint64_t>(token) * planStorage_ + planBegin_;
                DataCopy(leaderPlanGm_[planBase], pendingSlots, QUERY_HALF);
                DataCopy(leaderPlanGm_[planBase + QUERY_HALF], pendingSlots, QUERY_HALF);
                DrainOutputs();
            }
#endif

            for (uint32_t col = 0; col < tableColumns_; col += QUERY_HALF) {
                const uint32_t count = tableColumns_ - col < QUERY_HALF ? tableColumns_ - col : QUERY_HALF;
                DataCopyExtParams p{1U, count * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
                DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0};
                DataCopyPad(values, rawTableGm_[static_cast<uint64_t>(req) * tableColumns_ + col], p, pad);
                SyncPipelines<HardEvent::MTE2_MTE3>();
                DataCopyPad(compactTableGm_[static_cast<uint64_t>(token) * tableColumns_ + col], values, p);
                DrainOutputs();
            }
        }
        // Graph buckets can contain trailing tokens outside every request's
        // cumulative range. No expanded row owns these consumer outputs.
        const uint32_t actualTokens = anchorPrediction ? planTokens_ :
            static_cast<uint32_t>(rawCumulativeGm_.GetValue(requests - 1U));
        if (actualTokens < planTokens_) {
            for (uint32_t token = actualTokens + GetBlockIdx(); token < planTokens_; token += GetBlockNum()) {
                Duplicate(values, NOT_FOUND, QUERY_HALF);
                SyncPipelines<HardEvent::V_MTE3>();
                DataCopy(compactQueryGm_[static_cast<uint64_t>(token) * QUERY_COUNT], values, QUERY_HALF);
                DataCopy(compactQueryGm_[static_cast<uint64_t>(token) * QUERY_COUNT + QUERY_HALF], values, QUERY_HALF);
                DrainOutputs();
                const uint32_t page = TailPageSize();
                const uint32_t sink = token / rowsPerRequest_ * cacheStride_ + slotCount_ +
                    (page != 0U ? page + token % page : rowsPerRequest_ + token % rowsPerRequest_);
                StoreTokenMetadata(token, static_cast<int32_t>(sink),
                    0, 0, 0, 0, 0, static_cast<int32_t>(actualTokens));
                for (uint32_t col = 0U; col < tableColumns_; col += QUERY_HALF) {
                    const uint32_t count = tableColumns_ - col < QUERY_HALF ? tableColumns_ - col : QUERY_HALF;
                    Duplicate(values, static_cast<int32_t>(0), QUERY_HALF);
                    SyncPipelines<HardEvent::V_MTE3>();
                    DataCopyExtParams p{1U, count * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
                    DataCopyPad(compactTableGm_[static_cast<uint64_t>(token) * tableColumns_ + col], values, p);
                    DrainOutputs();
                }
                InitializeTokenPlan(token, 0U, NOT_FOUND, true, NOT_FOUND, sink % cacheStride_, false);
                InitializeTokenPlan(token, 1U, NOT_FOUND, true, NOT_FOUND, sink % cacheStride_, false);
            }
        }
        if (prepareMode_ == 2U) {
            const uint32_t chunks = indexTileCount_ + slotCount_ / QUERY_HALF;
            auto invalidValues = tokenPositionToResidentSlotBufA_.Get<int32_t>();
            for (uint32_t job = GetBlockIdx(); job < requests * chunks; job += GetBlockNum()) {
                const uint32_t req = job / chunks, chunk = job % chunks;
                const int32_t start = req == 0U ? 0 : rawCumulativeGm_.GetValue(req - 1U);
                const int32_t end = rawCumulativeGm_.GetValue(req);
                const int32_t pool = ReadRawPool(req);
                if (start >= end || (anchorPrediction ? req >= planTokens_ : start >= static_cast<int32_t>(planTokens_)) || pool < 0 ||
                    static_cast<uint32_t>(pool) >= poolCapacity_) { continue; }
                const int32_t length = rawLengthsGm_.GetValue(req);
                const int32_t cutoff = length > end - start ? length - (end - start) : 0;
                const bool forward = chunk < indexTileCount_;
                const uint32_t pos = forward ? chunk * INDEX_TILE_LEN : (chunk - indexTileCount_) * QUERY_HALF;
                if (forward) {
                    if (pos + INDEX_TILE_LEN <= static_cast<uint32_t>(cutoff)) { continue; }
                    const uint64_t base = static_cast<uint64_t>(pool) * indexWidth_ + pos;
                    const uint32_t first = cutoff > static_cast<int32_t>(pos) ? cutoff - pos : 0U;
                    if (first != 0U) {
                        DataCopy(invalidValues, tokenPositionToResidentSlotGm_[base], INDEX_TILE_LEN);
                        SyncPipelines<HardEvent::MTE2_S>();
                    }
                    // Preserve the prefix of the boundary tile. At most seven
                    // scalar elements precede the next aligned vector store.
                    const uint32_t aligned = (first + 7U) / 8U * 8U;
                    for (uint32_t i = first; i < aligned; ++i) { invalidValues.SetValue(i, NOT_FOUND); }
                    SyncPipelines<HardEvent::S_V>();
                    if (aligned < INDEX_TILE_LEN) {
                        Duplicate(invalidValues[aligned], NOT_FOUND, INDEX_TILE_LEN - aligned);
                    }
                    SyncPipelines<HardEvent::S_MTE3>();
                    SyncPipelines<HardEvent::V_MTE3>();
                    DataCopy(tokenPositionToResidentSlotGm_[base], invalidValues, INDEX_TILE_LEN);
                    DrainOutputs();
                    continue;
                }
                auto gm = residentSlotToTokenPositionGm_;
                const uint64_t base = static_cast<uint64_t>(pool) * slotCount_ + pos;
                DataCopy(values, gm[base], QUERY_HALF);
                SyncPipelines<HardEvent::MTE2_V>();
                {
                    Duplicate(other, static_cast<int32_t>(0x3fffffff), QUERY_HALF);
                    auto sv = scratch.ReinterpretCast<uint16_t>();
                    auto vv = values.ReinterpretCast<uint16_t>();
                    auto ov = other.ReinterpretCast<uint16_t>();
                    And(sv, vv, ov, QUERY_HALF * 2U);
                }
                Adds(scratch, scratch, 1 - cutoff, QUERY_HALF);
                Relu(scratch, scratch, QUERY_HALF);
                CompareScalar(mask, scratch, static_cast<int32_t>(0), CMPMODE::EQ, QUERY_HALF);
                Duplicate(other, NOT_FOUND, QUERY_HALF);
                PipeBarrier<PIPE_V>();
                auto vf = values.ReinterpretCast<float>();
                auto nf = other.ReinterpretCast<float>();
                Select(vf, mask, vf, nf, SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
                SyncPipelines<HardEvent::V_MTE3>();
                DataCopy(gm[base], values, QUERY_HALF);
                DrainOutputs();
            }
        }
        PipeBarrier<PIPE_ALL>();
        // Lookup reads other cores' prepared rows and the invalidated state.
        // Every block reaches this once, including blocks without active rows.
        SyncAll();
    }

    __aicore__ inline void Process()
    {
        if (prepareMode_ != 0U) { Prepare(); }
        auto metadata = metadataBuf_.Get<int32_t>();
        if (UseMetadataBuffer()) {
            DataCopy(metadata, requestModesGm_, numRequests_);
            DataCopy(metadata[metadataStride_], requestPoolIndicesGm_, numRequests_);
            DataCopy(metadata[2U * metadataStride_], sequenceTailBlockStartsGm_, numRequests_);
            DataCopy(metadata[3U * metadataStride_], residentTailBlockStartsGm_, numRequests_);
            SyncPipelines<HardEvent::MTE2_S>();
        }
        const uint32_t groupCount = numRequests_ / rowsPerGroup_;
        if (lookupPhase_ == LOOKUP_PHASE_PREDICT) {
            // A3 vector cores have no scalar integer AtomicMin. One worker
            // owns both halves of a request so pending forward publication is
            // deterministic without serializing different requests.
            for (uint32_t group = GetBlockIdx(); group < groupCount; group += GetBlockNum()) {
                int32_t allocated[MAX_QUERY_ROWS] = {0};
                ProcessHalf<true>(
                    group * rowsPerGroup_, rowsPerGroup_, 0U, allocated);
                PublishScalarState();
                ProcessHalf<true>(
                    group * rowsPerGroup_, rowsPerGroup_, 1U, allocated);
            }
        } else if (lookupPhase_ == LOOKUP_PHASE_RECONCILE) {
            if (groupCount * 2U > GetBlockNum()) {
                // With too many requests, a second half-wave costs as much as
                // serial halves. Retain the request-owner path in this case.
                for (uint32_t group = GetBlockIdx(); group < groupCount; group += GetBlockNum()) {
                    const uint32_t firstRow = group * rowsPerGroup_;
                    const bool pending = PrepareReconcileRequest(firstRow, true);
                    int32_t allocated[MAX_QUERY_ROWS] = {0};
                    if (pending) {
                        ProcessHalf<false, true>(firstRow, rowsPerGroup_, 0U, allocated);
                        ProcessHalf<false, true>(firstRow, rowsPerGroup_, 1U, allocated);
                    } else {
                        ProcessHalf<false>(firstRow, rowsPerGroup_, 0U, allocated);
                        ProcessHalf<false>(firstRow, rowsPerGroup_, 1U, allocated);
                    }
                }
            } else {
                // Each physical half publishes only its own reference marks
                // and demand. All blocks join before request-owned reclaim.
                for (uint32_t job = GetBlockIdx(); job < groupCount * 2U; job += GetBlockNum()) {
                    const uint32_t firstRow = (job % groupCount) * rowsPerGroup_;
                    ProbeReconcileHalf(firstRow, rowsPerGroup_, job / groupCount,
                                       HasPendingPrediction(firstRow));
                }
                PublishScalarState();
                SyncAll();
                for (uint32_t group = GetBlockIdx(); group < groupCount; group += GetBlockNum()) {
                    PrepareReconcileRequest(group * rowsPerGroup_, false);
                }
                PublishScalarState();
                SyncAll();
                // Both reverse-map halves are now immutable to the readers.
                // Allocation and plan output remain disjoint between halves.
                for (uint32_t job = GetBlockIdx(); job < groupCount * 2U; job += GetBlockNum()) {
                    int32_t allocated[MAX_QUERY_ROWS] = {0};
                    ProcessHalf<false, true>((job % groupCount) * rowsPerGroup_,
                                             rowsPerGroup_, job / groupCount, allocated);
                }
            }
        } else {
            // Two vector workers share the request index read, one per physical
            // half. Half ranges and free-list segments never overlap.
            for (uint32_t job = GetBlockIdx(); job < groupCount * 2U; job += GetBlockNum()) {
                int32_t allocated[MAX_QUERY_ROWS] = {0};
                ProcessHalf<false>(job / 2U * rowsPerGroup_, rowsPerGroup_, job % 2U, allocated);
            }
        }
        PublishScalarState();
    }

    __aicore__ inline void PrepareOnly() {
        if (prepareMode_ != 0U) { Prepare(); }
    }

private:
    __aicore__ inline bool IsPendingIndex(int32_t value) const {
        return (static_cast<uint32_t>(value) & (PENDING_TAG | REFERENCE_BIT)) ==
            PENDING_TAG;
    }

    __aicore__ inline int32_t EncodePendingIndex(int32_t slot) const {
        return static_cast<int32_t>(PENDING_TAG | static_cast<uint32_t>(slot));
    }

    __aicore__ inline uint32_t DecodePendingIndex(int32_t value) const {
        return static_cast<uint32_t>(value) & ~PENDING_TAG;
    }

    __aicore__ inline bool IsPendingReverse(int32_t value) const {
        return (static_cast<uint32_t>(value) & (PENDING_TAG | REFERENCE_BIT)) ==
            PENDING_TAG;
    }

    __aicore__ inline bool IsReferencedReverse(int32_t value) const {
        return (static_cast<uint32_t>(value) & (PENDING_TAG | REFERENCE_BIT)) ==
            REFERENCE_BIT;
    }

    __aicore__ inline int32_t ReverseToken(int32_t value) const {
        return static_cast<int32_t>(static_cast<uint32_t>(value) & TOKEN_ID_MASK);
    }

    __aicore__ inline int32_t EncodePendingReverse(int32_t token) const {
        return static_cast<int32_t>(PENDING_TAG | static_cast<uint32_t>(token));
    }

    __aicore__ inline int32_t EncodeReferencedReverse(int32_t token) const {
        return static_cast<int32_t>(REFERENCE_BIT | static_cast<uint32_t>(token));
    }

    __aicore__ inline bool UseMetadataBuffer() const {
        return numRequests_ % 8U == 0U && numRequests_ <= MAX_METADATA_ROWS;
    }

    __aicore__ inline int32_t ReadMetadata(GlobalTensor<int32_t>& gm,
                                          uint32_t segment, uint32_t row) {
        if (UseMetadataBuffer()) {
            return metadataBuf_.Get<int32_t>().GetValue(segment * metadataStride_ + row);
        }
        return gm.GetValue(row);
    }

    __aicore__ inline void DrainOutputs() {
        SyncPipelines<HardEvent::MTE3_V>();
        SyncPipelines<HardEvent::MTE3_MTE2>();
        SyncPipelines<HardEvent::MTE3_S>();
    }

    __aicore__ inline bool HasPendingPrediction(uint32_t firstRow) {
        const int32_t pool = ReadMetadata(requestPoolIndicesGm_, 1U, firstRow);
        if (pool < 0 || static_cast<uint32_t>(pool) >= poolCapacity_) { return false; }
        const uint64_t base = static_cast<uint64_t>(pool) * freeHeadStride_;
        for (uint32_t segment = 0U; segment < rowsPerGroup_ * 2U; ++segment) {
            if (freeListStateGm_.GetValue(base + segment * FREE_HEAD_SEG_STRIDE +
                                        PREDICTION_START_OFFSET) < 0) { return true; }
        }
        return false;
    }

    __aicore__ inline bool PrepareReconcileRequest(uint32_t firstRow, bool probe) {
        if (!HasPendingPrediction(firstRow)) { return false; }
        if (probe) {
            ProbeReconcileHalf(firstRow, rowsPerGroup_, 0U);
            ProbeReconcileHalf(firstRow, rowsPerGroup_, 1U);
            PublishScalarState();
        }
        const int32_t pool = ReadMetadata(requestPoolIndicesGm_, 1U, firstRow);
        bool fits = true;
        for (uint32_t q = 0U; q < rowsPerGroup_; ++q) {
            const uint32_t row = firstRow + q;
            if (ReadMetadata(requestModesGm_, 0U, row) != SPARSE_ROW_MODE) { continue; }
            for (uint32_t half = 0U; half < 2U; ++half) {
                const uint64_t offset = static_cast<uint64_t>(pool) * freeHeadStride_ +
                    ((row % rowsPerRequest_) * 2U + half) * FREE_HEAD_SEG_STRIDE;
                const int32_t head = freeListStateGm_.GetValue(offset);
                const int32_t required = freeListStateGm_.GetValue(offset + RECONCILE_REQUIRED_OFFSET);
                fits &= head >= 0 && head <= static_cast<int32_t>(FREE_SLOT_HALF) &&
                    required <= static_cast<int32_t>(FREE_SLOT_HALF) - head;
            }
        }
        if (!fits) {
            PrepareReconciledFreeRequest(firstRow, rowsPerGroup_);
            PublishScalarState();
        }
        return true;
    }

    // Probe exact TopK with the same tiled forward-index path as normal
    // Lookup. Pending hits are decoded into the output scratch and marked in
    // reverse; per-segment miss demand is published for the request owner.
    __aicore__ inline void ProbeReconcileHalf(
        uint32_t firstRow, uint32_t rowCount, uint32_t half, bool pending = true) {
        DrainOutputs();
        auto queries = queryBuf_.Get<int32_t>();
        auto outputs = outBuf_.Get<int32_t>();
        auto histories = mappedTailBuf_.Get<int32_t>();
        auto historyMasks = historyMaskBuf_.Get<uint8_t>();
        auto helper = helperBuf_.Get<int32_t>();
        auto compactRanks = deltaBuf_.Get<int32_t>();
        auto mask = maskBuf_.Get<uint8_t>();
        bool active[MAX_QUERY_ROWS] = {false};
        int32_t rowPools[MAX_QUERY_ROWS] = {NOT_FOUND, NOT_FOUND, NOT_FOUND, NOT_FOUND};
        int32_t commonPool = NOT_FOUND;
        bool sharedPool = true;

        for (uint32_t q = 0U; q < rowCount; ++q) {
            const uint32_t row = firstRow + q;
            const uint32_t rowInRequest = row % rowsPerRequest_;
            const int32_t pool = ReadMetadata(requestPoolIndicesGm_, 1U, row);
            if (pool >= 0 && static_cast<uint32_t>(pool) < poolCapacity_) {
                const uint64_t headOffset = static_cast<uint64_t>(pool) * freeHeadStride_
                    + (rowInRequest * 2U + half) * FREE_HEAD_SEG_STRIDE;
                freeListStateGm_.SetValue(
                    headOffset + RECONCILE_REQUIRED_OFFSET, static_cast<int32_t>(0));
            }
            const int32_t mode = ReadMetadata(requestModesGm_, 0U, row);
            if (mode != SPARSE_ROW_MODE || pool < 0 ||
                static_cast<uint32_t>(pool) >= poolCapacity_) { continue; }
            active[q] = true;
            rowPools[q] = pool;
            if (commonPool == NOT_FOUND) { commonPool = pool; }
            else if (commonPool != pool) { sharedPool = false; }
            auto query = queries[q * QUERY_HALF];
            auto output = outputs[q * QUERY_HALF];
            auto history = histories[q * QUERY_HALF];
            auto historyMask = historyMasks[q * QUERY_HALF];
            const int32_t sequenceTail = HistoryBoundary(row);
            const uint64_t queryBase = static_cast<uint64_t>(row) * QUERY_COUNT
                + half * QUERY_HALF;
            DataCopy(query, topkTokenPositionsGm_[queryBase], QUERY_HALF);
            SyncPipelines<HardEvent::MTE2_V>();
            Adds(helper, query, static_cast<int32_t>(1) - sequenceTail, QUERY_HALF);
            Relu(helper, helper, QUERY_HALF);
            CompareScalar(historyMask, helper, static_cast<int32_t>(0),
                          CMPMODE::EQ, QUERY_HALF);
            PipeBarrier<PIPE_V>();
            Duplicate(helper, NOT_FOUND, QUERY_HALF);
            Select(history.ReinterpretCast<float>(), historyMask,
                   query.ReinterpretCast<float>(), helper.ReinterpretCast<float>(),
                   SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
            Duplicate(output, NOT_FOUND, QUERY_HALF);
            PipeBarrier<PIPE_V>();
        }
        if (commonPool != NOT_FOUND) {
            if (sharedPool) {
                LookupRows<false>(0U, rowCount, commonPool);
            } else {
                for (uint32_t q = 0U; q < rowCount; ++q) {
                    if (active[q]) { LookupRows<false>(q, 1U, rowPools[q]); }
                }
            }
        }
        SyncPipelines<HardEvent::V_S>();
        const uint32_t physicalHalf = slotCount_ / 2U;
        auto reverse = tokenPositionToResidentSlotBufA_.Get<int32_t>();
        if (commonPool != NOT_FOUND && sharedPool) {
            DataCopy(reverse[half * physicalHalf], residentSlotToTokenPositionGm_[
                static_cast<uint64_t>(commonPool) * slotCount_ + half * physicalHalf],
                physicalHalf);
            SyncPipelines<HardEvent::MTE2_S>();
        }
        for (uint32_t q = 0U; q < rowCount; ++q) {
            if (!active[q]) { continue; }
            const uint32_t row = firstRow + q;
            const uint32_t rowInRequest = row % rowsPerRequest_;
            const int32_t pool = rowPools[q];
            const uint64_t slotBase = static_cast<uint64_t>(pool) * slotCount_;
            const uint64_t queryBase = static_cast<uint64_t>(row) * QUERY_COUNT
                + half * QUERY_HALF;
            const uint64_t headOffset = static_cast<uint64_t>(pool) * freeHeadStride_
                + (rowInRequest * 2U + half) * FREE_HEAD_SEG_STRIDE;
            auto output = outputs[q * QUERY_HALF];
            auto history = histories[q * QUERY_HALF];

            CreateVecIndex(helper, static_cast<int32_t>(0), QUERY_HALF);
            Cast(compactRanks.ReinterpretCast<float>(), output,
                 RoundMode::CAST_NONE, QUERY_HALF);
            PipeBarrier<PIPE_V>();
            CompareScalar(mask, compactRanks.ReinterpretCast<float>(),
                          -1.0f, CMPMODE::LT, QUERY_HALF);
            PipeBarrier<PIPE_V>();
            uint64_t pendingCount = 0U;
            GatherMaskParams gatherParams;
            gatherParams.repeatTimes = 1;
            gatherParams.src0BlockStride = 1;
            gatherParams.src0RepeatStride = 8;
            gatherParams.src1RepeatStride = 0;
            GatherMask(compactRanks.ReinterpretCast<float>(), helper.ReinterpretCast<float>(),
                       mask.ReinterpretCast<uint32_t>(), true, QUERY_HALF,
                       gatherParams, pendingCount);
            SyncPipelines<HardEvent::V_S>();
            auto pendingSlots = planBuf_.Get<int16_t>();
            Duplicate(pendingSlots, static_cast<int16_t>(0), QUERY_HALF);
            SyncPipelines<HardEvent::V_S>();
            uint32_t wrongHalfCount = 0U;
            for (uint32_t i = 0U; i < static_cast<uint32_t>(pendingCount); ++i) {
                const uint32_t rank = static_cast<uint32_t>(compactRanks.GetValue(i));
                const int32_t pending = output.GetValue(rank);
                const uint32_t slot = DecodePendingIndex(pending);
                const int32_t token = history.GetValue(rank);
                if (slot >= slotCount_ || token < 0 ||
                    static_cast<uint32_t>(token) >= indexWidth_) {
                    output.SetValue(rank, NOT_FOUND);
                    continue;
                }
                pendingSlots.SetValue(rank, static_cast<int16_t>(slot + 2U));
                if (slot / physicalHalf != half) {
                    ++wrongHalfCount;
                    continue;
                }
                if (sharedPool) {
                    reverse.SetValue(slot, EncodeReferencedReverse(token));
                } else {
                    residentSlotToTokenPositionGm_.SetValue(
                        slotBase + slot, EncodeReferencedReverse(token));
                }
                output.SetValue(rank, static_cast<int32_t>(slot));
            }
            const int32_t planToken = planRowsGm_.GetValue(row);
            if (planToken >= 0 && static_cast<uint32_t>(planToken) < planTokens_) {
                SyncPipelines<HardEvent::S_MTE3>();
                DataCopy(leaderPlanGm_[static_cast<uint64_t>(planToken) * planStorage_ +
                    planBegin_ + half * QUERY_HALF], pendingSlots, QUERY_HALF);
                DrainOutputs();
            }
            SyncPipelines<HardEvent::S_V>();
            CompareScalar(mask, output, NOT_FOUND, CMPMODE::EQ, QUERY_HALF);
            PipeBarrier<PIPE_V>();
            uint64_t missCount = 0U;
            GatherMask(compactRanks.ReinterpretCast<float>(), helper.ReinterpretCast<float>(),
                       mask.ReinterpretCast<uint32_t>(), true, QUERY_HALF,
                       gatherParams, missCount);
            SyncPipelines<HardEvent::V_S>();
            uint32_t required = wrongHalfCount;
            for (uint32_t i = 0U; i < static_cast<uint32_t>(missCount); ++i) {
                const uint32_t rank = static_cast<uint32_t>(compactRanks.GetValue(i));
                const int32_t token = history.GetValue(rank);
                if (token >= 0 && static_cast<uint32_t>(token) < indexWidth_) {
                    ++required;
                }
            }
            freeListStateGm_.SetValue(
                headOffset + RECONCILE_REQUIRED_OFFSET,
                pending ? static_cast<int32_t>(required) : 0);
            SyncPipelines<HardEvent::S_MTE3>();
            DataCopy(residentSlotsGm_[queryBase], output, QUERY_HALF);
            DrainOutputs();
        }
        if (commonPool != NOT_FOUND && sharedPool) {
            SyncPipelines<HardEvent::S_MTE3>();
            DataCopy(residentSlotToTokenPositionGm_[
                static_cast<uint64_t>(commonPool) * slotCount_ + half * physicalHalf],
                reverse[half * physicalHalf], physicalHalf);
            DrainOutputs();
        }
    }

    // Promote exact predicted hits, reclaim every other pending slot, then
    // redistribute all available capacity across the exact MTP rows.
    __aicore__ inline void PrepareReconciledFreeRequest(
        uint32_t firstRow, uint32_t rowCount) {
        auto availableSlots = queryBuf_.Get<int32_t>();
        auto reverse = tokenPositionToResidentSlotBufA_.Get<int32_t>();
        auto freeSlots = freeResidentSlotsBuf_.Get<int32_t>();
        auto flags = outBuf_.Get<float>();
        auto helper = helperBuf_.Get<int32_t>();
        auto mask = maskBuf_.Get<uint8_t>();
        bool active[MAX_QUERY_ROWS] = {false};
        uint32_t required[MAX_QUERY_ROWS][2] = {{0U}};
        uint32_t available[2] = {0U, 0U};
        uint32_t totalRequired[2] = {0U, 0U};
        int32_t pool = NOT_FOUND;

        for (uint32_t q = 0U; q < rowCount; ++q) {
            const uint32_t row = firstRow + q;
            const int32_t mode = ReadMetadata(requestModesGm_, 0U, row);
            const int32_t rowPool = ReadMetadata(requestPoolIndicesGm_, 1U, row);
            if (mode != SPARSE_ROW_MODE || rowPool < 0 ||
                static_cast<uint32_t>(rowPool) >= poolCapacity_) { continue; }
            if (pool == NOT_FOUND) { pool = rowPool; }
            if (pool != rowPool) { continue; }
            active[q] = true;
        }
        if (pool == NOT_FOUND) { return; }

        const uint64_t indexBase = static_cast<uint64_t>(pool) * indexWidth_;
        const uint64_t slotBase = static_cast<uint64_t>(pool) * slotCount_;
        for (uint32_t q = 0U; q < rowCount; ++q) {
            const uint32_t rowInRequest = (firstRow + q) % rowsPerRequest_;
            for (uint32_t half = 0U; half < 2U; ++half) {
                const uint64_t headOffset = static_cast<uint64_t>(pool) * freeHeadStride_
                    + (rowInRequest * 2U + half) * FREE_HEAD_SEG_STRIDE;
                const int32_t demand = freeListStateGm_.GetValue(
                    headOffset + RECONCILE_REQUIRED_OFFSET);
                required[q][half] = active[q] && demand > 0
                    ? static_cast<uint32_t>(demand) : 0U;
            }
        }

        DataCopy(reverse, residentSlotToTokenPositionGm_[slotBase], slotCount_);
        SyncPipelines<HardEvent::MTE2_S>();

        // Retain every unused tail. The second word in each cache-line-sized
        // head segment records the first allocation of the prediction
        // transaction, so reclaim scans only slots touched by prediction.
        for (uint32_t half = 0U; half < 2U; ++half) {
            for (uint32_t q = 0U; q < rowCount; ++q) {
                const uint32_t rowInRequest = (firstRow + q) % rowsPerRequest_;
                const uint64_t freeBase = static_cast<uint64_t>(pool) * freeSlotCount_
                    + rowInRequest * FREE_SLOT_PER_ROW + half * FREE_SLOT_HALF;
                const uint64_t headOffset = static_cast<uint64_t>(pool) * freeHeadStride_
                    + (rowInRequest * 2U + half) * FREE_HEAD_SEG_STRIDE;
                const int32_t head = freeListStateGm_.GetValue(headOffset);
                if (head < 0 || head > static_cast<int32_t>(FREE_SLOT_HALF)) { continue; }
                auto rowFree = availableSlots[q * FREE_SLOT_HALF];
                auto rowFlags = flags[q * FREE_SLOT_HALF];
                DataCopy(rowFree, freeResidentSlotsGm_[freeBase], FREE_SLOT_HALF);
                CreateVecIndex(helper, static_cast<int32_t>(1 - head), FREE_SLOT_HALF);
                Relu(helper, helper, FREE_SLOT_HALF);
                CompareScalar(mask, helper, static_cast<int32_t>(0), CMPMODE::EQ,
                              FREE_SLOT_HALF);
                PipeBarrier<PIPE_V>();
                Duplicate(rowFlags, 1.0f, FREE_SLOT_HALF);
                Duplicate(helper, static_cast<int32_t>(0), FREE_SLOT_HALF);
                PipeBarrier<PIPE_V>();
                Select(rowFlags, mask, helper.ReinterpretCast<float>(), rowFlags,
                       SELMODE::VSEL_TENSOR_TENSOR_MODE, FREE_SLOT_HALF);
                SyncPipelines<HardEvent::V_S>();
                SyncPipelines<HardEvent::MTE2_S>();
                const int32_t encodedStart = freeListStateGm_.GetValue(
                    headOffset + PREDICTION_START_OFFSET);
                const uint32_t start = encodedStart < 0
                    ? static_cast<uint32_t>(-encodedStart - 1) : static_cast<uint32_t>(head);
                if (start <= static_cast<uint32_t>(head)) {
                    for (uint32_t i = start; i < static_cast<uint32_t>(head); ++i) {
                        const int32_t slot = rowFree.GetValue(i);
                        if (slot < 0 || static_cast<uint32_t>(slot) >= slotCount_) { continue; }
                        const int32_t state = reverse.GetValue(static_cast<uint32_t>(slot));
                        if (state == NOT_FOUND) {
                            // Preparation may invalidate a reservation when
                            // the committed history boundary moves backward.
                            rowFlags.SetValue(i, 1.0f);
                            continue;
                        }
                        if (IsReferencedReverse(state)) {
                            const int32_t token = ReverseToken(state);
                            if (token >= 0 && static_cast<uint32_t>(token) < indexWidth_) {
                                const int32_t current = tokenPositionToResidentSlotGm_.GetValue(
                                    indexBase + static_cast<uint32_t>(token));
                                if (IsPendingIndex(current) &&
                                    DecodePendingIndex(current) == static_cast<uint32_t>(slot)) {
                                    tokenPositionToResidentSlotGm_.SetValue(
                                        indexBase + static_cast<uint32_t>(token), slot);
                                }
                            }
                            continue;
                        }
                        if (!IsPendingReverse(state)) { continue; }
                        const int32_t token = ReverseToken(state);
                        if (token >= 0 && static_cast<uint32_t>(token) < indexWidth_) {
                            const int32_t current = tokenPositionToResidentSlotGm_.GetValue(
                                indexBase + static_cast<uint32_t>(token));
                            if (IsPendingIndex(current) &&
                                DecodePendingIndex(current) == static_cast<uint32_t>(slot)) {
                                tokenPositionToResidentSlotGm_.SetValue(
                                    indexBase + static_cast<uint32_t>(token), NOT_FOUND);
                            }
                        }
                        reverse.SetValue(static_cast<uint32_t>(slot), NOT_FOUND);
                        rowFlags.SetValue(i, 1.0f);
                    }
                }
                freeListStateGm_.SetValue(
                    headOffset + PREDICTION_START_OFFSET, static_cast<int32_t>(0));
                freeListStateGm_.SetValue(
                    headOffset + RECONCILE_REQUIRED_OFFSET, static_cast<int32_t>(0));
                freeListStateGm_.SetValue(
                    headOffset, static_cast<int32_t>(FREE_SLOT_HALF));
                if (active[q]) { totalRequired[half] += required[q][half]; }
            }
            // Compact all Q lists in one vector operation. In the common
            // low-miss case, unused tails no longer require scalar copies.
            SyncPipelines<HardEvent::S_V>();
            CompareScalar(mask, flags, 1.0f, CMPMODE::EQ,
                          rowCount * FREE_SLOT_HALF);
            PipeBarrier<PIPE_V>();
            uint64_t availableCount = 0U;
            GatherMaskParams gatherParams;
            gatherParams.repeatTimes = 1;
            gatherParams.src0BlockStride = 1;
            gatherParams.src0RepeatStride = 8;
            gatherParams.src1RepeatStride = 0;
            GatherMask(flags, availableSlots.ReinterpretCast<float>(),
                       mask.ReinterpretCast<uint32_t>(), true,
                       rowCount * FREE_SLOT_HALF, gatherParams, availableCount);
            SyncPipelines<HardEvent::V_S>();
            available[half] = static_cast<uint32_t>(availableCount);
            uint32_t extra = available[half] > totalRequired[half]
                ? available[half] - totalRequired[half] : 0U;
            uint32_t cursor = 0U;
            for (uint32_t q = 0U; q < rowCount; ++q) {
                if (!active[q]) { continue; }
                const uint32_t room = FREE_SLOT_HALF - required[q][half];
                const uint32_t rowExtra = extra < room ? extra : room;
                const uint32_t capacity = required[q][half] + rowExtra;
                extra -= rowExtra;
                const uint32_t head = FREE_SLOT_HALF - capacity;
                const uint32_t rowInRequest = (firstRow + q) % rowsPerRequest_;
                const uint64_t freeBase = static_cast<uint64_t>(pool) * freeSlotCount_
                    + rowInRequest * FREE_SLOT_PER_ROW + half * FREE_SLOT_HALF;
                const uint64_t headOffset = static_cast<uint64_t>(pool) * freeHeadStride_
                    + (rowInRequest * 2U + half) * FREE_HEAD_SEG_STRIDE;
                if (capacity != 0U) {
                    // DataCopyPad accepts an unaligned GM destination; keep
                    // the UB source aligned by gathering the original sequence
                    // into segment scratch. The count overload masks the tail.
                    CreateVecIndex(helper, static_cast<int32_t>(cursor), capacity);
                    PipeBarrier<PIPE_V>();
                    ShiftLeft(helper.ReinterpretCast<uint32_t>(), helper.ReinterpretCast<uint32_t>(),
                              static_cast<uint32_t>(2), capacity);
                    PipeBarrier<PIPE_V>();
                    Gather(freeSlots, flags.ReinterpretCast<int32_t>(),
                           helper.ReinterpretCast<uint32_t>(), 0U, capacity);
                    cursor += capacity;
                    SyncPipelines<HardEvent::V_MTE3>();
                    DataCopyExtParams params{1U, capacity *
                        static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
                    DataCopyPad(freeResidentSlotsGm_[freeBase + head], freeSlots, params);
                    DrainOutputs();
                }
                freeListStateGm_.SetValue(headOffset, static_cast<int32_t>(head));
            }
        }
        SyncPipelines<HardEvent::S_MTE3>();
        DataCopy(residentSlotToTokenPositionGm_[slotBase], reverse, slotCount_);
        DrainOutputs();
    }

    template <bool DECODE_PENDING>
    __aicore__ inline void LookupRows(uint32_t firstQuery, uint32_t queryCount, int32_t pool) {
        auto indexTile = tokenPositionToResidentSlotBufA_.Get<int32_t>();
        auto indexFloat = indexTile.ReinterpretCast<float>();
        auto histories = mappedTailBuf_.Get<int32_t>()[firstQuery * QUERY_HALF];
        auto outputs = outBuf_.Get<int32_t>()[firstQuery * QUERY_HALF];
        auto delta = deltaBuf_.Get<int32_t>()[firstQuery * QUERY_HALF];
        auto clamp = clampBuf_.Get<int32_t>()[firstQuery * QUERY_HALF];
        auto helper = helperBuf_.Get<int32_t>()[firstQuery * QUERY_HALF];
        auto mask = maskBuf_.Get<uint8_t>()[firstQuery * QUERY_HALF];
        const uint32_t count = queryCount * QUERY_HALF;
        const uint64_t indexBase = static_cast<uint64_t>(pool) * indexWidth_;
        // A 16K tile is a power of two. Keep its ID and byte offset in UB
        // across the loop instead of clamping every query for every tile.
        ShiftRight(helper.ReinterpretCast<uint32_t>(), histories.ReinterpretCast<uint32_t>(),
                   INDEX_TILE_BITS, count);
        ShiftLeft(clamp.ReinterpretCast<uint32_t>(), histories.ReinterpretCast<uint32_t>(),
                  32U - INDEX_TILE_BITS, count);
        ShiftRight(clamp.ReinterpretCast<uint32_t>(), clamp.ReinterpretCast<uint32_t>(),
                   32U - INDEX_TILE_BITS - 2U, count);
        for (uint32_t t = 0; t < indexTileCount_; ++t) {
            DataCopy(indexTile, tokenPositionToResidentSlotGm_[indexBase + t * INDEX_TILE_LEN], INDEX_TILE_LEN);
            SyncPipelines<HardEvent::MTE2_V>();
            CompareScalar(mask, helper, static_cast<int32_t>(t), CMPMODE::EQ, count);
            Gather(delta.ReinterpretCast<float>(), indexFloat, clamp.ReinterpretCast<uint32_t>(), 0, count);
            Select(outputs.ReinterpretCast<float>(), mask, delta.ReinterpretCast<float>(),
                   outputs.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
            PipeBarrier<PIPE_V>();
            SyncPipelines<HardEvent::V_MTE2>();
        }
        if constexpr (DECODE_PENDING) {
            // Prediction publishes sign-tagged entries only after its payload
            // transfer has been joined. Prediction and the matching formal
            // Lookup consume them as resident hits; ordinary Lookup keeps its
            // original fast path.
            CompareScalar(mask, outputs, NOT_FOUND, CMPMODE::EQ, count);
            Duplicate(clamp, static_cast<int32_t>(~PENDING_TAG), count);
            PipeBarrier<PIPE_V>();
            And(delta.ReinterpretCast<uint16_t>(), outputs.ReinterpretCast<uint16_t>(),
                clamp.ReinterpretCast<uint16_t>(), count * 2U);
            PipeBarrier<PIPE_V>();
            Select(outputs.ReinterpretCast<float>(), mask,
                   outputs.ReinterpretCast<float>(), delta.ReinterpretCast<float>(),
                   SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool PREDICT, bool REUSE_PROBE>
    __aicore__ inline void ProcessMissRows(uint32_t firstRow, uint32_t rowCount, uint32_t half,
        const bool (&active)[MAX_QUERY_ROWS], const int32_t (&rowPools)[MAX_QUERY_ROWS],
        const int32_t (&tailOffsets)[MAX_QUERY_ROWS], int32_t (&allocatedCounts)[MAX_QUERY_ROWS]) {
        auto queries = queryBuf_.Get<int32_t>();
        auto outputs = outBuf_.Get<int32_t>();
        auto histories = mappedTailBuf_.Get<int32_t>();
        auto historyMasks = historyMaskBuf_.Get<uint8_t>();
        auto indexTile = tokenPositionToResidentSlotBufA_.Get<int32_t>();
        auto freeSlots = freeResidentSlotsBuf_.Get<int32_t>();
        auto misses = missBuf_.Get<int32_t>();
        auto compactRanks = deltaBuf_.Get<int32_t>();
        auto helper = helperBuf_.Get<int32_t>();
        auto mask = maskBuf_.Get<uint8_t>();
        int32_t loadedPool = NOT_FOUND;

        for (uint32_t q = 0; q < rowCount; ++q) {
            if (!active[q]) { continue; }
            DrainOutputs();
            const int32_t pool = rowPools[q];
            const uint64_t slotBase = static_cast<uint64_t>(pool) * slotCount_;
            if (loadedPool != pool) {
                const uint32_t halfSlots = slotCount_ / 2U;
                const uint32_t halfBegin = half * halfSlots;
                if constexpr (REUSE_PROBE) {
                    DataCopy(indexTile, residentSlotToTokenPositionGm_[slotBase], slotCount_);
                } else {
                    DataCopy(indexTile[halfBegin], residentSlotToTokenPositionGm_[slotBase + halfBegin], halfSlots);
                }
                SyncPipelines<HardEvent::MTE2_S>();
                loadedPool = pool;
            }
            const uint32_t row = firstRow + q;
            const uint64_t queryBase = static_cast<uint64_t>(row) * QUERY_COUNT + half * QUERY_HALF;
            const uint32_t rowInRequest = row % rowsPerRequest_;
            const uint64_t freeBase = static_cast<uint64_t>(pool) * freeSlotCount_
                + rowInRequest * FREE_SLOT_PER_ROW + half * FREE_SLOT_HALF;
            const uint64_t headOffset = static_cast<uint64_t>(pool) * freeHeadStride_
                + (rowInRequest * 2U + half) * FREE_HEAD_SEG_STRIDE;
            int32_t freeHead = freeListStateGm_.GetValue(headOffset);
            const int32_t originalFreeHead = freeHead;
            int32_t minSlot = static_cast<int32_t>(slotCount_);
            int32_t maxSlot = NOT_FOUND;
            auto query = queries[q * QUERY_HALF];
            auto output = outputs[q * QUERY_HALF];
            auto history = histories[q * QUERY_HALF];
            auto historyMask = historyMasks[q * QUERY_HALF];
            if constexpr (REUSE_PROBE) {
                // Wrong-half pending slots are usable if the other half also
                // referenced their canonical payload. Resolve from the local
                // reverse table, without a second forward-index Lookup.
                auto readyMask = clampBuf_.Get<uint8_t>();
                Cast(compactRanks.ReinterpretCast<float>(), output,
                     RoundMode::CAST_NONE, QUERY_HALF);
                PipeBarrier<PIPE_V>();
                CompareScalar(mask, compactRanks.ReinterpretCast<float>(),
                              -1.0f, CMPMODE::LT, QUERY_HALF);
                Duplicate(helper, static_cast<int32_t>(INDEX_TILE_LEN - 1U), QUERY_HALF);
                PipeBarrier<PIPE_V>();
                And(compactRanks.ReinterpretCast<uint16_t>(), output.ReinterpretCast<uint16_t>(),
                    helper.ReinterpretCast<uint16_t>(), QUERY_HALF * 2U);
                PipeBarrier<PIPE_V>();
                ShiftLeft(helper.ReinterpretCast<uint32_t>(),
                          compactRanks.ReinterpretCast<uint32_t>(), 2U, QUERY_HALF);
                PipeBarrier<PIPE_V>();
                Gather(compactRanks.ReinterpretCast<float>(), indexTile.ReinterpretCast<float>(),
                       helper.ReinterpretCast<uint32_t>(), 0, QUERY_HALF);
                Duplicate(helper, static_cast<int32_t>(PENDING_TAG | REFERENCE_BIT), QUERY_HALF);
                PipeBarrier<PIPE_V>();
                And(compactRanks.ReinterpretCast<uint16_t>(), compactRanks.ReinterpretCast<uint16_t>(),
                    helper.ReinterpretCast<uint16_t>(), QUERY_HALF * 2U);
                PipeBarrier<PIPE_V>();
                CompareScalar(readyMask, compactRanks, static_cast<int32_t>(REFERENCE_BIT),
                              CMPMODE::EQ, QUERY_HALF);
                Duplicate(helper, static_cast<int32_t>(INDEX_TILE_LEN - 1U), QUERY_HALF);
                PipeBarrier<PIPE_V>();
                And(helper.ReinterpretCast<uint16_t>(), output.ReinterpretCast<uint16_t>(),
                    helper.ReinterpretCast<uint16_t>(), QUERY_HALF * 2U);
                Duplicate(compactRanks, NOT_FOUND, QUERY_HALF);
                PipeBarrier<PIPE_V>();
                Select(helper.ReinterpretCast<float>(), readyMask, helper.ReinterpretCast<float>(),
                       compactRanks.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE,
                       QUERY_HALF);
                PipeBarrier<PIPE_V>();
                Select(output.ReinterpretCast<float>(), mask, helper.ReinterpretCast<float>(),
                       output.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE,
                       QUERY_HALF);
                PipeBarrier<PIPE_V>();
            }
            int32_t predictedCount = 0;
            Duplicate(misses, static_cast<int32_t>(0), QUERY_HALF);
            if constexpr (REUSE_PROBE) {
                const int32_t planToken = planRowsGm_.GetValue(row);
                if (planToken >= 0 && static_cast<uint32_t>(planToken) < planTokens_) {
                    auto pendingSlots = planBuf_.Get<int16_t>();
                    SyncPipelines<HardEvent::V_MTE2>();
                    DataCopy(pendingSlots, leaderPlanGm_[static_cast<uint64_t>(planToken) * planStorage_ +
                        planBegin_ + half * QUERY_HALF], QUERY_HALF);
                    SyncPipelines<HardEvent::MTE2_V>();
                    Cast(misses.ReinterpretCast<float>(), pendingSlots, RoundMode::CAST_NONE, QUERY_HALF);
                    Cast(helper.ReinterpretCast<float>(), output, RoundMode::CAST_NONE, QUERY_HALF);
                    PipeBarrier<PIPE_V>();
                    Adds(helper.ReinterpretCast<float>(), helper.ReinterpretCast<float>(), 2.0f, QUERY_HALF);
                    PipeBarrier<PIPE_V>();
                    Compare(mask, helper.ReinterpretCast<float>(), misses.ReinterpretCast<float>(), CMPMODE::EQ, QUERY_HALF);
                    Duplicate(helper, static_cast<int32_t>(2), QUERY_HALF);
                    Duplicate(misses, static_cast<int32_t>(0), QUERY_HALF);
                    PipeBarrier<PIPE_V>();
                    Select(misses.ReinterpretCast<float>(), mask, helper.ReinterpretCast<float>(),
                        misses.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
                    GatherMaskParams p; p.repeatTimes = 1; p.src0BlockStride = 1;
                    p.src0RepeatStride = 8; p.src1RepeatStride = 0;
                    uint64_t count = 0;
                    GatherMask(compactRanks.ReinterpretCast<float>(), helper.ReinterpretCast<float>(),
                        mask.ReinterpretCast<uint32_t>(), true, QUERY_HALF, p, count);
                    SyncPipelines<HardEvent::V_S>();
                    predictedCount = static_cast<int32_t>(count);
                }
            }
            DataCopy(freeSlots, freeResidentSlotsGm_[freeBase], FREE_SLOT_HALF);
            SyncPipelines<HardEvent::MTE2_S>();
            SyncPipelines<HardEvent::V_S>();
            uint64_t missCount = 0;
            uint32_t validMissCount = 0U;
            CreateVecIndex(helper, static_cast<int32_t>(0), QUERY_HALF);
            CompareScalar(mask, output, NOT_FOUND, CMPMODE::EQ, QUERY_HALF);
            PipeBarrier<PIPE_V>();
            GatherMaskParams gatherParams;
            gatherParams.repeatTimes = 1;
            gatherParams.src0BlockStride = 1;
            gatherParams.src0RepeatStride = 8;
            gatherParams.src1RepeatStride = 0;
            GatherMask(compactRanks.ReinterpretCast<float>(), helper.ReinterpretCast<float>(),
                       mask.ReinterpretCast<uint32_t>(), true, QUERY_HALF, gatherParams, missCount);
            SyncPipelines<HardEvent::V_S>();
            uint32_t missOrdinal = 0U;
            if (freeHead >= 0 && freeHead < static_cast<int32_t>(FREE_SLOT_HALF)) {
                for (; missOrdinal < static_cast<uint32_t>(missCount); ++missOrdinal) {
                    const uint32_t rank = static_cast<uint32_t>(compactRanks.GetValue(missOrdinal));
                    const int32_t indexId = history.GetValue(rank);
                    if (indexId < 0 || static_cast<uint32_t>(indexId) >= indexWidth_) { continue; }
                    ++validMissCount;
                    const int32_t slot = freeSlots.GetValue(static_cast<uint32_t>(freeHead));
                    minSlot = slot < minSlot ? slot : minSlot;
                    maxSlot = slot > maxSlot ? slot : maxSlot;
                    if constexpr (PREDICT) {
                        indexTile.SetValue(static_cast<uint32_t>(slot),
                                           EncodePendingReverse(indexId));
                        const uint64_t forwardOffset =
                            static_cast<uint64_t>(pool) * indexWidth_ +
                            static_cast<uint32_t>(indexId);
                        const int32_t current =
                            tokenPositionToResidentSlotGm_.GetValue(forwardOffset);
                        if (current == NOT_FOUND ||
                            (IsPendingIndex(current) &&
                             slot < static_cast<int32_t>(DecodePendingIndex(current)))) {
                            tokenPositionToResidentSlotGm_.SetValue(
                                forwardOffset, EncodePendingIndex(slot));
                        }
                    } else {
                        indexTile.SetValue(static_cast<uint32_t>(slot), indexId);
                    }
                    ++freeHead;
                    misses.SetValue(rank, static_cast<int32_t>(1));
                    output.SetValue(rank, slot);
                    if (freeHead >= static_cast<int32_t>(FREE_SLOT_HALF)) {
                        ++missOrdinal;
                        break;
                    }
                }
            }
            // Capacity and semantic validity are independent.  Count the
            // remaining valid history misses even when this free list starts
            // full or becomes exhausted, so the descriptor cannot claim that
            // an unallocated miss payload is ready.
            for (; missOrdinal < static_cast<uint32_t>(missCount); ++missOrdinal) {
                const uint32_t rank = static_cast<uint32_t>(compactRanks.GetValue(missOrdinal));
                const int32_t indexId = history.GetValue(rank);
                if (indexId >= 0 && static_cast<uint32_t>(indexId) < indexWidth_) {
                    ++validMissCount;
                }
            }
            SyncPipelines<HardEvent::S_MTE3>();
            if (freeHead != originalFreeHead) {
                WriteAllocatedSlots(slotBase, static_cast<uint32_t>(minSlot),
                                    static_cast<uint32_t>(maxSlot) + 1U, indexTile, freeSlots);
            }
            SyncPipelines<HardEvent::S_V>();
            const uint32_t page = TailPageSize();
            if (page != 0U) {
                Duplicate(compactRanks, static_cast<int32_t>(2U * page - 1U), QUERY_HALF);
                PipeBarrier<PIPE_V>();
                And(helper.ReinterpretCast<uint16_t>(), query.ReinterpretCast<uint16_t>(),
                    compactRanks.ReinterpretCast<uint16_t>(), QUERY_HALF * 2U);
                Duplicate(compactRanks, static_cast<int32_t>(page), QUERY_HALF);
                PipeBarrier<PIPE_V>();
                And(compactRanks.ReinterpretCast<uint16_t>(), query.ReinterpretCast<uint16_t>(),
                    compactRanks.ReinterpretCast<uint16_t>(), QUERY_HALF * 2U);
                PipeBarrier<PIPE_V>();
                Add(helper, helper, compactRanks, QUERY_HALF);
                PipeBarrier<PIPE_V>();
                Adds(helper, helper, static_cast<int32_t>(slotCount_), QUERY_HALF);
            } else {
                Adds(helper, query, tailOffsets[q], QUERY_HALF);
            }
            PipeBarrier<PIPE_V>();
            Select(history.ReinterpretCast<float>(), historyMask,
                   output.ReinterpretCast<float>(), helper.ReinterpretCast<float>(),
                   SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
            allocatedCounts[q] = freeHead - originalFreeHead;
            if (planTokens_ != 0U) {
                WritePlan(row, half, query, history, misses, allocatedCounts[q],
                    prepareMode_ != 0U && originalFreeHead >= 0 &&
                        originalFreeHead <= static_cast<int32_t>(FREE_SLOT_HALF) &&
                        static_cast<uint32_t>(allocatedCounts[q]) == validMissCount, predictedCount);
            }
            SyncPipelines<HardEvent::V_MTE3>();
            DataCopy(residentSlotsGm_[queryBase], output, QUERY_HALF);
            if (!compactPlan_) { DataCopy(missMaskGm_[queryBase], misses, QUERY_HALF); }
            if (!compactPlan_) { DataCopy(attentionSlotsGm_[queryBase], history, QUERY_HALF); }
            if constexpr (PREDICT) {
                if (freeHead != originalFreeHead &&
                    freeListStateGm_.GetValue(
                        headOffset + PREDICTION_START_OFFSET) == 0) {
                    freeListStateGm_.SetValue(
                        headOffset + PREDICTION_START_OFFSET,
                        -originalFreeHead - 1);
                }
            }
            freeListStateGm_.SetValue(headOffset, freeHead);
        }
    }

    template <bool PREDICT, bool REUSE_PROBE = false>
    __aicore__ inline void ProcessHalf(uint32_t firstRow, uint32_t rowCount, uint32_t half,
                                      int32_t (&allocatedCounts)[MAX_QUERY_ROWS]) {
        DrainOutputs();
        auto queries = queryBuf_.Get<int32_t>();
        auto outputs = outBuf_.Get<int32_t>();
        auto histories = mappedTailBuf_.Get<int32_t>();
        auto historyMasks = historyMaskBuf_.Get<uint8_t>();
        auto helper = helperBuf_.Get<int32_t>();
        auto misses = missBuf_.Get<int32_t>();
        auto mask = maskBuf_.Get<uint8_t>();
        bool active[MAX_QUERY_ROWS] = {false};
        int32_t rowPools[MAX_QUERY_ROWS] = {NOT_FOUND, NOT_FOUND, NOT_FOUND, NOT_FOUND};
        int32_t tailOffsets[MAX_QUERY_ROWS] = {0};
        int32_t commonPool = NOT_FOUND;
        bool sharedPool = true;

        for (uint32_t q = 0; q < rowCount; ++q) {
            const uint32_t row = firstRow + q;
            const uint64_t queryBase = static_cast<uint64_t>(row) * QUERY_COUNT + half * QUERY_HALF;
            auto query = queries[q * QUERY_HALF];
            auto output = outputs[q * QUERY_HALF];
            auto history = histories[q * QUERY_HALF];
            auto historyMask = historyMasks[q * QUERY_HALF];
            Duplicate(history, NOT_FOUND, QUERY_HALF);
            const int32_t mode = ReadMetadata(requestModesGm_, 0U, row);
            const int32_t pool = ReadMetadata(requestPoolIndicesGm_, 1U, row);
            const bool writesPlanBody = mode == DENSE_ROW_MODE ||
                (mode == SPARSE_ROW_MODE && pool >= 0 && static_cast<uint32_t>(pool) < poolCapacity_);
            if (planTokens_ != 0U) { InitializePlan(row, half, pool, !writesPlanBody); }
            if (mode != SPARSE_ROW_MODE) {
                WriteNonSparseRow(queryBase, mode, query, output, misses, history);
                DrainOutputs();
                continue;
            }
            if (pool < 0 || static_cast<uint32_t>(pool) >= poolCapacity_) {
                WriteInactiveRow(queryBase, output, misses, history);
                DrainOutputs();
                continue;
            }
            active[q] = true;
            rowPools[q] = pool;
            if (commonPool == NOT_FOUND) { commonPool = pool; }
            else if (commonPool != pool) { sharedPool = false; }
            const int32_t sequenceTail = HistoryBoundary(row);
            tailOffsets[q] = ReadMetadata(residentTailBlockStartsGm_, 3U, row) - sequenceTail;
            DataCopy(query, topkTokenPositionsGm_[queryBase], QUERY_HALF);
            if constexpr (REUSE_PROBE) {
                DataCopy(output, residentSlotsGm_[queryBase], QUERY_HALF);
            }
            SyncPipelines<HardEvent::MTE2_V>();
            Adds(helper, query, static_cast<int32_t>(1) - sequenceTail, QUERY_HALF);
            Relu(helper, helper, QUERY_HALF);
            CompareScalar(historyMask, helper, static_cast<int32_t>(0), CMPMODE::EQ, QUERY_HALF);
            PipeBarrier<PIPE_V>();
            Duplicate(helper, NOT_FOUND, QUERY_HALF);
            Select(history.ReinterpretCast<float>(), historyMask, query.ReinterpretCast<float>(),
                   helper.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
            if constexpr (!REUSE_PROBE) { Duplicate(output, NOT_FOUND, QUERY_HALF); }
            PipeBarrier<PIPE_V>();
        }
        if (commonPool != NOT_FOUND && !REUSE_PROBE) {
            if (sharedPool) {
                LookupRows<PREDICT>(0U, rowCount, commonPool);
            } else {
                for (uint32_t q = 0; q < rowCount; ++q) {
                    if (active[q]) { LookupRows<PREDICT>(q, 1U, rowPools[q]); }
                }
            }
        }
        SyncPipelines<HardEvent::V_S>();
        ProcessMissRows<PREDICT, REUSE_PROBE>(firstRow, rowCount, half, active, rowPools,
                                 tailOffsets, allocatedCounts);
    }

    // Each expanded row maps to at most one compact query. The two halves
    // write disjoint plan ranges; only half zero initializes controls/layout.
    __aicore__ inline void InitializePlan(uint32_t row, uint32_t half,
                                         int32_t pool, bool initializeBody) {
        const int32_t token = planRowsGm_.GetValue(row);
        if (token < 0 || static_cast<uint32_t>(token) >= planTokens_) { return; }
        const int32_t position = sequenceTailBlockStartsGm_.GetValue(row) + row % rowsPerRequest_;
        const bool writeHost = prepareMode_ != 0U && writeHost_ != 0U &&
            pool >= 0 && static_cast<uint32_t>(pool) < poolCapacity_ && position >= 0;
        const uint32_t page = TailPageSize();
        const uint32_t slot = page != 0U && position >= 0 ? slotCount_ +
            ((position / page) % 2U) * 2U * page + position % page : slotCount_ + row % rowsPerRequest_;
        InitializeTokenPlan(static_cast<uint32_t>(token), half, pool, initializeBody, position, slot, writeHost);
    }

    __aicore__ inline void InitializeTokenPlan(uint32_t token, uint32_t half,
        int32_t pool, bool initializeBody, int32_t position, uint32_t currentSlot, bool writeHost) {
        auto scratch = helperBuf_.Get<int32_t>();
        auto packed = planBuf_.Get<int16_t>();
        Duplicate(packed, static_cast<int16_t>(0), QUERY_HALF);
        const uint64_t base = static_cast<uint64_t>(token) * planStorage_;
        if (lookupPhase_ == LOOKUP_PHASE_RECONCILE && initializeBody) {
            SyncPipelines<HardEvent::V_MTE3>();
            DataCopy(leaderPlanGm_[base + planBegin_ + half * QUERY_HALF], packed, QUERY_HALF);
            DrainOutputs();
        }
        // Sparse and dense rows overwrite both body tensors in WritePlan.
        // Padding and invalid-pool rows still need an explicit empty body.
        if (initializeBody) {
            Duplicate(scratch, NOT_FOUND, QUERY_HALF);
            SyncPipelines<HardEvent::V_MTE3>();
            DataCopy(planMembershipGm_[base + planBegin_ + half * QUERY_HALF], packed, QUERY_HALF);
            if (!compactPlan_) { DataCopy(planIndicesGm_[static_cast<uint64_t>(token) * QUERY_COUNT + half * QUERY_HALF], scratch, QUERY_HALF); }
            DrainOutputs();
        } else {
            SyncPipelines<HardEvent::V_S>();
        }
        packed.SetValue(0, 0);
        packed.SetValue(1, PLAN_MISS_READY);
        packed.SetValue(2, static_cast<int16_t>(0));
        SyncPipelines<HardEvent::S_MTE3>();
        DataCopy(planMembershipGm_[base + planMissDescriptor_ + half * 16U], packed, 16U);
        if (lookupPhase_ == LOOKUP_PHASE_RECONCILE) {
            DataCopy(leaderPlanGm_[base + planMissDescriptor_ + half * 16U], packed, 16U);
        }
        DrainOutputs();
        if (half != 0U) { return; }
        // Compact payloads and the reserved prefix are consumed only up to
        // the counts published in the descriptors. Resetting the descriptor
        // is sufficient and avoids about 24 KiB of stores per plan token.
        packed.SetValue(0, PLAN_READY);
        packed.SetValue(1, PLAN_EXTERNAL);
        packed.SetValue(2, QUERY_COUNT);
        packed.SetValue(3, planBegin_);
        packed.SetValue(4, pool >= 0 ? pool : 0);
        packed.SetValue(5, PLAN_DIRECT);
        packed.SetValue(6, cacheStride_);
        packed.SetValue(7, ROW_PRIVATE_PLAN);
        // The same explicit current-row descriptor is consumed by C8/C16 SFA.
        // Non-prepare callers and padding never enable Host writes.
        packed.SetValue(11, static_cast<int16_t>(static_cast<uint32_t>(position) & 0xffffU));
        packed.SetValue(12, static_cast<int16_t>(static_cast<uint32_t>(position) >> 16U));
        packed.SetValue(13, static_cast<int16_t>(writeHost));
        packed.SetValue(14, static_cast<int16_t>(currentSlot));
        packed.SetValue(15, CURRENT_KV_DESCRIPTOR_MARKER);
        SyncPipelines<HardEvent::S_MTE3>();
        DataCopy(planMembershipGm_[base + planControl_], packed, 16U);
        if (lookupPhase_ == LOOKUP_PHASE_RECONCILE) {
            DataCopy(leaderPlanGm_[base + planControl_], packed, 16U);
        }
        // The next row reuses packed for its miss descriptors. Compact
        // plans have no following layout stores to drain this header DMA.
        DrainOutputs();
        if (!compactPlan_) {
            Duplicate(scratch, static_cast<int32_t>(0), QUERY_HALF);
            SyncPipelines<HardEvent::V_MTE3>();
            const uint64_t statusBase = static_cast<uint64_t>(token) * PLAN_STATUS;
            DataCopy(planStatusGm_[statusBase], scratch, QUERY_HALF);
            DataCopy(planStatusGm_[statusBase + QUERY_HALF], scratch, QUERY_HALF);
            DataCopy(planStatusGm_[statusBase + QUERY_COUNT], scratch, 16U);
            DrainOutputs();
            const uint32_t pages = cacheStride_ / PLAN_PAGE;
            const int32_t physicalPool = pool >= 0 ? pool : 0;
            CreateVecIndex(scratch, physicalPool * static_cast<int32_t>(pages), QUERY_HALF);
            SyncPipelines<HardEvent::V_MTE3>();
            DataCopyExtParams params{1U, pages * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPad(planTableGm_[static_cast<uint64_t>(token) * pages], scratch, params);
            DrainOutputs();
            scratch.SetValue(0, cacheStride_);
            SyncPipelines<HardEvent::S_MTE3>();
            DataCopyExtParams lengthParams{1U, sizeof(int32_t), 0U, 0U, 0U};
            DataCopyPad(planLengthsGm_[token], scratch, lengthParams);
            DrainOutputs();
        }
    }

    __aicore__ inline void WritePlan(uint32_t row, uint32_t half,
        LocalTensor<int32_t>& query, LocalTensor<int32_t>& slots, LocalTensor<int32_t>& misses,
        int32_t missCount = 0, bool safe = false, int32_t predictedCount = 0) {
        const int32_t token = planRowsGm_.GetValue(row);
        if (token < 0 || static_cast<uint32_t>(token) >= planTokens_) { return; }
        auto encoded = helperBuf_.Get<int32_t>();
        auto negative = deltaBuf_.Get<int32_t>();
        auto mask = maskBuf_.Get<uint8_t>();
        auto packed = planBuf_.Get<int16_t>();
        Adds(encoded, slots, static_cast<int32_t>(1), QUERY_HALF);
        PipeBarrier<PIPE_V>();
        Muls(negative, encoded, static_cast<int32_t>(-1), QUERY_HALF);
        CompareScalar(mask, misses, static_cast<int32_t>(1), CMPMODE::EQ, QUERY_HALF);
        PipeBarrier<PIPE_V>();
        auto ef = encoded.ReinterpretCast<float>();
        auto nf = negative.ReinterpretCast<float>();
        Select(ef, mask, nf, ef, SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
        if (!compactPlan_) {
            CompareScalar(mask, query, NOT_FOUND, CMPMODE::EQ, QUERY_HALF);
            Duplicate(negative, static_cast<int32_t>(0), QUERY_HALF);
            PipeBarrier<PIPE_V>();
            Select(ef, mask, nf, ef, SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_V>();
        Cast(packed, encoded, RoundMode::CAST_NONE, QUERY_HALF);
        if (!compactPlan_) {
            Duplicate(negative, NOT_FOUND, QUERY_HALF);
            PipeBarrier<PIPE_V>();
            auto sf = slots.ReinterpretCast<float>();
            Select(ef, mask, nf, sf, SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
        }
        SyncPipelines<HardEvent::V_MTE3>();
        if (lookupPhase_ == LOOKUP_PHASE_RECONCILE) {
            DataCopy(leaderPlanGm_[static_cast<uint64_t>(token) * planStorage_ + planBegin_ + half * QUERY_HALF], packed, QUERY_HALF);
            DrainOutputs();
            CompareScalar(mask, misses, static_cast<int32_t>(2), CMPMODE::EQ, QUERY_HALF);
            PipeBarrier<PIPE_V>();
            Select(ef, mask, nf, ef, SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
            PipeBarrier<PIPE_V>();
            Cast(packed, encoded, RoundMode::CAST_NONE, QUERY_HALF);
            SyncPipelines<HardEvent::V_MTE3>();
        }
        DataCopy(planMembershipGm_[static_cast<uint64_t>(token) * planStorage_ + planBegin_ + half * QUERY_HALF], packed, QUERY_HALF);
        if (!compactPlan_) { DataCopy(planIndicesGm_[static_cast<uint64_t>(token) * QUERY_COUNT + half * QUERY_HALF], encoded, QUERY_HALF); }
        DrainOutputs();
        // Prepared queries are range checked. With free capacity remaining,
        // every valid historical miss was allocated; tails already have slots.
        packed.SetValue(0, static_cast<int16_t>(missCount));
        packed.SetValue(1, safe ? PLAN_MISS_READY : 0);
        packed.SetValue(2, static_cast<int16_t>(0));
        packed.SetValue(3, static_cast<int16_t>(0));
        packed.SetValue(4, PLAN_SHARED_PREFETCH_READY);
        SyncPipelines<HardEvent::S_MTE3>();
        if (lookupPhase_ == LOOKUP_PHASE_RECONCILE) {
            DataCopy(leaderPlanGm_[static_cast<uint64_t>(token) * planStorage_ +
                    planMissDescriptor_ + half * 16U], packed, 16U);
            DrainOutputs();
            packed.SetValue(0, static_cast<int16_t>(missCount + predictedCount));
            SyncPipelines<HardEvent::S_MTE3>();
        }
        DataCopy(planMembershipGm_[static_cast<uint64_t>(token) * planStorage_ +
                    planMissDescriptor_ + half * 16U], packed, 16U);
        DrainOutputs();
    }

    __aicore__ inline void WriteAllocatedSlots(uint64_t slotBase, uint32_t begin,
        uint32_t end, LocalTensor<int32_t>& slotTokens, LocalTensor<int32_t>& scratch) {
        // Adjacent free-list segments can share a 32-byte block after Maintain.
        // Write exact edges rather than rounding outwards and overwriting a
        // neighbouring core's newly allocated slots with stale padding values.
        constexpr uint32_t BLOCK_ELEMENTS = 32U / sizeof(int32_t);
        uint32_t prefix = (BLOCK_ELEMENTS - begin % BLOCK_ELEMENTS) % BLOCK_ELEMENTS;
        if (prefix > end - begin) { prefix = end - begin; }
        const uint32_t middleBegin = begin + prefix;
        uint32_t middleEnd = end / BLOCK_ELEMENTS * BLOCK_ELEMENTS;
        if (middleEnd < middleBegin) { middleEnd = middleBegin; }
        const uint32_t suffix = end - middleEnd;
        for (uint32_t i = 0; i < prefix; ++i) {
            scratch.SetValue(i, slotTokens.GetValue(begin + i));
        }
        for (uint32_t i = 0; i < suffix; ++i) {
            scratch.SetValue(BLOCK_ELEMENTS + i, slotTokens.GetValue(middleEnd + i));
        }
        SyncPipelines<HardEvent::S_MTE3>();
        if (prefix != 0U) {
            DataCopyExtParams params{1U, prefix * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPad(residentSlotToTokenPositionGm_[slotBase + begin], scratch, params);
        }
        if (middleEnd > middleBegin) {
            DataCopy(residentSlotToTokenPositionGm_[slotBase + middleBegin],
                     slotTokens[middleBegin], middleEnd - middleBegin);
        }
        if (suffix != 0U) {
            DataCopyExtParams params{1U, suffix * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
            DataCopyPad(residentSlotToTokenPositionGm_[slotBase + middleEnd], scratch[BLOCK_ELEMENTS], params);
        }
    }

    __aicore__ inline void WriteInactiveRow(uint64_t queryReqBase,
        LocalTensor<int32_t>& outTile,
        LocalTensor<int32_t>& missTile,
        LocalTensor<int32_t>& attentionSlotTile) {
        Duplicate(outTile, static_cast<int32_t>(0), QUERY_HALF);
        Duplicate(missTile, static_cast<int32_t>(0), QUERY_HALF);
        Duplicate(attentionSlotTile, NOT_FOUND, QUERY_HALF);
        PipeBarrier<PIPE_ALL>();
        DataCopy(residentSlotsGm_[queryReqBase], outTile, QUERY_HALF);
        if (!compactPlan_) { DataCopy(missMaskGm_[queryReqBase], missTile, QUERY_HALF); }
        if (!compactPlan_) { DataCopy(attentionSlotsGm_[queryReqBase],
                 attentionSlotTile,
                 QUERY_HALF); }
        SyncPipelines<HardEvent::MTE3_V>();
    }

    __aicore__ inline void WriteNonSparseRow(
        uint64_t queryReqBase,
        int32_t requestMode,
        LocalTensor<int32_t>& queryTile,
        LocalTensor<int32_t>& outTile,
        LocalTensor<int32_t>& missTile,
        LocalTensor<int32_t>& attentionSlotTile) {
        if (requestMode != DENSE_ROW_MODE) {
            WriteInactiveRow(
                queryReqBase, outTile, missTile, attentionSlotTile);
            return;
        }
        DataCopy(queryTile, topkTokenPositionsGm_[queryReqBase], QUERY_HALF);
        Duplicate(outTile, static_cast<int32_t>(0), QUERY_HALF);
        Duplicate(missTile, static_cast<int32_t>(0), QUERY_HALF);
        SyncPipelines<HardEvent::MTE2_V>();
        SyncPipelines<HardEvent::V_MTE3>();
        DataCopy(residentSlotsGm_[queryReqBase], outTile, QUERY_HALF);
        if (!compactPlan_) { DataCopy(missMaskGm_[queryReqBase], missTile, QUERY_HALF); }
        if (!compactPlan_) { DataCopy(attentionSlotsGm_[queryReqBase], queryTile, QUERY_HALF); }
        if (planTokens_ != 0U) {
            WritePlan(static_cast<uint32_t>(queryReqBase / QUERY_COUNT),
                      static_cast<uint32_t>(queryReqBase % QUERY_COUNT) / QUERY_HALF,
                      queryTile, queryTile, missTile);
        }
        SyncPipelines<HardEvent::MTE3_V>();
    }

    __aicore__ inline void PublishScalarState() {
        Barrier();
        DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
                                 DcciDst::CACHELINE_OUT>(freeListStateGm_);
        DataSyncBarrier<MemDsbT::ALL>();
    }

    template <HardEvent event>
    __aicore__ inline void SyncPipelines() {
        event_t eventId = static_cast<event_t>(pipe_->FetchEventID(event));
        SetFlag<event>(eventId);
        WaitFlag<event>(eventId);
    }

    static constexpr bool compactPlan_ = COMPACT_PLAN;
    static constexpr uint32_t planStorage_ = COMPACT_PLAN ? 2096U : PLAN_STORAGE;
    static constexpr uint32_t planBegin_ = COMPACT_PLAN ? 32U : PLAN_BEGIN;
    static constexpr uint32_t planControl_ = COMPACT_PLAN ? 2080U : PLAN_CONTROL;
    static constexpr uint32_t planMissDescriptor_ = COMPACT_PLAN ? 0U : PLAN_MISS_DESCRIPTOR;
    GlobalTensor<int32_t> planRowsGm_, planIndicesGm_, planTableGm_, planLengthsGm_, planStatusGm_;
    GlobalTensor<int16_t> planMembershipGm_, leaderPlanGm_;
    TBuf<TPosition::VECOUT> planBuf_;
    uint32_t planTokens_, cacheStride_;
    uint32_t prepareMode_ = 0U, lookupPhase_ = LOOKUP_PHASE_NORMAL;
    uint32_t tableColumns_ = 0U, idWordStride_ = 1U, writeHost_ = 0U;
    GlobalTensor<int32_t> rawTopkGm_, rawIdsGm_, rawLengthsGm_, rawCumulativeGm_, rawTableGm_;
    GlobalTensor<int32_t> compactQueryGm_, currentSlotsGm_, commonGm_, compactTableGm_, maintainModesGm_;
    TPipe* pipe_;
    TBuf<TPosition::VECIN>   queryBuf_;
    TBuf<TPosition::VECIN>   freeResidentSlotsBuf_;
    TBuf<TPosition::VECIN>   tokenPositionToResidentSlotBufA_;
    TBuf<TPosition::VECOUT>  outBuf_;
    TBuf<TPosition::VECOUT>  missBuf_;
    TBuf<TPosition::VECCALC> deltaBuf_;
    TBuf<TPosition::VECCALC> clampBuf_;
    TBuf<TPosition::VECCALC> helperBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> historyMaskBuf_;
    TBuf<TPosition::VECCALC> mappedTailBuf_;
    GlobalTensor<int32_t> tokenPositionToResidentSlotGm_, residentSlotToTokenPositionGm_, freeResidentSlotsGm_, freeListStateGm_;
    GlobalTensor<int32_t> requestPoolIndicesGm_, topkTokenPositionsGm_, requestModesGm_;
    GlobalTensor<int32_t> sequenceTailBlockStartsGm_, residentTailBlockStartsGm_;
    GlobalTensor<int32_t> residentSlotsGm_, missMaskGm_, attentionSlotsGm_;
    uint32_t numRequests_, poolCapacity_, indexWidth_, indexTileCount_;
    uint32_t rowsPerRequest_, rowsPerGroup_, slotCount_, freeSlotCount_, freeHeadStride_;
    uint32_t metadataStride_;
    TBuf<TPosition::VECIN> metadataBuf_;
};

template <bool COMPACT_PLAN, typename Tiling>
__aicore__ inline void RunVectorLookup(
    GM_ADDR tokenPositionToResidentSlot, GM_ADDR residentSlotToTokenPosition, GM_ADDR freeResidentSlots, GM_ADDR freeListState,
    GM_ADDR requestPoolIndices, GM_ADDR topkTokenPositions, GM_ADDR requestModes,
    GM_ADDR sequenceTailBlockStarts, GM_ADDR residentTailBlockStarts, GM_ADDR planRows,
    GM_ADDR rawTopk, GM_ADDR rawIds, GM_ADDR rawLengths, GM_ADDR rawCumulative, GM_ADDR rawTable,
    GM_ADDR residentSlots, GM_ADDR missMask, GM_ADDR attentionSlots,
    GM_ADDR planMembership, GM_ADDR planIndices, GM_ADDR planTable, GM_ADDR planLengths, GM_ADDR planStatus,
    GM_ADDR prepared, const Tiling& tilingData)
{
    TPipe pipe;
    KernelDsaLookup<COMPACT_PLAN> op;
    op.Init(tokenPositionToResidentSlot, residentSlotToTokenPosition, freeResidentSlots, freeListState, requestPoolIndices,
            topkTokenPositions, requestModes, sequenceTailBlockStarts, residentTailBlockStarts,
            residentSlots, missMask, attentionSlots,
            planRows, planMembership, planIndices, planTable, planLengths, planStatus,
            tilingData.planTokens, tilingData.cacheStride,
            tilingData.numRequests, tilingData.poolCapacity,
            tilingData.indexWidth,
            tilingData.rowsPerRequest, tilingData.rowsPerGroup, tilingData.slotCount,
            tilingData.freeSlotCount, tilingData.freeHeadStride, &pipe);
    op.InitPreparation(rawTopk, rawIds, rawLengths, rawCumulative, rawTable, prepared,
                       tilingData.prepareMode, tilingData.tableColumns, tilingData.idWordStride, tilingData.writeHost);
#if (__CCE_AICORE__ == 310)
    op.PrepareOnly();
#else
    op.Process();
#endif
}

}  // namespace

extern "C" __global__ __aicore__ void dsa_lookup(
    GM_ADDR tokenPositionToResidentSlot, GM_ADDR residentSlotToTokenPosition, GM_ADDR freeResidentSlots, GM_ADDR freeListState,
    GM_ADDR requestPoolIndices, GM_ADDR topkTokenPositions, GM_ADDR requestModes,
    GM_ADDR sequenceTailBlockStarts, GM_ADDR residentTailBlockStarts, GM_ADDR planRows,
    GM_ADDR rawTopk, GM_ADDR rawIds, GM_ADDR rawLengths, GM_ADDR rawCumulative, GM_ADDR rawTable,
    GM_ADDR residentSlots, GM_ADDR missMask, GM_ADDR attentionSlots,
    GM_ADDR tokenPositionToResidentSlotRef, GM_ADDR residentSlotToTokenPositionRef,
    GM_ADDR freeResidentSlotsRef, GM_ADDR freeListStateRef,
    GM_ADDR planMembership, GM_ADDR planIndices, GM_ADDR planTable, GM_ADDR planLengths, GM_ADDR planStatus,
    GM_ADDR prepared, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)tokenPositionToResidentSlotRef;
    (void)residentSlotToTokenPositionRef;
    (void)freeResidentSlotsRef;
    (void)freeListStateRef;
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
#if (__CCE_AICORE__ == 310)
    // The raw flattened A5 path needs no vector buffers or TPipe setup.
    if (tilingData.prepareMode != 0U) {
#endif
    if ((tilingData.prepareMode & 4U) != 0U) {
        RunVectorLookup<true>(
            tokenPositionToResidentSlot, residentSlotToTokenPosition, freeResidentSlots, freeListState,
            requestPoolIndices, topkTokenPositions, requestModes, sequenceTailBlockStarts, residentTailBlockStarts, planRows,
            rawTopk, rawIds, rawLengths, rawCumulative, rawTable, residentSlots, missMask, attentionSlots,
            planMembership, planIndices, planTable, planLengths, planStatus, prepared, tilingData);
    } else {
        RunVectorLookup<false>(
            tokenPositionToResidentSlot, residentSlotToTokenPosition, freeResidentSlots, freeListState,
            requestPoolIndices, topkTokenPositions, requestModes, sequenceTailBlockStarts, residentTailBlockStarts, planRows,
            rawTopk, rawIds, rawLengths, rawCumulative, rawTable, residentSlots, missMask, attentionSlots,
            planMembership, planIndices, planTable, planLengths, planStatus, prepared, tilingData);
    }
#if (__CCE_AICORE__ == 310)
    }
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    __ubuf__ int32_t simtScratch[AscendC::DsaLookupSimt::SCRATCH_WORDS];
    // Prepare writes expanded rows and metadata into one packed output. The
    // original input pointers are placeholders in prepare modes 1 and 2.
    if (tilingData.prepareMode != 0U) {
        auto preparedRows = reinterpret_cast<__gm__ int32_t*>(prepared);
        topkTokenPositions = reinterpret_cast<GM_ADDR>(preparedRows);
        preparedRows += tilingData.numRequests * 2048U;
        requestPoolIndices = reinterpret_cast<GM_ADDR>(preparedRows);
        preparedRows += tilingData.numRequests;
        requestModes = reinterpret_cast<GM_ADDR>(preparedRows);
        preparedRows += tilingData.numRequests;
        sequenceTailBlockStarts = reinterpret_cast<GM_ADDR>(preparedRows);
        preparedRows += tilingData.numRequests;
        residentTailBlockStarts = reinterpret_cast<GM_ADDR>(preparedRows);
        preparedRows += tilingData.numRequests;
        planRows = reinterpret_cast<GM_ADDR>(preparedRows);
    }
    __gm__ int16_t* leaderMembership = nullptr;
    if (((tilingData.prepareMode >> LOOKUP_PHASE_SHIFT) & LOOKUP_PHASE_MASK) ==
        LOOKUP_PHASE_RECONCILE) {
        const uint64_t offset = tilingData.numRequests * (2048U + 6U) +
            tilingData.planTokens * (2048U + 7U + tilingData.tableColumns);
        leaderMembership = reinterpret_cast<__gm__ int16_t*>(prepared) + ((offset + 7U) / 8U * 8U) * 2U;
        asc_vf_call<AscendC::DsaLookupSimt::Reconcile>(
            dim3(AscendC::DsaLookupSimt::THREADS),
            reinterpret_cast<__gm__ int32_t*>(tokenPositionToResidentSlot),
            reinterpret_cast<__gm__ int32_t*>(residentSlotToTokenPosition),
            reinterpret_cast<__gm__ int32_t*>(freeResidentSlots),
            reinterpret_cast<__gm__ int32_t*>(freeListState),
            reinterpret_cast<__gm__ int32_t*>(requestPoolIndices),
            reinterpret_cast<__gm__ int32_t*>(topkTokenPositions),
            reinterpret_cast<__gm__ int32_t*>(requestModes),
            reinterpret_cast<__gm__ int32_t*>(sequenceTailBlockStarts),
            tilingData.numRequests, tilingData.poolCapacity, tilingData.indexWidth,
            tilingData.rowsPerRequest, tilingData.slotCount,
            tilingData.freeSlotCount, tilingData.freeHeadStride,
            simtScratch, reinterpret_cast<__gm__ int32_t*>(planRows),
            leaderMembership, GetBlockIdx(), GetBlockNum());
        GlobalTensor<int32_t> reconcileHeadGm;
        reconcileHeadGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(freeListState),
            static_cast<uint64_t>(tilingData.poolCapacity) * tilingData.freeHeadStride);
        DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
                                 DcciDst::CACHELINE_OUT>(reconcileHeadGm);
        DataSyncBarrier<MemDsbT::ALL>();
        SyncAll();
        DataSyncBarrier<MemDsbT::ALL>();
    }
    // A second NORMAL job in one VF invocation can corrupt the miss scan
    // prefix and allocate the same slot to different tokens. Keep each VF
    // invocation to one job; preserve the original prediction/reconcile path.
    const bool normal_phase = ((tilingData.prepareMode >> LOOKUP_PHASE_SHIFT) & LOOKUP_PHASE_MASK) == LOOKUP_PHASE_NORMAL;
    const uint32_t jobs = tilingData.numRequests * 2U;
    const uint32_t vf_waves = normal_phase ? (jobs + GetBlockNum() - 1U) / GetBlockNum() : 1U;
    for (uint32_t wave = 0U; wave < vf_waves; ++wave) {
        asc_vf_call<AscendC::DsaLookupSimt::Run>(
            dim3(AscendC::DsaLookupSimt::THREADS),
            reinterpret_cast<__gm__ int32_t*>(tokenPositionToResidentSlot),
            reinterpret_cast<__gm__ int32_t*>(residentSlotToTokenPosition),
            reinterpret_cast<__gm__ int32_t*>(freeResidentSlots),
            reinterpret_cast<__gm__ int32_t*>(freeListState),
            reinterpret_cast<__gm__ int32_t*>(requestPoolIndices),
            reinterpret_cast<__gm__ int32_t*>(topkTokenPositions),
            reinterpret_cast<__gm__ int32_t*>(requestModes),
            reinterpret_cast<__gm__ int32_t*>(sequenceTailBlockStarts),
            reinterpret_cast<__gm__ int32_t*>(residentTailBlockStarts),
            reinterpret_cast<__gm__ int32_t*>(planRows),
            reinterpret_cast<__gm__ int32_t*>(residentSlots),
            reinterpret_cast<__gm__ int32_t*>(missMask),
            reinterpret_cast<__gm__ int32_t*>(attentionSlots),
            reinterpret_cast<__gm__ int16_t*>(planMembership),
            reinterpret_cast<__gm__ int32_t*>(planIndices),
            reinterpret_cast<__gm__ int32_t*>(planTable),
            reinterpret_cast<__gm__ int32_t*>(planLengths),
            reinterpret_cast<__gm__ int32_t*>(planStatus),
            simtScratch,
            tilingData.numRequests, tilingData.poolCapacity, tilingData.indexWidth,
            tilingData.rowsPerRequest, tilingData.slotCount,
            tilingData.freeSlotCount, tilingData.freeHeadStride,
            tilingData.planTokens, tilingData.cacheStride,
            tilingData.prepareMode, tilingData.writeHost, leaderMembership,
            GetBlockIdx() + (normal_phase ? wave * GetBlockNum() : 0U),
            normal_phase ? jobs : GetBlockNum());
        Barrier();
    }
    GlobalTensor<int32_t> headGm;
    headGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(freeListState),
                           static_cast<uint64_t>(tilingData.poolCapacity) * tilingData.freeHeadStride);
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
                             DcciDst::CACHELINE_OUT>(headGm);
    DataSyncBarrier<MemDsbT::ALL>();
#endif
}
