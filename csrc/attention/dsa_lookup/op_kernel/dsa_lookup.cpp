#include "kernel_operator.h"

#if (__CCE_AICORE__ == 310)
#include "arch35/dsa_lookup_simt.h"
#endif

using namespace AscendC;

namespace {

constexpr uint32_t INDEX_SIZE = 128U * 1024U;
// 几何随 MTP 变化（SLOT_COUNT / FREE_SLOT_COUNT / FREE_HEAD_STRIDE / ROWS_PER_REQUEST），
// 由 tiling 从 mtp 属性 + 输入张量 shape 派生后作为 runtime 成员传入（见 Init）。
// 每行 free 与每段 free 是设计不变量，固定 2048 / 1024。
constexpr uint32_t FREE_SLOT_PER_ROW = 2048U;
constexpr uint32_t FREE_SLOT_HALF = FREE_SLOT_PER_ROW / 2U;  // 1024（每核 free 段）
constexpr uint32_t QUERY_COUNT = 2U * 1024U;
constexpr uint32_t QUERY_HALF = 1U * 1024U;
// Stream the forward index in 16K-entry tiles; a tile also fits all physical slots.
constexpr uint32_t INDEX_TILE_LEN = 16U * 1024U;
constexpr uint32_t MAX_QUERY_ROWS = 4U;
constexpr uint32_t MAX_METADATA_ROWS = 512U;
constexpr uint32_t INDEX_TILE_COUNT = INDEX_SIZE / INDEX_TILE_LEN;  // 8
constexpr uint32_t FREE_HEAD_SEG_STRIDE = 16U;  // 每段 head 独占一个 64B cache line（16 int32）
constexpr uint32_t PLAN_STORAGE = 16400U;
constexpr uint32_t PLAN_CONTROL = 16384U;
constexpr uint32_t PLAN_BEGIN = PLAN_CONTROL - QUERY_COUNT;
// Each TopK half publishes its own (miss count, safe marker).
constexpr uint32_t PLAN_MISS_DESCRIPTOR = PLAN_BEGIN - 32U;
constexpr int16_t PLAN_MISS_READY = 0x5A4E;
constexpr uint32_t PLAN_MISS_RANKS = 8192U;
constexpr int16_t PLAN_COMPACT_READY = 0x5A50;
constexpr uint32_t PLAN_STATUS = QUERY_COUNT + 16U;
constexpr uint32_t PLAN_PAGE = 128U;
constexpr int16_t PLAN_READY = 0x5A4D;
constexpr int16_t PLAN_EXTERNAL = 0x5A45;
constexpr int16_t PLAN_DIRECT = 0x5A44;
constexpr int16_t CURRENT_KV_DESCRIPTOR_MARKER = 0x5A57;
constexpr int32_t NOT_FOUND = -1;
constexpr int32_t DENSE_ROW_MODE = 1;
constexpr int32_t SPARSE_ROW_MODE = 2;

static_assert(INDEX_SIZE % INDEX_TILE_LEN == 0U, "");

// A pair of AIV blocks owns the two free-list halves of a query-row group.
// Group size is chosen by tiling to reuse index tiles without increasing the
// busiest core pair's row count. Forward index updates remain Maintain's job.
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
        rowsPerRequest_ = rowsPerRequest;
        rowsPerGroup_ = rowsPerGroup;
        slotCount_ = slotCount;
        freeSlotCount_ = freeSlotCount;
        freeHeadStride_ = freeHeadStride;

        tokenPositionToResidentSlotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tokenPositionToResidentSlot),
            static_cast<uint64_t>(poolCapacity_) * INDEX_SIZE);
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
        prepareMode_ = mode;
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
    }

    __aicore__ inline int32_t ReadRawPool(uint32_t request) {
        if (idWordStride_ == 2U && rawIdsGm_.GetValue(request * 2U + 1U) != 0) { return NOT_FOUND; }
        const int32_t id = rawIdsGm_.GetValue(request * idWordStride_);
        return id > 0 && static_cast<uint32_t>(id) <= poolCapacity_ ? id - 1 : NOT_FOUND;
    }

    // Exact-size DMA stores avoid scalar-cache aliasing between adjacent rows.
    __aicore__ inline void StoreMetadata(GlobalTensor<int32_t>& gm, uint32_t offset, int32_t value) {
        auto scratch = missBuf_.Get<int32_t>();
        scratch.SetValue(0, value);
        SyncPipelines<HardEvent::S_MTE3>();
        DataCopyExtParams p{1U, sizeof(int32_t), 0U, 0U, 0U};
        DataCopyPad(gm[offset], scratch, p);
        DrainOutputs();
    }

    __aicore__ inline void Prepare() {
        auto values = queryBuf_.Get<int32_t>();
        auto scratch = helperBuf_.Get<int32_t>();
        auto other = deltaBuf_.Get<int32_t>();
        auto mask = maskBuf_.Get<uint8_t>();
        const uint32_t requests = numRequests_ / rowsPerRequest_;
        // All source metadata is immutable. Each job owns one TopK half.
        for (uint32_t job = GetBlockIdx(); job < numRequests_ * 2U; job += GetBlockNum()) {
            const uint32_t row = job / 2U, half = job % 2U;
            const uint32_t req = row / rowsPerRequest_, local = row % rowsPerRequest_;
            const int32_t start = req == 0U ? 0 : rawCumulativeGm_.GetValue(req - 1U);
            const int32_t end = rawCumulativeGm_.GetValue(req);
            const int32_t token = start + local;
            const bool present = token >= 0 && token < end && static_cast<uint32_t>(token) < planTokens_;
            const int32_t pool = ReadRawPool(req);
            const int32_t length = rawLengthsGm_.GetValue(req);
            const int32_t prefix = length > end - start ? length - (end - start) : 0;
            const int32_t limit = length - (end - start) + local + 1;
            const bool active = present && pool >= 0 && static_cast<uint32_t>(pool) < poolCapacity_;
            if (active && limit > 0) {
                DataCopy(values, rawTopkGm_[static_cast<uint64_t>(token) * QUERY_COUNT + half * QUERY_HALF], QUERY_HALF);
                SyncPipelines<HardEvent::MTE2_V>();
                const int32_t upper = limit < static_cast<int32_t>(INDEX_SIZE) ? limit - 1 : INDEX_SIZE - 1;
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
            StoreMetadata(requestPoolIndicesGm_, row, active ? pool : NOT_FOUND);
            StoreMetadata(requestModesGm_, row, active ? SPARSE_ROW_MODE : 0);
            StoreMetadata(sequenceTailBlockStartsGm_, row, active ? prefix : 0);
            StoreMetadata(residentTailBlockStartsGm_, row, slotCount_);
            StoreMetadata(planRowsGm_, row, present ? token : NOT_FOUND);
            StoreMetadata(maintainModesGm_, row, active ? 3 : 0);
            if (!present) { continue; }
            const int32_t sink = token / rowsPerRequest_ * cacheStride_ + slotCount_ + rowsPerRequest_ + token % rowsPerRequest_;
            StoreMetadata(currentSlotsGm_, token, active ? pool * cacheStride_ + slotCount_ + local : sink);
            StoreMetadata(commonGm_, token, length);
            const int32_t rawId = rawIdsGm_.GetValue(req * idWordStride_);
            StoreMetadata(commonGm_, planTokens_ + token * 2U, rawId);
            StoreMetadata(commonGm_, planTokens_ + token * 2U + 1U,
                idWordStride_ == 2U ? rawIdsGm_.GetValue(req * 2U + 1U) : (rawId < 0 ? -1 : 0));
            StoreMetadata(commonGm_, 3U * planTokens_ + token, prefix);
            StoreMetadata(commonGm_, 4U * planTokens_ + token, limit);
            StoreMetadata(commonGm_, 5U * planTokens_ + token, token + 1);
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
        if (prepareMode_ == 2U) {
            const uint32_t chunks = INDEX_TILE_COUNT + slotCount_ / QUERY_HALF;
            auto invalidValues = tokenPositionToResidentSlotBufA_.Get<int32_t>();
            for (uint32_t job = GetBlockIdx(); job < requests * chunks; job += GetBlockNum()) {
                const uint32_t req = job / chunks, chunk = job % chunks;
                const int32_t start = req == 0U ? 0 : rawCumulativeGm_.GetValue(req - 1U);
                const int32_t end = rawCumulativeGm_.GetValue(req);
                const int32_t pool = ReadRawPool(req);
                if (start >= end || start >= static_cast<int32_t>(planTokens_) || pool < 0 ||
                    static_cast<uint32_t>(pool) >= poolCapacity_) { continue; }
                const int32_t length = rawLengthsGm_.GetValue(req);
                const int32_t cutoff = length > end - start ? length - (end - start) : 0;
                const bool forward = chunk < INDEX_TILE_COUNT;
                const uint32_t pos = forward ? chunk * INDEX_TILE_LEN : (chunk - INDEX_TILE_COUNT) * QUERY_HALF;
                if (forward) {
                    if (pos + INDEX_TILE_LEN <= static_cast<uint32_t>(cutoff)) { continue; }
                    const uint64_t base = static_cast<uint64_t>(pool) * INDEX_SIZE + pos;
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
        const uint32_t half = GetBlockIdx() % 2U;
        const uint32_t groupCount = numRequests_ / rowsPerGroup_;
        for (uint32_t group = GetBlockIdx() / 2U; group < groupCount;
             group += GetBlockNum() / 2U) {
            const uint32_t firstRow = group * rowsPerGroup_;
            int32_t pool = NOT_FOUND;
            bool sharedPool = true;
            for (uint32_t q = 0; q < rowsPerGroup_; ++q) {
                const int32_t rowPool = ReadMetadata(requestPoolIndicesGm_, 1U, firstRow + q);
                if (ReadMetadata(requestModesGm_, 0U, firstRow + q) != SPARSE_ROW_MODE ||
                    rowPool < 0 || static_cast<uint32_t>(rowPool) >= poolCapacity_) {
                    continue;
                }
                if (pool != NOT_FOUND && pool != rowPool) { sharedPool = false; }
                pool = rowPool;
            }
            if (sharedPool) {
                ProcessGroup(firstRow, rowsPerGroup_, half);
            } else {
                // Preserve per-row pool mappings for callers that do not group
                // all active sparse rows of a request onto the same pool.
                for (uint32_t q = 0; q < rowsPerGroup_; ++q) {
                    ProcessGroup(firstRow + q, 1U, half);
                }
            }
        }
        PublishScalarState();
    }

    __aicore__ inline void PrepareOnly() {
        if (prepareMode_ != 0U) { Prepare(); }
    }

private:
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

    __aicore__ inline void ProcessGroup(uint32_t firstRow, uint32_t rowCount, uint32_t half)
    {
        DrainOutputs();
        auto queries = queryBuf_.Get<int32_t>();
        auto outputs = outBuf_.Get<int32_t>();
        auto histories = mappedTailBuf_.Get<int32_t>();
        auto historyMasks = historyMaskBuf_.Get<uint8_t>();
        auto indexTileA = tokenPositionToResidentSlotBufA_.Get<int32_t>();
        auto indexFloat = indexTileA.ReinterpretCast<float>();
        auto freeResidentSlotsTile = freeResidentSlotsBuf_.Get<int32_t>();
        auto missTile = missBuf_.Get<int32_t>();
        auto deltaTile = deltaBuf_.Get<int32_t>();
        auto clampTile = clampBuf_.Get<int32_t>();
        auto helperTile = helperBuf_.Get<int32_t>();
        auto helperTileFloat = helperTile.ReinterpretCast<float>();
        auto offsetTileU32 = clampTile.ReinterpretCast<uint32_t>();
        auto candidateTileFloat = deltaTile.ReinterpretCast<float>();
        auto maskTile = maskBuf_.Get<uint8_t>();
        bool active[MAX_QUERY_ROWS] = {false};
        int32_t tailOffsets[MAX_QUERY_ROWS] = {0};
        int32_t pool = NOT_FOUND;

        for (uint32_t q = 0; q < rowCount; ++q) {
            const uint32_t row = firstRow + q;
            const uint64_t queryReqBase = static_cast<uint64_t>(row) * QUERY_COUNT + half * QUERY_HALF;
            auto queryTile = queries[q * QUERY_HALF];
            auto outTile = outputs[q * QUERY_HALF];
            auto mappedTailTile = histories[q * QUERY_HALF];
            auto historyMaskTile = historyMasks[q * QUERY_HALF];
            Duplicate(mappedTailTile, NOT_FOUND, QUERY_HALF);
            const int32_t mode = ReadMetadata(requestModesGm_, 0U, row);
            const int32_t rowPool = ReadMetadata(requestPoolIndicesGm_, 1U, row);
            if (planTokens_ != 0U) { InitializePlan(row, half, rowPool); }
            if (mode != SPARSE_ROW_MODE) {
                WriteNonSparseRow(queryReqBase, mode, queryTile, outTile, missTile, mappedTailTile);
                DrainOutputs();
                continue;
            }
            if (rowPool < 0 || static_cast<uint32_t>(rowPool) >= poolCapacity_) {
                WriteInactiveRow(queryReqBase, outTile, missTile, mappedTailTile);
                DrainOutputs();
                continue;
            }
            active[q] = true;
            pool = rowPool;
            const int32_t sequenceTail = ReadMetadata(sequenceTailBlockStartsGm_, 2U, row);
            tailOffsets[q] = ReadMetadata(residentTailBlockStartsGm_, 3U, row) - sequenceTail;
            DataCopy(queryTile, topkTokenPositionsGm_[queryReqBase], QUERY_HALF);
            SyncPipelines<HardEvent::MTE2_V>();
            Adds(helperTile, queryTile, static_cast<int32_t>(1) - sequenceTail, QUERY_HALF);
            Relu(helperTile, helperTile, QUERY_HALF);
            CompareScalar(historyMaskTile, helperTile, static_cast<int32_t>(0), CMPMODE::EQ, QUERY_HALF);
            PipeBarrier<PIPE_V>();
            Duplicate(helperTile, NOT_FOUND, QUERY_HALF);
            auto mappedFloat = mappedTailTile.ReinterpretCast<float>();
            auto queryFloat = queryTile.ReinterpretCast<float>();
            Select(mappedFloat, historyMaskTile, queryFloat, helperTileFloat,
                   SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
            Duplicate(outTile, NOT_FOUND, QUERY_HALF);
            PipeBarrier<PIPE_ALL>();
        }
        if (pool == NOT_FOUND) { return; }
        const uint64_t indexReqBase = static_cast<uint64_t>(pool) * INDEX_SIZE;
        const uint64_t slotReqBase = static_cast<uint64_t>(pool) * slotCount_;

        // Each index tile is transferred once, then reused by every sparse
        // query row in this pool. Row-specific query and result tiles stay in UB.
        for (uint32_t t = 0; t < INDEX_TILE_COUNT; ++t) {
            DataCopy(indexTileA, tokenPositionToResidentSlotGm_[indexReqBase + t * INDEX_TILE_LEN], INDEX_TILE_LEN);
            SyncPipelines<HardEvent::MTE2_V>();
            const uint32_t count = rowCount * QUERY_HALF;
            auto outTileFloat = outputs.ReinterpretCast<float>();
            Adds(deltaTile, histories, -static_cast<int32_t>(t * INDEX_TILE_LEN), count);
            Relu(clampTile, deltaTile, count);
            Adds(helperTile, clampTile, -static_cast<int32_t>(INDEX_TILE_LEN - 1U), count);
            Relu(helperTile, helperTile, count);
            Muls(helperTile, helperTile, static_cast<int32_t>(-1), count);
            Add(clampTile, clampTile, helperTile, count);
            Muls(helperTile, clampTile, static_cast<int32_t>(-1), count);
            Add(helperTile, helperTile, deltaTile, count);
            CompareScalar(maskTile, helperTile, static_cast<int32_t>(0), CMPMODE::EQ, count);
            Muls(clampTile, clampTile, static_cast<int32_t>(sizeof(int32_t)), count);
            // delta and clamp are dead after forming the mask/byte offsets;
            // reuse them for gathered candidates and offsets to fit Q rows in UB.
            Gather(candidateTileFloat, indexFloat, offsetTileU32, 0, count);
            Select(outTileFloat, maskTile, candidateTileFloat, outTileFloat,
                   SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
            PipeBarrier<PIPE_V>();
            SyncPipelines<HardEvent::V_MTE2>();
        }
        DataCopy(indexTileA, residentSlotToTokenPositionGm_[slotReqBase], slotCount_);
        SyncPipelines<HardEvent::MTE2_S>();
        SyncPipelines<HardEvent::V_S>();

        for (uint32_t q = 0; q < rowCount; ++q) {
            if (!active[q]) { continue; }
            DrainOutputs();
            const uint32_t row = firstRow + q;
            const uint64_t queryReqBase = static_cast<uint64_t>(row) * QUERY_COUNT + half * QUERY_HALF;
            const uint32_t rowInRequest = row % rowsPerRequest_;
            const uint64_t freeReqBase = static_cast<uint64_t>(pool) * freeSlotCount_
                + rowInRequest * FREE_SLOT_PER_ROW + half * FREE_SLOT_HALF;
            const uint64_t freeHeadOffset = static_cast<uint64_t>(pool) * freeHeadStride_
                + (rowInRequest * 2U + half) * FREE_HEAD_SEG_STRIDE;
            int32_t freeListState = freeListStateGm_.GetValue(freeHeadOffset);
            auto queryTile = queries[q * QUERY_HALF];
            auto outTile = outputs[q * QUERY_HALF];
            auto mappedTailTile = histories[q * QUERY_HALF];
            auto outTileFloat = outTile.ReinterpretCast<float>();
            auto mappedTailTileFloat = mappedTailTile.ReinterpretCast<float>();
            auto historyMaskTile = historyMasks[q * QUERY_HALF];
            DataCopy(freeResidentSlotsTile, freeResidentSlotsGm_[freeReqBase], FREE_SLOT_HALF);
            Duplicate(missTile, static_cast<int32_t>(0), QUERY_HALF);
            SyncPipelines<HardEvent::MTE2_S>();
            SyncPipelines<HardEvent::V_S>();
            const int32_t originalFreeHead = freeListState;
            if (freeListState >= 0 && freeListState < static_cast<int32_t>(FREE_SLOT_HALF)) {
                // Compact candidate ranks on Vector first. At high hit rates,
                // Scalar visits only the missing ranks rather than every TopK.
                CreateVecIndex(helperTile, static_cast<int32_t>(0), QUERY_HALF);
                CompareScalar(maskTile, outTile, NOT_FOUND, CMPMODE::EQ, QUERY_HALF);
                PipeBarrier<PIPE_V>();
                uint64_t missCount = 0;
                GatherMaskParams gatherParams;
                gatherParams.repeatTimes = 1;
                gatherParams.src0BlockStride = 1;
                gatherParams.src0RepeatStride = 8;
                gatherParams.src1RepeatStride = 0;
                auto compactRanks = deltaTile.ReinterpretCast<float>();
                auto packedMask = maskTile.ReinterpretCast<uint32_t>();
                GatherMask(compactRanks, helperTileFloat, packedMask, true,
                           QUERY_HALF, gatherParams, missCount);
                SyncPipelines<HardEvent::V_S>();
                for (uint32_t m = 0; m < static_cast<uint32_t>(missCount); ++m) {
                    const uint32_t i = static_cast<uint32_t>(deltaTile.GetValue(m));
                    const int32_t indexId = mappedTailTile.GetValue(i);
                    if (indexId < 0 || static_cast<uint32_t>(indexId) >= INDEX_SIZE) { continue; }
                    const int32_t slot = freeResidentSlotsTile.GetValue(static_cast<uint32_t>(freeListState));
                    indexTileA.SetValue(static_cast<uint32_t>(slot), indexId);
                    if (planTokens_ != 0U) {
                        planBuf_.Get<int16_t>().SetValue(freeListState - originalFreeHead, static_cast<int16_t>(i));
                    }
                    ++freeListState;
                    missTile.SetValue(i, static_cast<int32_t>(1));
                    outTile.SetValue(i, slot);
                    if (freeListState >= static_cast<int32_t>(FREE_SLOT_HALF)) { break; }
                }
            }
            SyncPipelines<HardEvent::S_MTE3>();
            if (freeListState != originalFreeHead) {
                const int32_t minSlot = freeResidentSlotsTile.GetValue(static_cast<uint32_t>(originalFreeHead));
                const int32_t maxSlot = freeResidentSlotsTile.GetValue(static_cast<uint32_t>(freeListState - 1));
                WriteAllocatedSlots(slotReqBase, static_cast<uint32_t>(minSlot),
                                    static_cast<uint32_t>(maxSlot) + 1U,
                                    indexTileA, freeResidentSlotsTile);
                if (planTokens_ != 0U) {
                    const int32_t token = planRowsGm_.GetValue(row);
                    if (token >= 0 && static_cast<uint32_t>(token) < planTokens_) {
                        DataCopyExtParams copy{1U, static_cast<uint32_t>(freeListState - originalFreeHead) *
                            static_cast<uint32_t>(sizeof(int16_t)), 0U, 0U, 0U};
                        DataCopyPad(planMembershipGm_[static_cast<uint64_t>(token) * PLAN_STORAGE +
                            PLAN_MISS_RANKS + half * QUERY_HALF], planBuf_.Get<int16_t>(), copy);
                        DrainOutputs();
                    }
                }
            }
            SyncPipelines<HardEvent::S_V>();
            Adds(helperTile, queryTile, tailOffsets[q], QUERY_HALF);
            PipeBarrier<PIPE_V>();
            Select(mappedTailTileFloat, historyMaskTile, outTileFloat, helperTileFloat,
                   SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
            SyncPipelines<HardEvent::V_MTE3>();
            DataCopy(residentSlotsGm_[queryReqBase], outTile, QUERY_HALF);
            DataCopy(missMaskGm_[queryReqBase], missTile, QUERY_HALF);
            DataCopy(attentionSlotsGm_[queryReqBase], mappedTailTile, QUERY_HALF);
            if (planTokens_ != 0U) {
                WritePlan(firstRow + q, half, queryTile, mappedTailTile, missTile, freeListState - originalFreeHead,
                    prepareMode_ != 0U && originalFreeHead >= 0 && freeListState < static_cast<int32_t>(FREE_SLOT_HALF));
            }
            freeListStateGm_.SetValue(freeHeadOffset, freeListState);
        }
        DrainOutputs();
    }

    // Each expanded row maps to at most one compact query. The two halves
    // write disjoint plan ranges; only half zero initializes controls/layout.
    __aicore__ inline void InitializePlan(uint32_t row, uint32_t half, int32_t pool) {
        const int32_t token = planRowsGm_.GetValue(row);
        if (token < 0 || static_cast<uint32_t>(token) >= planTokens_) { return; }
        auto scratch = helperBuf_.Get<int32_t>();
        auto packed = planBuf_.Get<int16_t>();
        Duplicate(packed, static_cast<int16_t>(0), QUERY_HALF);
        Duplicate(scratch, NOT_FOUND, QUERY_HALF);
        SyncPipelines<HardEvent::V_MTE3>();
        const uint64_t base = static_cast<uint64_t>(token) * PLAN_STORAGE;
        DataCopy(planMembershipGm_[base + PLAN_BEGIN + half * QUERY_HALF], packed, QUERY_HALF);
        DataCopy(planIndicesGm_[static_cast<uint64_t>(token) * QUERY_COUNT + half * QUERY_HALF], scratch, QUERY_HALF);
        DrainOutputs();
        packed.SetValue(0, 0);
        packed.SetValue(1, PLAN_MISS_READY);
        packed.SetValue(2, PLAN_COMPACT_READY);
        SyncPipelines<HardEvent::S_MTE3>();
        DataCopy(planMembershipGm_[base + PLAN_MISS_DESCRIPTOR + half * 16U], packed, 16U);
        DrainOutputs();
        if (half != 0U) { return; }
        Duplicate(packed, static_cast<int16_t>(0), QUERY_HALF);
        SyncPipelines<HardEvent::V_MTE3>();
        for (uint32_t offset = 0; offset < PLAN_MISS_DESCRIPTOR; offset += QUERY_HALF) {
            // Each half owns its miss list. Half zero must not clear a list
            // that half one may already have emitted for this query.
            if (offset >= PLAN_MISS_RANKS && offset < PLAN_MISS_RANKS + QUERY_COUNT) { continue; }
            const uint32_t count = offset + QUERY_HALF <= PLAN_MISS_DESCRIPTOR ? QUERY_HALF : PLAN_MISS_DESCRIPTOR - offset;
            DataCopyExtParams params{1U, count * static_cast<uint32_t>(sizeof(int16_t)), 0U, 0U, 0U};
            DataCopyPad(planMembershipGm_[base + offset], packed, params);
        }
        DrainOutputs();
        packed.SetValue(0, PLAN_READY);
        packed.SetValue(1, PLAN_EXTERNAL);
        packed.SetValue(2, QUERY_COUNT);
        packed.SetValue(3, PLAN_BEGIN);
        packed.SetValue(4, pool >= 0 ? pool : 0);
        packed.SetValue(5, PLAN_DIRECT);
        packed.SetValue(6, cacheStride_);
        // The same explicit current-row descriptor is consumed by C8/C16 SFA.
        // Non-prepare callers and padding never enable Host writes.
        const int32_t position = sequenceTailBlockStartsGm_.GetValue(row) + row % rowsPerRequest_;
        const bool writeHost = prepareMode_ != 0U && writeHost_ != 0U &&
            pool >= 0 && static_cast<uint32_t>(pool) < poolCapacity_ && position >= 0;
        packed.SetValue(11, static_cast<int16_t>(static_cast<uint32_t>(position) & 0xffffU));
        packed.SetValue(12, static_cast<int16_t>(static_cast<uint32_t>(position) >> 16U));
        packed.SetValue(13, static_cast<int16_t>(writeHost));
        packed.SetValue(14, static_cast<int16_t>(slotCount_ + row % rowsPerRequest_));
        packed.SetValue(15, CURRENT_KV_DESCRIPTOR_MARKER);
        SyncPipelines<HardEvent::S_MTE3>();
        DataCopy(planMembershipGm_[base + PLAN_CONTROL], packed, 16U);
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

    __aicore__ inline void WritePlan(uint32_t row, uint32_t half,
        LocalTensor<int32_t>& query, LocalTensor<int32_t>& slots, LocalTensor<int32_t>& misses,
        int32_t missCount = 0, bool safe = false) {
        const int32_t token = planRowsGm_.GetValue(row);
        if (token < 0 || static_cast<uint32_t>(token) >= planTokens_) { return; }
        auto encoded = helperBuf_.Get<int32_t>();
        auto negative = deltaBuf_.Get<int32_t>();
        auto mask = maskBuf_.Get<uint8_t>();
        auto packed = planBuf_.Get<int16_t>();
        Adds(encoded, slots, static_cast<int32_t>(1), QUERY_HALF);
        PipeBarrier<PIPE_V>();
        Muls(negative, encoded, static_cast<int32_t>(-1), QUERY_HALF);
        CompareScalar(mask, misses, static_cast<int32_t>(0), CMPMODE::EQ, QUERY_HALF);
        PipeBarrier<PIPE_V>();
        auto ef = encoded.ReinterpretCast<float>();
        auto nf = negative.ReinterpretCast<float>();
        Select(ef, mask, ef, nf, SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
        CompareScalar(mask, query, NOT_FOUND, CMPMODE::EQ, QUERY_HALF);
        Duplicate(negative, static_cast<int32_t>(0), QUERY_HALF);
        PipeBarrier<PIPE_V>();
        Select(ef, mask, nf, ef, SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
        PipeBarrier<PIPE_V>();
        Cast(packed, encoded, RoundMode::CAST_NONE, QUERY_HALF);
        Duplicate(negative, NOT_FOUND, QUERY_HALF);
        PipeBarrier<PIPE_V>();
        auto sf = slots.ReinterpretCast<float>();
        Select(ef, mask, nf, sf, SELMODE::VSEL_TENSOR_TENSOR_MODE, QUERY_HALF);
        SyncPipelines<HardEvent::V_MTE3>();
        DataCopy(planMembershipGm_[static_cast<uint64_t>(token) * PLAN_STORAGE + PLAN_BEGIN + half * QUERY_HALF], packed, QUERY_HALF);
        DataCopy(planIndicesGm_[static_cast<uint64_t>(token) * QUERY_COUNT + half * QUERY_HALF], encoded, QUERY_HALF);
        DrainOutputs();
        // Prepared queries are range checked. With free capacity remaining,
        // every valid historical miss was allocated; tails already have slots.
        packed.SetValue(0, static_cast<int16_t>(missCount));
        packed.SetValue(1, safe ? PLAN_MISS_READY : 0);
        packed.SetValue(2, PLAN_COMPACT_READY);
        SyncPipelines<HardEvent::S_MTE3>();
        DataCopy(planMembershipGm_[static_cast<uint64_t>(token) * PLAN_STORAGE +
                    PLAN_MISS_DESCRIPTOR + half * 16U], packed, 16U);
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
        DataCopy(missMaskGm_[queryReqBase], missTile, QUERY_HALF);
        DataCopy(attentionSlotsGm_[queryReqBase],
                 attentionSlotTile,
                 QUERY_HALF);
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
        DataCopy(missMaskGm_[queryReqBase], missTile, QUERY_HALF);
        DataCopy(attentionSlotsGm_[queryReqBase], queryTile, QUERY_HALF);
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

    GlobalTensor<int32_t> planRowsGm_, planIndicesGm_, planTableGm_, planLengthsGm_, planStatusGm_;
    GlobalTensor<int16_t> planMembershipGm_;
    TBuf<TPosition::VECOUT> planBuf_;
    uint32_t planTokens_, cacheStride_;
    uint32_t prepareMode_ = 0U, tableColumns_ = 0U, idWordStride_ = 1U, writeHost_ = 0U;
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
    uint32_t numRequests_, poolCapacity_;
    uint32_t rowsPerRequest_, rowsPerGroup_, slotCount_, freeSlotCount_, freeHeadStride_;
    uint32_t metadataStride_;
    TBuf<TPosition::VECIN> metadataBuf_;
};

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
    TPipe pipe;
    KernelDsaLookup op;
    op.Init(tokenPositionToResidentSlot, residentSlotToTokenPosition, freeResidentSlots, freeListState, requestPoolIndices,
            topkTokenPositions, requestModes, sequenceTailBlockStarts, residentTailBlockStarts,
            residentSlots, missMask, attentionSlots,
            planRows, planMembership, planIndices, planTable, planLengths, planStatus,
            tilingData.planTokens, tilingData.cacheStride,
            tilingData.numRequests, tilingData.poolCapacity,
            tilingData.rowsPerRequest, tilingData.rowsPerGroup, tilingData.slotCount,
            tilingData.freeSlotCount, tilingData.freeHeadStride, &pipe);
    op.InitPreparation(rawTopk, rawIds, rawLengths, rawCumulative, rawTable, prepared,
                       tilingData.prepareMode, tilingData.tableColumns, tilingData.idWordStride, tilingData.writeHost);
#if (__CCE_AICORE__ == 310)
    op.PrepareOnly();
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
        tilingData.numRequests, tilingData.poolCapacity,
        tilingData.rowsPerRequest, tilingData.slotCount,
        tilingData.freeSlotCount, tilingData.freeHeadStride,
        tilingData.planTokens, tilingData.cacheStride,
        tilingData.prepareMode != 0U ? tilingData.writeHost : 0U,
        GetBlockIdx(), GetBlockNum());
    Barrier();
    GlobalTensor<int32_t> headGm;
    headGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(freeListState),
                           static_cast<uint64_t>(tilingData.poolCapacity) * tilingData.freeHeadStride);
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE,
                             DcciDst::CACHELINE_OUT>(headGm);
    DataSyncBarrier<MemDsbT::ALL>();
#else
    op.Process();
#endif
}
