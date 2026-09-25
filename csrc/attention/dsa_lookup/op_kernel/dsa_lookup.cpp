#include "kernel_operator.h"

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
                                uint32_t numRequests,
                                uint32_t poolCapacity,
                                uint32_t rowsPerRequest,
                                uint32_t rowsPerGroup,
                                uint32_t slotCount,
                                uint32_t freeSlotCount,
                                uint32_t freeHeadStride,
                                TPipe* pipe)
    {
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

    __aicore__ inline void Process()
    {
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
            freeListStateGm_.SetValue(freeHeadOffset, freeListState);
        }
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
    GM_ADDR sequenceTailBlockStarts, GM_ADDR residentTailBlockStarts,
    GM_ADDR residentSlots, GM_ADDR missMask, GM_ADDR attentionSlots,
    GM_ADDR tokenPositionToResidentSlotRef, GM_ADDR residentSlotToTokenPositionRef,
    GM_ADDR freeResidentSlotsRef, GM_ADDR freeListStateRef,
    GM_ADDR workspace, GM_ADDR tiling)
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
            tilingData.numRequests, tilingData.poolCapacity,
            tilingData.rowsPerRequest, tilingData.rowsPerGroup, tilingData.slotCount,
            tilingData.freeSlotCount, tilingData.freeHeadStride, &pipe);
    op.Process();
}
