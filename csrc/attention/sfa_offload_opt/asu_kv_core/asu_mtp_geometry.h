#ifndef ASU_KV_CORE_MTP_GEOMETRY_H
#define ASU_KV_CORE_MTP_GEOMETRY_H

#ifndef ASU_MTP_LEVEL

// The framework expands MTP queries into independent token rows before dispatch.
// Each row has TOPK entries, so the standalone request-concatenation factor is 1.
// Runtime membership carries the actual shared-pool stride and pool id.
// This does not disable speculative decoding (the engine may still use MTP3).
#define ASU_MTP_LEVEL 0
#endif

namespace asu_kv_core {

constexpr unsigned MTP_LEVEL  = static_cast<unsigned>(ASU_MTP_LEVEL);
constexpr unsigned MTP_FACTOR = MTP_LEVEL + 1u;

constexpr unsigned TOPK            = 2048u;

constexpr unsigned REQ_QUERY_WIDTH = MTP_FACTOR * TOPK;

constexpr unsigned FREE_SLOT_COUNT = MTP_FACTOR * TOPK;

constexpr unsigned SLOT_COUNT      = 8192u + MTP_FACTOR * TOPK;

static_assert(SLOT_COUNT % 32u == 0u && FREE_SLOT_COUNT % 32u == 0u,
              "SLOT/FREE must be 32-aligned (partSlot = SLOT/pc must keep 32B for DataCopy)");

constexpr unsigned BLOCK_SIZE      = 128u;
constexpr unsigned TBL_W           = SLOT_COUNT / BLOCK_SIZE;

constexpr unsigned MAX_PART_QUERY = REQ_QUERY_WIDTH / 2u;
constexpr unsigned MAX_PART_SLOT  = SLOT_COUNT / 2u;
constexpr unsigned MAX_PART_FREE  = FREE_SLOT_COUNT / 2u;

constexpr unsigned VEC_COUNT        = 1024u;
constexpr unsigned INDEX_SIZE       = 128u * 1024u;
constexpr unsigned INDEX_TILE_LEN   = 16u * 1024u;
constexpr unsigned INDEX_TILE_COUNT = INDEX_SIZE / INDEX_TILE_LEN;
constexpr unsigned INTERLEAVE_SIZE  = 64u;
constexpr unsigned FREE_HEAD_PART_STRIDE = 16u;

}

#endif
