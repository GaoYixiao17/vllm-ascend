/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */
#ifndef DSA_LOOKUP_TORCH_ADPT_H
#define DSA_LOOKUP_TORCH_ADPT_H

#include <tuple>

namespace vllm_ascend {

using DsaLookupPlanResult = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                       at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

DsaLookupPlanResult dsa_lookup_plan_impl(
    at::Tensor& token_position_to_resident_slot,
    at::Tensor& resident_slot_to_token_position,
    at::Tensor& free_resident_slots,
    at::Tensor& free_list_state,
    const at::Tensor& request_pool_indices,
    const at::Tensor& topk_token_positions,
    const at::Tensor& request_modes,
    const at::Tensor& sequence_tail_block_starts,
    const at::Tensor& resident_tail_block_starts,
    int64_t num_requests,
    int64_t mtp,
    const at::Tensor& plan_rows, int64_t plan_tokens, int64_t cache_stride,
    const std::vector<at::Tensor>& raw, int64_t prepare_mode, at::Tensor& prepared,
    bool write_host = false, int64_t lookup_phase = 0)
{
    TORCH_CHECK(token_position_to_resident_slot.scalar_type() == at::kInt,
                "token_position_to_resident_slot must be int32");
    TORCH_CHECK(resident_slot_to_token_position.scalar_type() == at::kInt,
                "resident_slot_to_token_position must be int32");
    TORCH_CHECK(free_resident_slots.scalar_type() == at::kInt,
                "free_resident_slots must be int32");
    TORCH_CHECK(free_list_state.scalar_type() == at::kInt,
                "free_list_state must be int32");
    TORCH_CHECK(request_pool_indices.scalar_type() == at::kInt,
                "request_pool_indices must be int32");
    TORCH_CHECK(topk_token_positions.scalar_type() == at::kInt,
                "topk_token_positions must be int32");
    TORCH_CHECK(request_modes.scalar_type() == at::kInt,
                "request_modes must be int32");
    TORCH_CHECK(sequence_tail_block_starts.scalar_type() == at::kInt,
                "sequence_tail_block_starts must be int32");
    TORCH_CHECK(resident_tail_block_starts.scalar_type() == at::kInt,
                "resident_tail_block_starts must be int32");
    TORCH_CHECK(num_requests > 0, "num_requests must be greater than 0");
    TORCH_CHECK(mtp >= 0, "mtp must be non-negative");

    TORCH_CHECK(mtp <= 3, "mtp must be in [0, 3]");
    TORCH_CHECK(lookup_phase >= 0 && lookup_phase <= 2,
                "lookup_phase must be NORMAL(0), PREDICT(1), or RECONCILE(2)");
    TORCH_CHECK(plan_tokens >= 0 && plan_tokens <= num_requests, "invalid plan token count");
    TORCH_CHECK(plan_rows.scalar_type() == at::kInt && plan_rows.dim() == 1 &&
                plan_rows.numel() == num_requests && plan_rows.is_contiguous() &&
                plan_rows.device() == topk_token_positions.device(), "invalid plan row mapping");
    TORCH_CHECK(cache_stride >= 0 && (plan_tokens == 0 ||
                (cache_stride >= 8192 + (mtp + 1) * 2049 &&
                 cache_stride < 32768 && cache_stride % 128 == 0)), "invalid plan cache stride");
    const auto options = topk_token_positions.options();
    // Compact SFA keeps two half descriptors, signed slots and 16 controls.
    // Bit 2 selects this layout; low bits retain prepare/invalidate semantics.
    const bool compact = (prepare_mode & 4) != 0;
    const int64_t legacy_tokens = compact ? 0 : plan_tokens;
    auto membership = at::empty({plan_tokens, compact ? 2096 : 16400}, options.dtype(at::kShort));
    auto indices = at::empty({(prepare_mode & 64) != 0 ? plan_tokens : legacy_tokens, 2048}, options);
    auto table = at::empty({legacy_tokens, cache_stride / 128}, options);
    auto lengths = at::empty({legacy_tokens}, options);
    auto status = at::empty({legacy_tokens, 2064}, options);
    at::Tensor resident_slots = at::empty_like(topk_token_positions);
    at::Tensor miss_mask = at::empty({compact ? 0 : num_requests, 2048}, options);
    at::Tensor attention_slots = at::empty({compact ? 0 : num_requests, 2048}, options);
    const int64_t packed_prepare_mode = prepare_mode | (lookup_phase << 3);
    EXEC_NPU_CMD(aclnnDsaLookup,
                 token_position_to_resident_slot,
                 resident_slot_to_token_position,
                 free_resident_slots,
                 free_list_state,
                 request_pool_indices,
                 topk_token_positions,
                 request_modes,
                 sequence_tail_block_starts,
                 resident_tail_block_starts,
                 plan_rows,
                 raw[0], raw[1], raw[2], raw[3], raw[4],
                 num_requests,
                 mtp,
                 plan_tokens,
                 cache_stride,
                 packed_prepare_mode,
                 write_host,
                 resident_slots,
                 miss_mask,
                 attention_slots, membership, indices, table, lengths, status, prepared);
    return {resident_slots, miss_mask, attention_slots, membership, indices, table, lengths, status};
}

DsaLookupPlanResult dsa_lookup_plan(
    at::Tensor& token_position_to_resident_slot,
    at::Tensor& resident_slot_to_token_position,
    at::Tensor& free_resident_slots,
    at::Tensor& free_list_state,
    const at::Tensor& request_pool_indices,
    const at::Tensor& topk_token_positions,
    const at::Tensor& request_modes,
    const at::Tensor& sequence_tail_block_starts,
    const at::Tensor& resident_tail_block_starts,
    int64_t num_requests,
    int64_t mtp,
    const at::Tensor& plan_rows, int64_t plan_tokens, int64_t cache_stride)
{
    auto prepared = at::empty({0}, topk_token_positions.options());
    std::vector<at::Tensor> raw = {topk_token_positions, request_pool_indices,
        request_modes, sequence_tail_block_starts, topk_token_positions};
    return dsa_lookup_plan_impl(token_position_to_resident_slot, resident_slot_to_token_position,
        free_resident_slots, free_list_state, request_pool_indices, topk_token_positions,
        request_modes, sequence_tail_block_starts, resident_tail_block_starts,
        num_requests, mtp, plan_rows, plan_tokens, cache_stride, raw, 0, prepared);
}

// compact=true returns (history_slots, signed_slot_plan, prepared_metadata).
// The plan has 32 half-descriptor words, 2048 signed(slot+1) words and 16
// controls. Positive routes are hits/tail; negative routes require Host fill;
// zero routes use the range-checked logical TopK to distinguish padding/fallback.
// Maintain consumes history_slots; it never mutates this payload route.
std::vector<at::Tensor> dsa_lookup_prepare_plan(
    at::Tensor& index, at::Tensor& reverse, at::Tensor& free_slots, at::Tensor& free_head,
    const at::Tensor& topk, const at::Tensor& ids, const at::Tensor& lengths,
    const at::Tensor& cumulative, const at::Tensor& table,
    int64_t mtp, int64_t cache_stride, bool invalidate, bool write_host,
    bool compact, int64_t lookup_phase, bool emit_misses)
{
    TORCH_CHECK(!emit_misses || (compact && lookup_phase == 0), "miss export requires compact NORMAL Lookup");
    TORCH_CHECK(mtp >= 0 && mtp <= 3, "mtp must be in [0, 3]");
    TORCH_CHECK(lookup_phase >= 0 && lookup_phase <= 2,
                "lookup_phase must be NORMAL(0), PREDICT(1), or RECONCILE(2)");
    TORCH_CHECK(topk.dim() == 2 && topk.size(1) == 2048, "raw TopK must be [tokens, 2048]");
    TORCH_CHECK(cumulative.dim() == 1 && cumulative.numel() > 0, "invalid cumulative lengths");
    const int64_t requests = cumulative.numel(), rows = requests * (mtp + 1), tokens = topk.size(0);
    TORCH_CHECK(tokens > 0 && tokens <= rows, "invalid raw token count");
    TORCH_CHECK(ids.dim() == 1 && lengths.dim() == 1 && ids.numel() == requests &&
                lengths.numel() == requests && table.dim() == 2 && table.size(0) == requests &&
                table.size(1) > 0 && table.size(1) <= 131072, "invalid raw request metadata");
    TORCH_CHECK(ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong,
                "request IDs must be int32 or int64");
    std::vector<at::Tensor> raw = {topk, ids.scalar_type() == at::kLong ? ids.view(at::kInt) : ids,
        lengths, cumulative, table};
    for (const auto& t : raw) {
        TORCH_CHECK(t.scalar_type() == at::kInt && t.is_contiguous() && t.device() == topk.device(),
                    "raw lookup inputs must be contiguous int32 tensors on the same device");
    }
    const auto options = topk.options();
    auto expanded = at::empty({rows, 2048}, options);
    auto metadata = at::empty({rows}, options);
    TORCH_CHECK(lookup_phase == 0 || compact, "Prediction phases require a compact plan");
    const int64_t base_size = rows * (2048 + 6) + tokens * (2048 + 7 + table.size(1));
    auto prepared = at::empty({lookup_phase == 2 ? (base_size + 7) / 8 * 8 + tokens * 1048 : base_size}, options);
    auto result = dsa_lookup_plan_impl(index, reverse, free_slots, free_head,
        metadata, expanded, metadata, metadata, metadata, rows, mtp,
        metadata, tokens, cache_stride, raw, (invalidate ? 2 : 1) | (compact ? 4 : 0) | (emit_misses ? 64 : 0),
        prepared, write_host, lookup_phase);
    if (emit_misses) {
        return {std::get<0>(result), std::get<3>(result), prepared, std::get<4>(result)};
    }
    if (compact) {
        return {std::get<0>(result), std::get<3>(result), prepared};
    }
    return {std::get<0>(result), std::get<1>(result), std::get<2>(result), std::get<3>(result),
        std::get<4>(result), std::get<5>(result), std::get<6>(result), std::get<7>(result), prepared};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> dsa_lookup(
    at::Tensor& token_position_to_resident_slot,
    at::Tensor& resident_slot_to_token_position,
    at::Tensor& free_resident_slots,
    at::Tensor& free_list_state,
    const at::Tensor& request_pool_indices,
    const at::Tensor& topk_token_positions,
    const at::Tensor& request_modes,
    const at::Tensor& sequence_tail_block_starts,
    const at::Tensor& resident_tail_block_starts,
    int64_t num_requests,
    int64_t mtp)
{
    auto result = dsa_lookup_plan(token_position_to_resident_slot,
        resident_slot_to_token_position, free_resident_slots, free_list_state,
        request_pool_indices, topk_token_positions, request_modes,
        sequence_tail_block_starts, resident_tail_block_starts, num_requests, mtp,
        request_pool_indices, 0, 0);
    return {std::get<0>(result), std::get<1>(result), std::get<2>(result)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor,
           at::Tensor, at::Tensor, at::Tensor>
dsa_lookup_functional(
    const at::Tensor& token_position_to_resident_slot,
    const at::Tensor& resident_slot_to_token_position,
    const at::Tensor& free_resident_slots,
    const at::Tensor& free_list_state,
    const at::Tensor& request_pool_indices,
    const at::Tensor& topk_token_positions,
    const at::Tensor& request_modes,
    const at::Tensor& sequence_tail_block_starts,
    const at::Tensor& resident_tail_block_starts,
    int64_t num_requests,
    int64_t mtp)
{
    at::Tensor token_position_to_resident_slot_out =
        token_position_to_resident_slot.clone();
    at::Tensor resident_slot_to_token_position_out =
        resident_slot_to_token_position.clone();
    at::Tensor free_resident_slots_out = free_resident_slots.clone();
    at::Tensor free_list_state_out = free_list_state.clone();
    auto [resident_slots, miss_mask, attention_slots] = dsa_lookup(
        token_position_to_resident_slot_out,
        resident_slot_to_token_position_out,
        free_resident_slots_out,
        free_list_state_out,
        request_pool_indices,
        topk_token_positions,
        request_modes,
        sequence_tail_block_starts,
        resident_tail_block_starts,
        num_requests,
        mtp);
    return {token_position_to_resident_slot_out,
            resident_slot_to_token_position_out,
            free_resident_slots_out,
            free_list_state_out,
            resident_slots,
            miss_mask,
            attention_slots};
}

}  // namespace vllm_ascend

#endif  // DSA_LOOKUP_TORCH_ADPT_H
