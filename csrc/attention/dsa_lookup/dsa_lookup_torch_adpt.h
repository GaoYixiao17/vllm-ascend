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

    at::Tensor resident_slots = at::empty_like(topk_token_positions);
    at::Tensor miss_mask = at::empty_like(topk_token_positions);
    at::Tensor attention_slots = at::empty_like(topk_token_positions);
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
                 num_requests,
                 mtp,
                 resident_slots,
                 miss_mask,
                 attention_slots);
    return std::make_tuple(resident_slots, miss_mask, attention_slots);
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
