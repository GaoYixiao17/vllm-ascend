/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */
#ifndef DSA_MAINTAIN_TORCH_ADPT_H
#define DSA_MAINTAIN_TORCH_ADPT_H

#include <tuple>

namespace vllm_ascend {

// request_modes: 2 preserves every current resident slot; 3 permits metadata
// eviction from current slots only when a physical half cannot meet its 4K
// resident budget otherwise. Mode 3 requires an immutable attention plan and
// a stream join before any subsequent lookup, pool reset or payload reuse.
// All active rows of a pool must use the same protection mode.

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
dsa_maintain(at::Tensor& token_position_to_resident_slot,
             at::Tensor& resident_slot_to_token_position,
             at::Tensor& free_resident_slots,
             at::Tensor& free_list_state,
             const at::Tensor& request_pool_indices,
             const at::Tensor& resident_slots,
             const at::Tensor& request_modes,
             int64_t num_requests,
             int64_t eviction_seed,
             int64_t mtp,
             bool update_only = false)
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
    TORCH_CHECK(resident_slots.scalar_type() == at::kInt,
                "resident_slots must be int32");
    TORCH_CHECK(request_modes.scalar_type() == at::kInt,
                "request_modes must be int32");
    TORCH_CHECK(num_requests > 0, "num_requests must be greater than 0");
    TORCH_CHECK(mtp >= 0, "mtp must be non-negative");

    // EXEC_NPU_CMD 的 ConvertTypes 取非 const 引用，实参必须是左值。
    int64_t update_only_flag = update_only ? 1 : 0;
    EXEC_NPU_CMD(aclnnDsaMaintain,
                 token_position_to_resident_slot,
                 resident_slot_to_token_position,
                 free_resident_slots,
                 free_list_state,
                 request_pool_indices,
                 resident_slots,
                 request_modes,
                 num_requests,
                 eviction_seed,
                 mtp,
                 update_only_flag,
                 token_position_to_resident_slot,
                 resident_slot_to_token_position,
                 free_resident_slots,
                 free_list_state);
    return {token_position_to_resident_slot,
            resident_slot_to_token_position,
            free_resident_slots,
            free_list_state};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
dsa_maintain_functional(
    const at::Tensor& token_position_to_resident_slot,
    const at::Tensor& resident_slot_to_token_position,
    const at::Tensor& free_resident_slots,
    const at::Tensor& free_list_state,
    const at::Tensor& request_pool_indices,
    const at::Tensor& resident_slots,
    const at::Tensor& request_modes,
    int64_t num_requests,
    int64_t eviction_seed,
    int64_t mtp,
    bool update_only = false)
{
    at::Tensor token_position_to_resident_slot_out =
        token_position_to_resident_slot.clone();
    at::Tensor resident_slot_to_token_position_out =
        resident_slot_to_token_position.clone();
    at::Tensor free_resident_slots_out = free_resident_slots.clone();
    at::Tensor free_list_state_out = free_list_state.clone();
    return dsa_maintain(
        token_position_to_resident_slot_out,
        resident_slot_to_token_position_out,
        free_resident_slots_out,
        free_list_state_out,
        request_pool_indices,
        resident_slots,
        request_modes,
        num_requests,
        eviction_seed,
        mtp,
        update_only);
}

}  // namespace vllm_ascend

#endif  // DSA_MAINTAIN_TORCH_ADPT_H
