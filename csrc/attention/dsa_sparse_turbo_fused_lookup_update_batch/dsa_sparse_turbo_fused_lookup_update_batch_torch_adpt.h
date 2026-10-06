/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#ifndef DSA_SPARSE_LOOKUP_UPDATE_TURBO_FUSED_TORCH_ADPT_H
#define DSA_SPARSE_LOOKUP_UPDATE_TURBO_FUSED_TORCH_ADPT_H

namespace vllm_ascend {

inline std::tuple<at::Tensor, at::Tensor>
dsa_sparse_turbo_fused_lookup_update_batch(
    at::Tensor& index,
    at::Tensor& slot_to_index,
    at::Tensor& free_slots,
    at::Tensor& free_head,
    const at::Tensor& request_rows,
    const at::Tensor& query_start_loc,
    const at::Tensor& query_index,
    const at::Tensor& query_positions,
    const at::Tensor& verify_starts,
    const at::Tensor& tail_starts,
    int64_t req_num,
    int64_t block_size,
    int64_t is_mtp)
{
    constexpr int64_t kSlotCount = 10 * 1024;
    constexpr int64_t kFreeSlotCount = 2 * 1024;
    constexpr int64_t kQueryWidth = 2 * 1024;
    constexpr int64_t kFreeHeadStride = 16;

    TORCH_CHECK(index.scalar_type() == at::kInt,
                "index must be int32");
    TORCH_CHECK(slot_to_index.scalar_type() == at::kInt,
                "slot_to_index must be int32");
    TORCH_CHECK(free_slots.scalar_type() == at::kInt,
                "free_slots must be int32");
    TORCH_CHECK(free_head.scalar_type() == at::kInt,
                "free_head must be int32");
    TORCH_CHECK(request_rows.scalar_type() == at::kInt,
                "request_rows must be int32");
    TORCH_CHECK(query_start_loc.scalar_type() == at::kInt,
                "query_start_loc must be int32");
    TORCH_CHECK(query_index.scalar_type() == at::kInt,
                "query_index must be int32");
    TORCH_CHECK(query_positions.scalar_type() == at::kInt,
                "query_positions must be int32");
    TORCH_CHECK(verify_starts.scalar_type() == at::kInt,
                "verify_starts must be int32");
    TORCH_CHECK(tail_starts.scalar_type() == at::kInt,
                "tail_starts must be int32");
    TORCH_CHECK(req_num > 0, "req_num must be greater than 0");
    TORCH_CHECK(block_size > 0, "block_size must be greater than 0");
    TORCH_CHECK(is_mtp == 0 || is_mtp == 1,
                "is_mtp must be 0 or 1");
    TORCH_CHECK(index.dim() == 2 &&
                    index.size(1) >= kSlotCount,
                "index must have shape [P, >=10240]");
    const int64_t pool_capacity = index.size(0);
    TORCH_CHECK(req_num <= pool_capacity,
                "req_num must not exceed pool capacity");
    TORCH_CHECK(slot_to_index.dim() == 2 &&
                    slot_to_index.size(0) == pool_capacity &&
                    slot_to_index.size(1) == kSlotCount,
                "slot_to_index must have shape [P, 10240]");
    TORCH_CHECK(free_slots.dim() == 2 &&
                    free_slots.size(0) == pool_capacity &&
                    free_slots.size(1) == kFreeSlotCount,
                "free_slots must have shape [P, 2048]");
    TORCH_CHECK(free_head.dim() == 2 &&
                    free_head.size(0) == pool_capacity &&
                    free_head.size(1) == kFreeHeadStride,
                "free_head must have shape [P, 16]");
    TORCH_CHECK(request_rows.dim() == 1 &&
                    request_rows.size(0) == req_num,
                "request_rows must have shape [req_num]");
    TORCH_CHECK(query_start_loc.dim() == 1 &&
                    query_start_loc.size(0) == req_num + 1,
                "query_start_loc must have shape [req_num + 1]");
    TORCH_CHECK(query_index.dim() == 2 &&
                    query_index.size(0) >= req_num &&
                    query_index.size(1) == kQueryWidth,
                "query_index must have shape [T, 2048] with T >= req_num");
    TORCH_CHECK(query_positions.dim() == 1 &&
                    query_positions.size(0) == query_index.size(0),
                "query_positions must have shape [T]");
    TORCH_CHECK(verify_starts.dim() == 1 &&
                    verify_starts.size(0) == req_num,
                "verify_starts must have shape [req_num]");
    TORCH_CHECK(tail_starts.dim() == 1 &&
                    tail_starts.size(0) == req_num,
                "tail_starts must have shape [req_num]");
    TORCH_CHECK(index.is_contiguous() &&
                    slot_to_index.is_contiguous() &&
                    free_slots.is_contiguous() &&
                    free_head.is_contiguous() &&
                    request_rows.is_contiguous() &&
                    query_start_loc.is_contiguous() &&
                    query_index.is_contiguous() &&
                    query_positions.is_contiguous() &&
                    verify_starts.is_contiguous() &&
                    tail_starts.is_contiguous(),
                "all dsa_sparse_turbo_fused_lookup_update_batch tensors must be contiguous");
    const auto device = index.device();
    TORCH_CHECK(slot_to_index.device() == device &&
                    free_slots.device() == device &&
                    free_head.device() == device &&
                    request_rows.device() == device &&
                    query_start_loc.device() == device &&
                    query_index.device() == device &&
                    query_positions.device() == device &&
                    verify_starts.device() == device &&
                    tail_starts.device() == device,
                "all dsa_sparse_turbo_fused_lookup_update_batch tensors must be on one device");

    at::Tensor mapped_indices = at::empty_like(query_index);
    at::Tensor miss_mask = at::empty_like(query_index);
    at::Tensor membership = at::empty({1, 1, 16}, index.options().dtype(at::kShort));
    at::Tensor attention_topk = at::empty({1, 1}, index.options());
    at::Tensor query_table = at::empty({1, 1}, index.options());
    at::Tensor query_info = at::empty({8, 1}, index.options());
    at::Tensor query_host_table = at::empty({1, 1}, index.options());
    at::Tensor query_count = at::empty({1}, index.options());
    bool prepare_plan = false;
    EXEC_NPU_CMD(
        aclnnDsaSparseTurboFusedLookupUpdateBatch,
        index,
        slot_to_index,
        free_slots,
        free_head,
        request_rows,
        query_start_loc,
        query_index,
        query_positions,
        verify_starts,
        tail_starts,
        req_num,
        block_size,
        is_mtp,
        prepare_plan,
        prepare_plan,
        mapped_indices,
        miss_mask, membership, attention_topk, query_table, query_info, query_host_table, query_count);
    return std::make_tuple(mapped_indices, miss_mask);
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                  at::Tensor, at::Tensor, at::Tensor, at::Tensor>
dsa_sparse_turbo_fused_lookup_update_prepare_plan(
    at::Tensor& index, at::Tensor& slot_to_index, at::Tensor& free_slots, at::Tensor& free_head,
    const at::Tensor& request_ids, const at::Tensor& cumulative, const at::Tensor& topk,
    const at::Tensor& sequence_lengths, const at::Tensor& token_to_req,
    const at::Tensor& host_block_table, int64_t block_size, int64_t is_mtp, bool write_host)
{
    TORCH_CHECK(index.dim() == 2 && index.scalar_type() == at::kInt && index.size(1) >= 10240,
                "index must be [pool, capacity>=10240] int32");
    const int64_t pools = index.size(0), requests = request_ids.numel();
    TORCH_CHECK(requests > 0 && requests <= pools && request_ids.dim() == 1,
                "request IDs must be a nonempty vector within pool capacity");
    TORCH_CHECK(topk.dim() == 2 && topk.size(0) >= requests && topk.size(1) == 2048 &&
                topk.scalar_type() == at::kInt, "TopK must be [query, 2048] int32");
    const int64_t rows = topk.size(0);
    TORCH_CHECK(block_size > 0 && block_size <= 1024 && (is_mtp == 0 || is_mtp == 1),
                "block size or MTP mode is invalid");
    const int64_t pages = (8192 + block_size - 1) / block_size + (2048 + block_size - 1) / block_size + 3;
    TORCH_CHECK(pages * block_size < 32768, "hot-cache stride must fit int16 membership");
    TORCH_CHECK(slot_to_index.sizes() == at::IntArrayRef({pools, 10240}) &&
                free_slots.sizes() == at::IntArrayRef({pools, 2048}) &&
                free_head.sizes() == at::IntArrayRef({pools, 16}), "lookup state shapes do not match");
    for (const auto* state : {&slot_to_index, &free_slots, &free_head})
        TORCH_CHECK(state->scalar_type() == at::kInt, "lookup states must be int32");
    TORCH_CHECK(cumulative.dim() == 1 && cumulative.numel() == requests &&
                sequence_lengths.dim() == 1 && sequence_lengths.numel() == requests &&
                token_to_req.dim() == 1 && token_to_req.numel() == rows,
                "request and query metadata shapes do not match");
    for (const auto* metadata : {&request_ids, &cumulative, &sequence_lengths, &token_to_req})
        TORCH_CHECK(metadata->scalar_type() == at::kInt || metadata->scalar_type() == at::kLong,
                    "request and query metadata must be int32 or int64");
    TORCH_CHECK(host_block_table.dim() == 2 && host_block_table.size(0) == requests &&
                host_block_table.size(1) > 0 && host_block_table.scalar_type() == at::kInt,
                "Host block table must be [request, pages] int32");
    for (const at::Tensor* tensor : {static_cast<const at::Tensor*>(&index), static_cast<const at::Tensor*>(&slot_to_index),
                              static_cast<const at::Tensor*>(&free_slots), static_cast<const at::Tensor*>(&free_head), &request_ids,
                              &cumulative, &topk, &sequence_lengths, &token_to_req, &host_block_table})
        TORCH_CHECK(tensor->device() == index.device() && tensor->is_contiguous(),
                    "lookup plan inputs must be contiguous and on one device");
    at::Tensor mapped = at::empty_like(topk), misses = at::empty_like(topk);
    at::Tensor membership = at::empty({rows, 1, 16400}, index.options().dtype(at::kShort));
    at::Tensor attention_topk = at::empty_like(topk);
    at::Tensor query_table = at::empty({rows, pages}, index.options());
    at::Tensor query_info = at::empty({8, rows}, index.options());
    at::Tensor query_host_table = at::empty({rows, host_block_table.size(1)}, index.options());
    at::Tensor query_count = at::empty({1}, index.options());
    bool prepare_plan = true;
    EXEC_NPU_CMD(aclnnDsaSparseTurboFusedLookupUpdateBatch,
        index, slot_to_index, free_slots, free_head, request_ids, cumulative, topk,
        sequence_lengths, token_to_req, host_block_table, requests, block_size, is_mtp, prepare_plan, write_host,
        mapped, misses, membership, attention_topk, query_table, query_info, query_host_table, query_count);
    return {mapped, misses, membership, attention_topk, query_table, query_info, query_host_table, query_count};
}

}  // namespace vllm_ascend

#endif  // DSA_SPARSE_LOOKUP_UPDATE_TURBO_FUSED_TORCH_ADPT_H
