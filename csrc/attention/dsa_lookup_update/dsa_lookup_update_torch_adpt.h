/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
 */

#ifndef DSA_LOOKUP_UPDATE_TORCH_ADPT_H
#define DSA_LOOKUP_UPDATE_TORCH_ADPT_H

namespace vllm_ascend {

inline std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                  at::Tensor, at::Tensor, at::Tensor, at::Tensor>
dsa_lookup_update(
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
    EXEC_NPU_CMD(aclnnDsaLookupUpdate,
        index, slot_to_index, free_slots, free_head, request_ids, cumulative, topk,
        sequence_lengths, token_to_req, host_block_table, requests, block_size, is_mtp, prepare_plan, write_host,
        mapped, misses, membership, attention_topk, query_table, query_info, query_host_table, query_count);
    return {mapped, misses, membership, attention_topk, query_table, query_info, query_host_table, query_count};
}

}  // namespace vllm_ascend

#endif  // DSA_LOOKUP_UPDATE_TORCH_ADPT_H
