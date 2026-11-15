// SPDX-License-Identifier: Apache-2.0
#ifndef SFA_OFFLOAD_TORCH_ADPT_H
#define SFA_OFFLOAD_TORCH_ADPT_H

#include "sfa_offload_c16/sfa_offload_c16_torch_adpt.h"
#include "sfa_offload_c8/sfa_offload_c8_torch_adpt.h"

namespace vllm_ascend {

// The cache dtype selects the compute specialization without inspecting device
// data. Both native paths consume the same Lookup plan and fuse Host writeback.
inline at::Tensor sfa_offload(
    const at::Tensor &query,
    const at::Tensor &kv_cache,
    const at::Tensor &host_kv_cache,
    const at::Tensor &topk_indices,
    const at::Tensor &membership,
    const at::Tensor &block_table,
    const at::Tensor &block_status,
    const at::Tensor &host_block_table,
    const at::Tensor &actual_seq_lengths_query,
    const at::Tensor &actual_seq_lengths_kv,
    const at::Tensor &stable_prefix_lens,
    double scale_value,
    const c10::optional<at::Tensor> &query_rope,
    const c10::optional<at::Tensor> &kv_cache_rope,
    const c10::optional<at::Tensor> &host_kv_cache_rope,
    const c10::optional<at::Tensor> &resident_indices,
    const c10::optional<at::Tensor> &resident_seq_lengths,
    int64_t membership_control_offset,
    int64_t output_tokens)
{
    constexpr int64_t CONTROL_OFFSET = 16384;
    constexpr int64_t COMPACT_CONTROL_OFFSET = 2080;
    const bool compact = membership_control_offset == COMPACT_CONTROL_OFFSET;
    TORCH_CHECK((compact || membership_control_offset == CONTROL_OFFSET) &&
                membership.size(-1) == membership_control_offset + 16,
                "sfa_offload requires a complete shared Lookup plan");
    TORCH_CHECK(query.dim() == 3 && kv_cache.dim() == 3 && host_kv_cache.dim() == 3,
                "sfa_offload expects paged KV [blocks, page_size, width]");
    TORCH_CHECK(kv_cache.is_contiguous() && kv_cache.device() == query.device() &&
                kv_cache.size(1) == host_kv_cache.size(1) &&
                kv_cache.size(2) == host_kv_cache.size(2),
                "sfa_offload hot and Host KV must share the page layout");
    TORCH_CHECK(host_kv_cache.device().is_cpu() && host_kv_cache.is_contiguous() &&
                host_kv_cache.scalar_type() == kv_cache.scalar_type(),
                "sfa_offload requires contiguous mapped Host KV of the cache dtype");
    TORCH_CHECK(topk_indices.dim() == 2 && topk_indices.size(0) == query.size(0),
                "sfa_offload TopK must have shape [query_rows, topk]");
    if (kv_cache.scalar_type() == at::kChar || kv_cache.scalar_type() == at::kFloat8_e4m3fn) {
        TORCH_CHECK(!query_rope.has_value() && (compact || resident_indices) && resident_seq_lengths,
                    "packed C8 requires combined query and resident slot metadata");
        auto key = kv_cache.unsqueeze(2);
        return std::get<0>(npu_sfa_offload_c8(
            query, key, key, compact ? topk_indices.unsqueeze(1) : *resident_indices, scale_value, 2, 2,
            c10::nullopt, c10::nullopt, block_table, actual_seq_lengths_query,
            resident_seq_lengths, 1, "TND", "PA_BSND", 3, INT64_MAX,
            INT64_MAX, 2, 1, 128, 64, false, topk_indices, membership,
            host_block_table, stable_prefix_lens,
            reinterpret_cast<int64_t>(host_kv_cache.data_ptr()), host_kv_cache.size(0),
            membership_control_offset, output_tokens));
    }
    TORCH_CHECK(kv_cache.scalar_type() == at::kHalf || kv_cache.scalar_type() == at::kBFloat16,
                "sfa_offload supports packed INT8/FP8 E4M3FN, FP16 and BF16 KV");
    TORCH_CHECK(query_rope && kv_cache_rope && host_kv_cache_rope,
                "C16 requires separate query and KV RoPE tensors");
    TORCH_CHECK(query.scalar_type() == kv_cache.scalar_type() &&
                kv_cache_rope->scalar_type() == kv_cache.scalar_type() &&
                host_kv_cache_rope->scalar_type() == kv_cache.scalar_type() &&
                host_kv_cache_rope->device().is_cpu(),
                "C16 query, KV and Host RoPE must have the cache dtype");
    TORCH_CHECK(kv_cache_rope->dim() == 3 && host_kv_cache_rope->dim() == 3 &&
                kv_cache_rope->is_contiguous() && host_kv_cache_rope->is_contiguous() &&
                kv_cache_rope->device() == query.device() &&
                kv_cache_rope->size(0) == kv_cache.size(0) &&
                kv_cache_rope->size(1) == kv_cache.size(1) &&
                host_kv_cache_rope->size(0) == host_kv_cache.size(0) &&
                host_kv_cache_rope->size(1) == host_kv_cache.size(1) &&
                kv_cache_rope->size(2) == host_kv_cache_rope->size(2),
                "C16 RoPE must be contiguous and share its KV page layout and device");
    return npu_sfa_offload_c16(
        query, *kv_cache_rope, kv_cache, block_table, block_status,
        membership, topk_indices.unsqueeze(1), *host_kv_cache_rope, host_kv_cache,
        host_block_table, actual_seq_lengths_kv, actual_seq_lengths_query,
        scale_value, 1, 1, "TND", "PA_BSND", 3, query_rope, output_tokens);
}

} // namespace vllm_ascend
#endif
