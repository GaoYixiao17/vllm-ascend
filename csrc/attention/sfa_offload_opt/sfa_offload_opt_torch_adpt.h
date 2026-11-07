// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace vllm_ascend {

// Keep the public contract identical to sfa_offload. The A3 kernel consumes
// dynamic pool geometry from Lookup; Host and device records remain 656 bytes.
template <bool Meta = false>
inline at::Tensor sfa_offload_opt(
    const at::Tensor &query, const at::Tensor &kv_cache, const at::Tensor &host_kv_cache,
    const at::Tensor &topk_indices, const at::Tensor &membership,
    const at::Tensor &block_table, const at::Tensor &block_status,
    const at::Tensor &host_block_table, const at::Tensor &actual_seq_lengths_query,
    const at::Tensor &actual_seq_lengths_kv, const at::Tensor &stable_prefix_lens,
    double scale_value, const c10::optional<at::Tensor> &query_rope,
    const c10::optional<at::Tensor> &kv_cache_rope,
    const c10::optional<at::Tensor> &host_kv_cache_rope,
    const c10::optional<at::Tensor> &resident_indices,
    const c10::optional<at::Tensor> &resident_seq_lengths,
    int64_t membership_control_offset, int64_t output_tokens)
{
    constexpr int64_t RECORD_BYTES = 656;
    constexpr int64_t TOPK = 2048;
    constexpr int64_t FUSED_CONTROL = 16384;
    constexpr int64_t COMPACT_CONTROL = 2080;
    const int64_t control = membership_control_offset;
    TORCH_CHECK(query.dim() == 3 && query.size(2) == 576 && query.size(1) <= 64 && query.size(0) > 0,
                "sfa_offload_opt requires nonempty packed [T, heads<=64, 576] query");
    TORCH_CHECK(query.scalar_type() == at::kHalf || query.scalar_type() == at::kBFloat16,
                "sfa_offload_opt query must be FP16 or BF16");
    const int64_t rows = query.size(0);
    TORCH_CHECK(output_tokens >= 0 && (output_tokens == 0 || output_tokens >= rows),
                "output_tokens must cover query rows");
    TORCH_CHECK(!query_rope && !kv_cache_rope && !host_kv_cache_rope,
                "sfa_offload_opt requires packed C8 KV");
    TORCH_CHECK(kv_cache.dim() == 3 && kv_cache.size(2) == RECORD_BYTES &&
                kv_cache.scalar_type() == at::kChar && kv_cache.is_contiguous() &&
                host_kv_cache.dim() == 3 && host_kv_cache.size(2) == RECORD_BYTES &&
                host_kv_cache.size(1) == kv_cache.size(1) &&
                host_kv_cache.scalar_type() == at::kChar && host_kv_cache.is_contiguous(),
                "sfa_offload_opt requires contiguous INT8 656B paged device/Host KV");
    TORCH_CHECK((control == FUSED_CONTROL || control == COMPACT_CONTROL) && membership.dim() >= 2 &&
                membership.size(0) == rows && membership.size(-1) == control + 16 &&
                membership.numel() == rows * (control + 16),
                "sfa_offload_opt requires a complete fused or compact Lookup plan");
    TORCH_CHECK(topk_indices.dim() == 2 && topk_indices.size(0) == rows && topk_indices.size(1) == TOPK &&
                host_block_table.dim() == 2 && host_block_table.size(0) == rows &&
                actual_seq_lengths_query.numel() == rows && actual_seq_lengths_kv.numel() == rows &&
                stable_prefix_lens.numel() == rows,
                "sfa_offload_opt requires token-row routes and cumulative query lengths");
    auto shape = query.sizes().vec();
    shape[2] = 512;
    if constexpr (Meta) {
        shape[0] = output_tokens > 0 ? output_tokens : rows;
        return at::empty(shape, query.options());
    }
    TORCH_CHECK(host_kv_cache.device().is_cpu() && kv_cache.device() == query.device() && query.is_contiguous(),
                "Host KV must be mapped CPU storage and device KV must match query");
    for (const auto *tensor : {&topk_indices, &host_block_table, &actual_seq_lengths_query,
                               &actual_seq_lengths_kv, &stable_prefix_lens}) {
        TORCH_CHECK(tensor->scalar_type() == at::kInt && tensor->is_contiguous() &&
                    tensor->device() == query.device(), "Routes must be contiguous device INT32");
    }
    TORCH_CHECK(membership.scalar_type() == at::kShort && membership.is_contiguous() &&
                membership.device() == query.device(), "Membership must be contiguous device INT16");
    auto key = kv_cache.unsqueeze(2);
    auto routes = membership.view({rows, control + 16});
    auto output = at::empty(shape, query.options());
    auto softmax_max = at::empty({0}, query.options().dtype(at::kFloat));
    auto softmax_sum = at::empty({0}, query.options().dtype(at::kFloat));
    c10::optional<at::Tensor> none;
    int64_t quant_mode = 2, sparse_block = 1, sparse_mode = 3, unlimited = INT64_MAX;
    int64_t attention_mode = 2, scale_repo = 1, tile = 128, rope_dim = 64, kernel_padding = 0;
    bool lse = true;
    const char *layout_query = "TND", *layout_kv = "PA_BSND";
    int64_t host_address = reinterpret_cast<int64_t>(host_kv_cache.data_ptr());
    int64_t host_blocks = host_kv_cache.size(0);
    EXEC_NPU_CMD(aclnnInnerSfaOffloadOpt, query, key, key, topk_indices, none, none,
                 block_table, actual_seq_lengths_query, actual_seq_lengths_kv, topk_indices, routes,
                 host_block_table, stable_prefix_lens, scale_value, quant_mode, quant_mode, sparse_block,
                 layout_query, layout_kv, sparse_mode, unlimited, unlimited, attention_mode, scale_repo,
                 tile, rope_dim, lse, host_address, host_blocks, membership_control_offset,
                 kernel_padding, output, softmax_max, softmax_sum);
    output.masked_fill_(topk_indices.ge(0).any(1).logical_not().view({rows, 1, 1}), 0);
    if (output_tokens > rows) {
        auto padding = at::zeros({output_tokens - rows, query.size(1), 512}, query.options());
        return at::cat({output, padding}, 0);
    }
    return output;
}

} // namespace vllm_ascend
