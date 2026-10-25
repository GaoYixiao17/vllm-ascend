// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "aclnn_torch_adapter/op_api_common.h"

namespace {
at::Tensor result_tensor(const at::Tensor& query, int64_t output_tokens) {
  auto shape = query.sizes().vec();
  shape[0] = output_tokens > 0 ? output_tokens : shape[0];
  shape[2] = 512;
  return at::empty(shape, query.options());
}
at::Tensor sfa_opt(const at::Tensor& query, const at::Tensor& kv_cache, const at::Tensor& host_kv_cache,
                   const at::Tensor& topk_indices, const at::Tensor& membership, const at::Tensor& block_table,
                   const at::Tensor& block_status, const at::Tensor& host_block_table,
                   const at::Tensor& actual_seq_lengths_query, const at::Tensor& actual_seq_lengths_kv,
                   const at::Tensor& stable_prefix_lens, double scale_value,
                   const c10::optional<at::Tensor>& query_rope, const c10::optional<at::Tensor>& kv_cache_rope,
                   const c10::optional<at::Tensor>& host_kv_cache_rope,
                   const c10::optional<at::Tensor>& resident_indices,
                   const c10::optional<at::Tensor>& resident_seq_lengths, int64_t membership_control_offset,
                   int64_t output_tokens) {
  TORCH_CHECK(query.dim() == 3 && query.size(-1) == 576 && query.size(1) <= 64,
              "sfa_offload_opt requires packed TND MLA Query, <=64 heads");
  TORCH_CHECK(query.scalar_type() == at::kHalf || query.scalar_type() == at::kBFloat16, "Query must be FP16 or BF16");
  TORCH_CHECK(!query_rope && !kv_cache_rope && !host_kv_cache_rope, "sfa_offload_opt requires packed C8 KV");
  TORCH_CHECK(kv_cache.dim() == 3 && kv_cache.is_contiguous() &&
                  (kv_cache.scalar_type() == at::kChar || kv_cache.scalar_type() == at::ScalarType::Float8_e4m3fn) &&
                  (kv_cache.size(2) == 656 || kv_cache.size(2) == 672),
              "Invalid packed destination");
  TORCH_CHECK(
      host_kv_cache.dim() == 3 && host_kv_cache.device().is_cpu() && host_kv_cache.is_contiguous() &&
          (host_kv_cache.scalar_type() == at::kChar || host_kv_cache.scalar_type() == at::ScalarType::Float8_e4m3fn) &&
          host_kv_cache.size(2) == 656,
      "Host KV must be mapped contiguous 656B records");
  TORCH_CHECK(membership.size(0) == query.size(0) && host_block_table.size(0) == query.size(0) &&
                  topk_indices.dim() == 2 && topk_indices.size(1) == 2048 &&
                  membership.numel() / query.size(0) >= membership_control_offset + 16,
              "Invalid token-row plan");
  TORCH_CHECK(output_tokens == 0 || output_tokens >= query.size(0), "Invalid output padding");
  auto key = kv_cache.view(at::ScalarType::Float8_e4m3fn).unsqueeze(2);
  auto routes = membership.view({query.size(0), -1});
  auto si = topk_indices;
  auto out = result_tensor(query, 0);
  auto smax = at::empty({0}, query.options().dtype(at::kFloat));
  auto ssum = at::empty({0}, query.options().dtype(at::kFloat));
  c10::optional<at::Tensor> none;
  int64_t mode = 2, sparse_block_size = 1, sparse_mode = 3, quant_repo = 1;
  int64_t tile = 128, rope_dim = 64, unlimited = INT64_MAX;
  bool lse = true;
  const char *layout_q = "TND", *layout_kv = "PA_BSND";
  int64_t host_address = reinterpret_cast<int64_t>(host_kv_cache.data_ptr());
  int64_t host_blocks = host_kv_cache.size(0);
  int64_t kernel_output_tokens = 0;
  EXEC_NPU_CMD(aclnnInnerSfaOffloadOpt, query, key, key, si, none, none, block_table, actual_seq_lengths_query,
               actual_seq_lengths_kv, topk_indices, routes, host_block_table, stable_prefix_lens, scale_value, mode,
               mode, sparse_block_size, layout_q, layout_kv, sparse_mode, unlimited, unlimited, mode, quant_repo, tile,
               rope_dim, lse, host_address, host_blocks, membership_control_offset, kernel_output_tokens, out, smax,
               ssum);
  // Empty/padding plans have no KV payload; never expose uninitialized L1 values.
  auto valid = topk_indices.ge(0).any(1).view({query.size(0), 1, 1});
  out.masked_fill_(valid.logical_not(), 0);
  if (output_tokens > query.size(0)) {
    auto padding = at::zeros({output_tokens - query.size(0), query.size(1), 512}, query.options());
    return at::cat({out, padding}, 0);
  }
  return out;
}
at::Tensor sfa_opt_meta(const at::Tensor& q, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                        const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                        const at::Tensor&, double, const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
                        const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
                        const c10::optional<at::Tensor>&, int64_t, int64_t output_tokens) {
  return result_tensor(q, output_tokens);
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "sfa_offload_opt(Tensor query, Tensor(a!) kv_cache, Tensor(b!) host_kv_cache, "
      "Tensor topk_indices, Tensor(c!) membership, Tensor(d!) block_table, "
      "Tensor(e!) block_status, Tensor host_block_table, Tensor actual_seq_lengths_query, "
      "Tensor actual_seq_lengths_kv, Tensor stable_prefix_lens, float scale_value, *, "
      "Tensor? query_rope=None, Tensor(f!)? kv_cache_rope=None, "
      "Tensor(g!)? host_kv_cache_rope=None, Tensor? resident_indices=None, "
      "Tensor? resident_seq_lengths=None, int membership_control_offset=16384, int output_tokens=0) -> Tensor");
  m.impl("sfa_offload_opt", torch::kPrivateUse1, &sfa_opt);
  m.impl("sfa_offload_opt", torch::kMeta, &sfa_opt_meta);
}
