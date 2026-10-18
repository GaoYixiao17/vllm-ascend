// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#ifndef DSA_KV_GATHER_TORCH_ADPT_H
#define DSA_KV_GATHER_TORCH_ADPT_H
namespace vllm_ascend {
inline at::Tensor dsa_kv_gather(
    const at::Tensor &query, const at::Tensor &membership, const at::Tensor &prefix,
    const at::Tensor &table, at::Tensor &key, at::Tensor &value,
    const at::Tensor &hostKey, const at::Tensor &hostValue, at::Tensor &ready,
    int64_t pageSize, int64_t control, int64_t cores)
{
    TORCH_CHECK(query.dim() == 2 && query.size(1) == 2048 && query.scalar_type() == at::kInt &&
        membership.scalar_type() == at::kShort && membership.size(-1) == control + 16 &&
        ready.sizes() == membership.sizes() && ready.scalar_type() == at::kShort,
        "Gather requires [rows, 2048] TopK and matching INT16 Lookup/consumer plans");
    TORCH_CHECK(!ready.is_alias_of(membership), "dsa_kv_gather requires a private ready plan");
    TORCH_CHECK((control == 2080 || control == 16384) && pageSize > 0 && cores > 0 &&
        prefix.numel() == query.size(0) && table.dim() == 2 && table.size(0) == query.size(0) &&
        prefix.scalar_type() == at::kInt && table.scalar_type() == at::kInt,
        "Gather requires per-query prefix/page table and valid geometry");
    TORCH_CHECK(hostKey.device().is_cpu() && hostValue.device().is_cpu() &&
        hostKey.scalar_type() == key.scalar_type() && hostValue.scalar_type() == value.scalar_type() &&
        hostKey.is_contiguous() && hostValue.is_contiguous(), "Gather requires matching mapped Host KV");
    for (const auto &tensor : {query, membership, prefix, table, key, value, ready}) {
        TORCH_CHECK(tensor.device() == query.device() && tensor.device().is_privateuseone() && tensor.is_contiguous(),
            "Gather tensors must be contiguous on the same NPU");
    }
    TORCH_CHECK(membership.size(0) == query.size(0) && key.dim() >= 2 && (value.numel() == 0 || value.dim() >= 2),
        "Gather requires matching query rows and KV row dimensions");
    auto keyBytes = key.reshape({-1}).view(at::kByte);
    auto valueBytes = value.reshape({-1}).view(at::kByte);
    int64_t hostK = reinterpret_cast<int64_t>(hostKey.data_ptr());
    int64_t hostV = reinterpret_cast<int64_t>(hostValue.data_ptr());
    int64_t hostPages = hostKey.size(0);
    int64_t kBytes = key.size(-1) * key.element_size();
    int64_t vBytes = value.numel() == 0 ? 0 : value.size(-1) * value.element_size();
    EXEC_NPU_CMD(aclnnDsaKvGather, query, prefix, table, membership, keyBytes, valueBytes,
        hostK, hostV, hostPages, pageSize, kBytes, vBytes,
        control, cores, keyBytes, valueBytes, ready);
    return ready;
}
}
#endif
