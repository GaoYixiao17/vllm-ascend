// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#ifndef DSA_KV_GATHER_TORCH_ADPT_H
#define DSA_KV_GATHER_TORCH_ADPT_H
namespace vllm_ascend {
namespace dsa_kv_gather_detail {
// 描述符容量。hash 表用偶数 key 直接寻址（key = 2*(i+1)），容量取
// 4*maxIo 行（= 8*maxIo 个 int64）保证 key < capacity-2 且不落元数据槽。
constexpr int64_t kMaxIo = 131072;
// key/value 在 ub_init cache_addrs 里的注册顺序。
constexpr int64_t kKeyMrId = 0;
constexpr int64_t kValueMrId = 1;
// 单边 GET 的 opcode（get_put_batch_common.h: Opcode::GET）。
constexpr int64_t kGetOpcode = 0x46;
// GetPutBatch 在 io_nums == 0 时返回 ERR_INVALID_PARAM(-53)：全命中是正常路径。
constexpr int32_t kNoWorkErrorCode = -53;
}  // namespace dsa_kv_gather_detail

// 对外接口保持不变。UB 数据通路下 hostKey/hostValue 不再是 host 池的 CPU 张量，
// 而是 2 元素 int64 CPU 张量 [远端段内字节偏移, host 池页数]：偏移对应
// UdmaGet 的 remoteOffset（rmtAddr = seg->addr + remoteOffset）。
// key/value 必须在 ub_init 的 cache_addrs 里注册过，顺序决定 MR 序号。
inline at::Tensor dsa_kv_gather(
    const at::Tensor &query, const at::Tensor &membership, const at::Tensor &prefix,
    const at::Tensor &table, at::Tensor &key, at::Tensor &value,
    const at::Tensor &hostKey, const at::Tensor &hostValue, at::Tensor &ready,
    int64_t pageSize, int64_t control, int64_t cores)
{
    namespace detail = dsa_kv_gather_detail;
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
        hostKey.scalar_type() == at::kLong && hostValue.scalar_type() == at::kLong &&
        hostKey.is_contiguous() && hostValue.is_contiguous() &&
        hostKey.numel() == 2 && hostValue.numel() == 2,
        "Gather requires [remote_offset, host_pages] int64 CPU tensors for Host KV");
    for (const auto &tensor : {query, membership, prefix, table, key, value, ready}) {
        TORCH_CHECK(tensor.device() == query.device() && tensor.device().is_privateuseone() && tensor.is_contiguous(),
            "Gather tensors must be contiguous on the same NPU");
    }
    TORCH_CHECK(membership.size(0) == query.size(0) && key.dim() >= 2 && (value.numel() == 0 || value.dim() >= 2),
        "Gather requires matching query rows and KV row dimensions");
    auto keyBytes = key.reshape({-1}).view(at::kByte);
    auto valueBytes = value.reshape({-1}).view(at::kByte);
    const int64_t hostK = hostKey[0].item<int64_t>();
    const int64_t hostV = hostValue[0].item<int64_t>();
    const int64_t hostPages = hostKey[1].item<int64_t>();
    const int64_t kBytes = key.size(-1) * key.element_size();
    const int64_t vBytes = value.numel() == 0 ? 0 : value.size(-1) * value.element_size();
    const int64_t maxIo = detail::kMaxIo;
    const auto device = query.device();
    const auto int64Options = at::TensorOptions().device(device).dtype(at::kLong);
    const auto int32Options = at::TensorOptions().device(device).dtype(at::kInt);
    // 描述符缓冲区跨调用复用：plan kernel 只写 [0, io_nums) 前缀，其余位置
    // 不会被 GetPutBatch 查询。io_nums 必须每次清零。
    static at::Tensor ioNums, mrIds, blockIds, mrOffsets, blockLengths, storageOffsets, hashTable;
    if (!ioNums.defined() || ioNums.device() != device) {
        ioNums = at::zeros({2}, int64Options);
        mrIds = at::empty({maxIo}, int64Options);
        blockIds = at::empty({maxIo}, int64Options);
        mrOffsets = at::empty({maxIo}, int64Options);
        blockLengths = at::empty({maxIo}, int64Options);
        storageOffsets = at::zeros({maxIo}, int64Options);
        hashTable = at::empty({maxIo * 4, 2}, int64Options);
    }
    ioNums.zero_();
    EXEC_NPU_CMD(aclnnDsaKvGather, query, prefix, table, membership, keyBytes, valueBytes,
        ioNums, mrIds, blockIds, mrOffsets, blockLengths, hashTable,
        hostK, hostV, hostPages, pageSize, kBytes, vBytes,
        control, cores, maxIo, detail::kKeyMrId, detail::kValueMrId,
        keyBytes, valueBytes, ready);
    // io_nums 是 device 张量，直接喂给 GetPutBatch；全命中时它保持 0，
    // GetPutBatch 以 -53 拒绝空批，SendWait 无未完成 WR 直接返回。
    auto ioCount = ioNums.narrow(0, 0, 1);
    auto scalar = [&](int64_t value) { return at::full({1}, value, int64Options); };
    auto errorCode = at::empty({1}, int32Options);
    auto linkId = scalar(1);
    auto zero = scalar(0);
    auto opcode = scalar(detail::kGetOpcode);
    auto waitResult = at::empty({1}, int64Options);
    EXEC_NPU_CMD(aclnnGetPutBatch, linkId, zero, zero, ioCount,
        opcode, mrIds, blockIds, mrOffsets,
        storageOffsets, blockLengths, hashTable, errorCode);
    EXEC_NPU_CMD(aclnnSendWait, linkId, ioCount, waitResult);
    // 读回错误码会同步设备，图捕获期间非法；replay 路径在下一次 eager 调用上报。
    aclmdlRICaptureStatus captureStatus = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
    aclmdlRI model = nullptr;
    const auto captureRet = aclmdlRICaptureGetInfo(c10_npu::getCurrentNPUStream().stream(), &captureStatus, &model);
    TORCH_CHECK(captureRet == ACL_SUCCESS, "dsa_kv_gather capture query failed: ", captureRet);
    TORCH_CHECK(captureStatus != ACL_MODEL_RI_CAPTURE_STATUS_INVALIDATED, "dsa_kv_gather capture invalidated");
    if (captureStatus == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE) { return ready; }
    const int32_t code = errorCode.item<int32_t>();
    TORCH_CHECK(code == 0 || code == detail::kNoWorkErrorCode,
        "dsa_kv_gather UB transfer failed with error code ", code);
    return ready;
}
}
#endif
