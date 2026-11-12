// SPDX-License-Identifier: Apache-2.0
// send_wait.cpp
//
// UB 版 SendWait Kernel：将旧版 flag 轮询替换为 NIDS UdmaQuiet。
// 核心变化：
//   1. #include "device/udma_ops.h" 替代 npu_rdma_ops.h
//   2. 对每个活跃 (peer, qp) 调用 UdmaQuiet(aivInfo, peerRankId, qpIdx, timeoutUs)
//      替代 flag slot 轮询（while (*statusPtr == kFlagSlotMagic) + dcci_cachelines）
//   3. TilingData 从 ub_resource_bridge.h 的 UbResourceSnapshot 读取 aivInfoAddr 和
//      controlId，不再读取 flagBufAddr（UB 模式下完成通知由 SCQ CQE 驱动）
//   4. 移除 flag 轮询相关常量和 dump 逻辑

#include "kernel_operator.h"
#include "send_wait_common.h"
// NIDS UB UDMA 原语（header-only，CCE inline）
#include "device/udma_ops.h"
#include "host_device/ub_internal_types.h"

using namespace AscendC;

namespace {

// 每个 peer 的 QP 数量（与 GetPutBatch 保持一致）
constexpr uint32_t kQpCount = 8;

class SendWaitKernel {
public:
    __aicore__ inline SendWaitKernel() {}

    template <typename TilingData>
    __aicore__ inline void Init(GM_ADDR taskId, GM_ADDR ioNums,
                                GM_ADDR outputPtr, const TilingData &tilingData)
    {
        taskIdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(taskId), 1);
        ioNumsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(ioNums), 1);
        outputPtrGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(outputPtr), 1);

        phase1CoreNum_ = tilingData.phase1_core_num;
        peerCount_ = tilingData.peer_count;
        resourceReady_ = tilingData.resource_ready;
        // UB 核心：UdmaAivInfo device 地址和 controlId
        aivInfoAddr_ = tilingData.aiv_info_addr;
        controlId_ = tilingData.control_id;
        singleSidedEnabled_ = tilingData.single_sided_enabled;
        aivIdx_ = static_cast<uint32_t>(GetBlockIdx());
        launchCoreNum_ = static_cast<uint32_t>(GetBlockNum());
    }

    __aicore__ inline void Process()
    {
        // output_ptr 占位：只有 core 0 写 0，语义为 nullptr
        if (aivIdx_ == 0 && GetSubBlockIdx() == 0) {
            outputPtrGm_.SetValue(0, static_cast<int64_t>(send_wait_kernel::kNullOutputPtr));
        }

        if (GetSubBlockIdx() != 0 || phase1CoreNum_ == 0) {
            return;
        }

        // 快照未注册时不能解引用任何设备地址
        if (resourceReady_ == 0 || launchCoreNum_ != phase1CoreNum_ ||
            peerCount_ == 0 || aivInfoAddr_ == 0) {
            return;
        }

        const int64_t ioNums = ioNumsGm_.GetValue(0);
        if (ioNums < 0) {
            return;
        }

        // ==================== UB 版 wait 主体 ====================
        const __gm__ umc::comm::UdmaAivInfo* aivInfo =
            reinterpret_cast<const __gm__ umc::comm::UdmaAivInfo*>(aivInfoAddr_);

        const uint32_t actualQpCount = aivInfo->qpNum;
        if (actualQpCount == 0) {
            return;
        }

        if (singleSidedEnabled_ != 0) {
            // ── 单边 URMA 路径：get/put kernel 多核并行，每核用独立 QP post SQE ──
            // wait 需 drain 所有 (peer, qp) 的 SCQ。多核 wait：core c drain QP [c, c+coreNum, ...)。
            // 单核时 aivIdx_=0 处理所有 QP（兼容旧逻辑）。
            int32_t firstErr = 0;
            for (uint32_t p = 0; p < peerCount_; ++p) {
                for (uint32_t q = aivIdx_; q < actualQpCount; q += launchCoreNum_) {
                    int32_t rc = umc::udma::UdmaQuiet(
                        aivInfo, p, q, /*timeoutUs=*/5000000);
                    if (rc != 0 && firstErr == 0) {
                        firstErr = rc;
                    }
                }
            }
            // 写回 error code 到 output_ptr（仅 core 0 写，避免竞争）
            if (aivIdx_ == 0) {
                outputPtrGm_.SetValue(0, static_cast<int64_t>(firstErr));
            }
        } else {
            // ── SEND 路径：drain 所有 (peer, qp) 的 SCQ ──
            const uint32_t pqCount = static_cast<uint32_t>(peerCount_) * actualQpCount;
            const uint32_t waitAivCount = phase1CoreNum_;

            for (uint32_t pqIdx = aivIdx_; pqIdx < pqCount; pqIdx += waitAivCount) {
                const uint32_t peerRankId = pqIdx / actualQpCount;
                const uint32_t qpIdxVal = pqIdx % actualQpCount;

                int32_t rc = umc::udma::UdmaQuiet(
                    aivInfo, peerRankId, qpIdxVal, /*timeoutUs=*/0);
                (void)rc;
            }
        }
        // ==================== UB 版 wait 主体 END ====================
    }

private:
    GlobalTensor<int64_t> taskIdGm_;
    GlobalTensor<int64_t> ioNumsGm_;
    GlobalTensor<int64_t> outputPtrGm_;

    uint32_t phase1CoreNum_ = 0;
    uint64_t peerCount_ = 0;
    uint32_t resourceReady_ = 0;
    uint64_t aivInfoAddr_ = 0;
    uint32_t controlId_ = 0;
    uint32_t singleSidedEnabled_ = 0;
    uint32_t aivIdx_ = 0;
    uint32_t launchCoreNum_ = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void send_wait(
    GM_ADDR taskId, GM_ADDR ioNums, GM_ADDR outputPtr,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    SendWaitKernel kernel;
    kernel.Init(taskId, ioNums, outputPtr, tilingData);
    kernel.Process();
}
