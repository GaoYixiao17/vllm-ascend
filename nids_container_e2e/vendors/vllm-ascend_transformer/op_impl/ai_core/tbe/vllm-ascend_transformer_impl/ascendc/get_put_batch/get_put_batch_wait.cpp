// SPDX-License-Identifier: Apache-2.0
// get_put_batch_wait.cpp
//
// get_put_batch 的 wait kernel：轮询 DHT 8B flag slot 等待 server 回写完成标记。
//
// 与 NIDS aiv_wait_kernel 的差异：
//   - NIDS 使用 UbSignalSlot(64B, magic=0x7A5A) — cacheline 对齐
//   - get_put_batch 使用 8B flag slot（flagSlotSize=80B per slot, status 偏移 14B,
//     magic=0xBEEF）
//   - 本 kernel 按后者协议轮询，兼容 server 侧已有的 WriteWithNotify 逻辑
//
// 流程：
//   1. UdmaQuietDiag — drain SCQ 确保本端 SEND 完成
//   2. DCCI + 轮询 flag slot 检查 status 字段的 magic
//   3. 超时退出（墙钟预算），返回诊断信息

#include "kernel_operator.h"

#include "device/udma_ops.h"
#include "host_device/ub_internal_types.h"

#include <cstdint>

namespace {

// 与 dht_lookup.h 中的 flag 常量对齐
constexpr uint64_t kFlagSlotSize = 80;
constexpr uint32_t kFlagSlotStatusOffset = 14;
constexpr uint16_t kFlagSlotMagic = 0xBEEF;

constexpr uint32_t kMaxPollSlots = 64;

// 诊断结果（D2H 回传给 host）
struct WaitResult {
    uint32_t collected;
    uint32_t expected;
    uint32_t quietRc;
    uint32_t _pad;
    uint64_t pollCount;
    uint64_t elapsedCycles;
    uint32_t timedOut;
    uint32_t _pad2;
};
static_assert(sizeof(WaitResult) == 40, "WaitResult layout drift");

constexpr uint64_t kFlagWallClockBudgetCycles = 500000000ULL;  // ~0.5s@1GHz

}  // namespace

extern "C" __global__ __aicore__ __attribute__((aiv)) void get_put_batch_wait_kernel(
    GM_ADDR aivInfoGm,             // UdmaAivInfo* device VA
    GM_ADDR flagBufGm,             // flag buffer 基址
    uint32_t stripeId,             // 等待的 stripe ID
    uint32_t expectedFlagCount,    // 期望的完成 flag 数
    uint32_t maxFlagsPerStripe,    // 每 stripe 的最大 flag 数
    uint64_t timeoutCycles,        // 超时周期数（0=阻塞，1=非阻塞）
    GM_ADDR resultGm)              // WaitResult* (device GM, 可为 nullptr)
{
    // 纯 GM 数据面 kernel：不声明 TPipe/TBuf
    pipe_barrier(PIPE_ALL);

    auto* info = reinterpret_cast<const __gm__ umc::comm::UdmaAivInfo*>(aivInfoGm);

    // flag slot 定位
    __gm__ uint8_t* stripeBase =
        flagBufGm + static_cast<uint64_t>(stripeId) * maxFlagsPerStripe * kFlagSlotSize;

    auto* result = (resultGm != nullptr)
                       ? reinterpret_cast<__gm__ WaitResult*>(resultGm)
                       : nullptr;

    // ---- Step 1: SCQ quiet drain ----
    uint32_t quietRc = static_cast<uint32_t>(umc::udma::UdmaQuietDiag(
        info, /*peerIdx=*/0, /*qpIdx=*/0,
        /*timeoutUs=*/static_cast<uint32_t>(timeoutCycles / 1000), nullptr));

    // ---- Step 2: flag 轮询（8B slot, magic=0xBEEF）----
    const bool nonBlock = (timeoutCycles == 1);
    uint32_t collected = 0;
    uint64_t pollCount = 0;
    int64_t elapsedCycles = 0;
    const int64_t startCyc = AscendC::GetSystemCycle();

    while (collected < expectedFlagCount) {
        for (uint32_t i = 0; i < expectedFlagCount && i < kMaxPollSlots; ++i) {
            __gm__ uint8_t* slotAddr = stripeBase + static_cast<uint64_t>(i) * kFlagSlotSize;
            // DCCI 失效 cache line 重读 HBM
#if defined(UMC_UDMA_REAL_IMPL) && UMC_UDMA_REAL_IMPL && (defined(__CCE__) || defined(__CCE_AICORE__))
            umc::udma::detail::DcciCachelines(slotAddr, kFlagSlotSize);
#endif
            // 读取 status 字段（偏移 14B 处的 uint16_t）
            __gm__ uint16_t* statusPtr = reinterpret_cast<__gm__ uint16_t*>(
                slotAddr + kFlagSlotStatusOffset);
            uint16_t status = *statusPtr;
            if (status == kFlagSlotMagic) {
                // 复位 status 为 0
                *statusPtr = 0;
                ++collected;
            }
        }
        ++pollCount;
        elapsedCycles = AscendC::GetSystemCycle() - startCyc;
        if (nonBlock) break;
        if (elapsedCycles >= static_cast<int64_t>(kFlagWallClockBudgetCycles)) break;
    }

    // ---- 写诊断结果 ----
    if (result != nullptr) {
        result->collected = collected;
        result->expected = expectedFlagCount;
        result->quietRc = quietRc;
        result->_pad = 0;
        result->pollCount = pollCount;
        result->elapsedCycles = static_cast<uint64_t>(elapsedCycles);
        result->timedOut = (collected < expectedFlagCount) ? 1u : 0u;
        result->_pad2 = 0;
    }

    pipe_barrier(PIPE_ALL);
}
