#ifndef SPARSE_FLASH_ATTENTION_COMMON_ARCH35_H
#define SPARSE_FLASH_ATTENTION_COMMON_ARCH35_H
#include <type_traits>
#include "kernel_tiling/kernel_tiling.h"

constexpr uint64_t BLOCK_BYTE = 32;
constexpr uint32_t NEGATIVE_MIN_VALUE_FP32 = 0xFF7FFFFF;

constexpr uint32_t L0AB_SHARED_SIZE_64K = 65536;
constexpr uint32_t L0C_SHARED_SIZE_256K = 262144;

constexpr uint32_t BUFFER_SIZE_16K = 16384;
constexpr uint32_t BUFFER_SIZE_32K = 32768;
constexpr uint32_t BUFFER_SIZE_128K = 131072;

constexpr uint32_t CV_RATIO = 2;
constexpr uint64_t SYNC_MODE = 4;

#ifndef SFA_BMM2_FRAG_FIXPIPE

#define SFA_BMM2_FRAG_FIXPIPE 0
#endif

#ifndef SFA_BMM2_FRAG_D
#define SFA_BMM2_FRAG_D 128
#endif

static constexpr uint32_t SFA_SYNC_MODE0 = 0;

#ifndef SFA_AIV_BARRIER
#define SFA_AIV_BARRIER 0
#endif

static constexpr uint32_t SFA_S2_SPLIT = 4;

#ifndef SFA_PHASEC_DIAG_NOSPLIT
#define SFA_PHASEC_DIAG_NOSPLIT 0
#endif

#ifndef SFA_OPT_DIAG_QSTRIDE
#define SFA_OPT_DIAG_QSTRIDE 0
#endif

#ifndef SFA_PHASEC_DIAG_WMODE
#define SFA_PHASEC_DIAG_WMODE 0
#endif

#ifndef SFA_PHASEC_DIAG_DUMP
#define SFA_PHASEC_DIAG_DUMP 0
#endif

__aicore__ inline constexpr uint32_t SfaGNum(int64_t gSize)
{
    return (gSize > 64) ? 2U : 1U;
}

__aicore__ inline uint32_t SfaUnitInTaskN(uint32_t aicIdx, int64_t gSize, uint32_t n)
{
    const uint32_t unitNum = SfaGNum(gSize) * ((n == 0U) ? 1U : n);
    return aicIdx % unitNum;
}

__aicore__ inline uint32_t SfaSegIdxOfN(uint32_t aicIdx, int64_t gSize, uint32_t n)
{
    const uint32_t k = (n == 0U) ? 1U : n;
    return SfaUnitInTaskN(aicIdx, gSize, k) % k;
}

__aicore__ inline uint32_t SfaGIdxOfN(uint32_t aicIdx, int64_t gSize, uint32_t n)
{
    const uint32_t k = (n == 0U) ? 1U : n;
    return SfaUnitInTaskN(aicIdx, gSize, k) / k;
}

__aicore__ inline constexpr uint32_t SfaUnitInTask(uint32_t aicIdx, int64_t gSize)
{
    return aicIdx % (SfaGNum(gSize) * SFA_S2_SPLIT);
}

__aicore__ inline constexpr uint32_t SfaSegIdxOf(uint32_t aicIdx, int64_t gSize)
{
    return SfaUnitInTask(aicIdx, gSize) % SFA_S2_SPLIT;
}

__aicore__ inline constexpr uint32_t SfaGIdxOf(uint32_t aicIdx, int64_t gSize)
{
    return SfaUnitInTask(aicIdx, gSize) / SFA_S2_SPLIT;
}

template <typename CI>
__aicore__ inline uint32_t SfaS2SplitNum(const CI &ci)
{

    if (ci.gSize > 64) {
        return 1U;
    }
    const uint32_t gNum = (ci.gSize > 64) ? 2U : 1U;
    const uint32_t tasks = (ci.bSize == 0U) ? 1U : static_cast<uint32_t>(ci.bSize);
    uint32_t n = static_cast<uint32_t>(GetBlockNum()) / (tasks * gNum);
    if (n == 0U) {
        n = 1U;
    }
    if (n > SFA_S2_SPLIT) {
        n = SFA_S2_SPLIT;
    }
    // ★ 只允许 {1,2,4}：merge 是编译期模板分发（只有 PhaseCMerge<4>/<2>/<1> 三个桶，
    //   phase_c.h 的 static_assert 只挡编译期实参），nSeg==3 会落进 <1> 桶 ⇒
    //   写侧按 3 段写 FD、merge 只读第 0 段 ⇒ 静默丢掉 2/3 的 KV 贡献。向下取 2 的幂。
    //   ★ 必须在最后一个 clamp 之后、return 之前：上面所有早退只返回 1（合法）。
    n = (n >= 4U) ? 4U : ((n >= 2U) ? 2U : 1U);
    return n;
}

static constexpr uint32_t SFA_KV_L1_RELEASE_FLAG = 9;

enum class SFA_LAYOUT {
    BSND = 0,
    TND = 1,
    PA_BSND = 2,
};

enum class SFATemplateMode {
    SWA_TEMPLATE_MODE = 0,
    CFA_TEMPLATE_MODE = 1,
    SCFA_TEMPLATE_MODE = 2
};

namespace BaseApi {
__aicore__ constexpr uint64_t Align2Func(uint64_t data)
{
    return (data + 1UL) >> 1UL << 1UL;
}

__aicore__ constexpr uint64_t Align8Func(uint64_t data)
{
    return (data + 7UL) >> 3UL << 3UL;
}

__aicore__ constexpr uint64_t Align16Func(uint64_t data)
{
    return (data + 15UL) >> 4UL << 4UL;
}

__aicore__ constexpr uint64_t Align64Func(uint64_t data)
{
    return (data + 63UL) >> 6UL << 6UL;
}
}

#define TEMPLATE_INTF     template <typename Q_T, typename KV_T, typename T, typename OUTPUT_T, typename KVIN_T, bool isFd, bool isPa, SFA_LAYOUT LAYOUT_T,     SFA_LAYOUT KV_LAYOUT_T, SFATemplateMode TEMPLATE_MODE, bool IS_SPLIT_G>

#define TEMPLATE_INTF_ARGS     Q_T, KV_T, T, OUTPUT_T, KVIN_T, isFd, isPa, LAYOUT_T, KV_LAYOUT_T, TEMPLATE_MODE, IS_SPLIT_G

#define CUBE_BLOCK_TRAITS_TYPE_FIELDS(X)     X(Q_T)     X(KV_T)     X(T)     X(OUTPUT_T)     X(KVIN_T)
#define CUBE_BLOCK_TRAITS_CONST_FIELDS(X)     X(isFd, bool, false)     X(isPa, bool, true)     X(LAYOUT_T, SFA_LAYOUT, SFA_LAYOUT::BSND)     X(KV_LAYOUT_T, SFA_LAYOUT, SFA_LAYOUT::PA_BSND)     X(TEMPLATE_MODE, SFATemplateMode, SFATemplateMode::SCFA_TEMPLATE_MODE)     X(IS_SPLIT_G, bool, false)

#define GEN_TYPE_PARAM(name) typename name,
#define GEN_CONST_PARAM(name, type, default_val) type name = default_val,

#define TEMPLATES_DEF template <CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TYPE_PARAM)     CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_CONST_PARAM) bool end = true>

#define GEN_TEMPLATE_TYPE_NODEF(name) typename name,
#define GEN_TEMPLATE_CONST_NODEF(name, type, default_val) type name,
#define TEMPLATES_DEF_NO_DEFAULT template <CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TEMPLATE_TYPE_NODEF)     CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_TEMPLATE_CONST_NODEF) bool end>

#define GEN_ARG_NAME(name, ...) name,
#define TEMPLATE_ARGS     CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_ARG_NAME)     CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_ARG_NAME) end

#endif
