#include "kernel_operator.h"
#include "sfa_offload_c16_template_tiling_key.h"
#if (__CCE_AICORE__ == 310)
#include "arch35/sfa_offload_c16_kernel_mla.h"
#else
#include "arch22/sfa_offload_c16_kernel_mla.h"
#endif

using namespace AscendC;

#if (__CCE_AICORE__ == 310)
#if defined(__DAV_C310_CUBE__)
#define SFA_OFFLOAD_C16_SELECTION_UPDATE_OP_IMPL(templateClass, tilingdataClass, ...)                 \
    do {                                                                                          \
        using CubeBlockType = typename std::conditional<g_coreType == AscendC::AIC,              \
            BaseApi::SfaOffloadC16MatmulService<__VA_ARGS__>,                       \
            BaseApi::SfaOffloadC16MatmulServiceDummy<__VA_ARGS__>>::type;           \
        using VecBlockType = typename std::conditional<g_coreType == AscendC::AIC,               \
            BaseApi::SfaOffloadC16VectorServiceDummy<__VA_ARGS__>,                  \
            BaseApi::SfaOffloadC16VectorService<__VA_ARGS__>>::type;                \
        templateClass<CubeBlockType, VecBlockType> op;                                            \
        GET_TILING_DATA_WITH_STRUCT(tilingdataClass, tiling_data_in, tiling);                     \
        op.Init(query, key, value, sparseIndices, actualSeqLengthsQuery, actualSeqLengthsKV,      \
            blocktable, queryRope, keyRope, selectionKRope, selectionKvCache,                     \
            selectionKvBlockTable, selectionKvBlockStatus, selectionMembershipMap,               \
            attentionOut, selectionKvActualSeq, user, nullptr, tiling, &tPipe);                   \
        op.Process();                                                                             \
    } while (0)
#else
#define SFA_OFFLOAD_C16_SELECTION_UPDATE_OP_IMPL(templateClass, tilingdataClass, ...)                 \
    do {                                                                                          \
        using CubeBlockType = typename std::conditional<g_coreType == AscendC::AIC,              \
            BaseApi::SfaOffloadC16MatmulService<__VA_ARGS__>,                       \
            BaseApi::SfaOffloadC16MatmulServiceDummy<__VA_ARGS__>>::type;           \
        using VecBlockType = typename std::conditional<g_coreType == AscendC::AIC,               \
            BaseApi::SfaOffloadC16VectorServiceDummy<__VA_ARGS__>,                  \
            BaseApi::SfaOffloadC16VectorService<__VA_ARGS__>>::type;                \
        templateClass<CubeBlockType, VecBlockType> op;                                            \
        GET_TILING_DATA_WITH_STRUCT(tilingdataClass, tiling_data_in, tiling);                     \
        const tilingdataClass *__restrict tiling_data = &tiling_data_in;                          \
        op.Init(query, key, value, sparseIndices, actualSeqLengthsQuery, actualSeqLengthsKV,      \
            blocktable, queryRope, keyRope, selectionKRope, selectionKvCache,                     \
            selectionKvBlockTable, selectionKvBlockStatus, selectionMembershipMap,               \
            attentionOut, selectionKvActualSeq, user, tiling_data, tiling, &tPipe);               \
        op.Process();                                                                             \
    } while (0)
#endif
#else
#define SFA_OFFLOAD_C16_SELECTION_UPDATE_OP_IMPL(templateClass, tilingdataClass, ...)                 \
    do {                                                                                          \
        templateClass<SfaOffloadC16Type<__VA_ARGS__>> op;                                                   \
        GET_TILING_DATA_WITH_STRUCT(tilingdataClass, tiling_data_in, tiling);                      \
        const tilingdataClass *__restrict tiling_data = &tiling_data_in;                           \
        op.Init(query, key, value, sparseIndices, actualSeqLengthsQuery, actualSeqLengthsKV,       \
            blocktable, queryRope, keyRope, attentionOut, user, tiling_data, tiling, &tPipe);       \
        op.InitSelectionUpdateGlobalTensor(selectionKRope, selectionKvCache,                       \
            selectionKvBlockTable, selectionKvBlockStatus, selectionMembershipMap,                 \
            selectionKvActualSeq, true);                                                           \
        op.Process();                                                                              \
    } while (0)
#endif

template<int FLASH_DECODE, int LAYOUT_T, int KV_LAYOUT_T, int TEMPLATE_MODE, int IS_SPLIT_G>
__global__ __aicore__ void sfa_offload_c16(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
    __gm__ uint8_t *sparseIndices, __gm__ uint8_t *blocktable,
    __gm__ uint8_t *actualSeqLengthsQuery, __gm__ uint8_t *actualSeqLengthsKV,
    __gm__ uint8_t *queryRope, __gm__ uint8_t *keyRope,
    __gm__ uint8_t *selectionKRope, __gm__ uint8_t *selectionKvCache,
    __gm__ uint8_t *selectionKvBlockTable, __gm__ uint8_t *selectionKvBlockStatus,
    __gm__ uint8_t *selectionMembershipMap,
    __gm__ uint8_t *attentionOut, __gm__ uint8_t *selectionKvActualSeq,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    TPipe tPipe;
    __gm__ uint8_t *user = GetUserWorkspace(workspace);

#if (__CCE_AICORE__ == 310)
    constexpr bool pageAttention = KV_LAYOUT_T == SFA_OFFLOAD_C16_LAYOUT_PA_BSND;
    constexpr auto layout = static_cast<SfaOffloadC16LayoutArch35>(LAYOUT_T);
    constexpr auto kvLayout = static_cast<SfaOffloadC16LayoutArch35>(KV_LAYOUT_T);
    constexpr auto templateMode = TEMPLATE_MODE == C_TEMPLATE ?
        SfaOffloadC16TemplateModeArch35::C_TEMPLATE_MODE :
        SfaOffloadC16TemplateModeArch35::V_TEMPLATE_MODE;
    if constexpr (ORIG_DTYPE_QUERY == DT_BF16 && ORIG_DTYPE_KEY == DT_BF16 &&
                  ORIG_DTYPE_ATTENTION_OUT == DT_BF16) {
        SFA_OFFLOAD_C16_SELECTION_UPDATE_OP_IMPL(BaseApi::SfaOffloadC16KernelMla,
            SfaOffloadC16TilingDataMla, bfloat16_t, bfloat16_t, float, bfloat16_t,
            FLASH_DECODE, pageAttention, layout, kvLayout, templateMode, IS_SPLIT_G);
    } else {
        SFA_OFFLOAD_C16_SELECTION_UPDATE_OP_IMPL(BaseApi::SfaOffloadC16KernelMla,
            SfaOffloadC16TilingDataMla, half, half, float, half,
            FLASH_DECODE, pageAttention, layout, kvLayout, templateMode, IS_SPLIT_G);
    }
#else
    if constexpr (ORIG_DTYPE_QUERY == DT_FLOAT16 && ORIG_DTYPE_KEY == DT_FLOAT16 &&
                  ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16) {
        SFA_OFFLOAD_C16_SELECTION_UPDATE_OP_IMPL(SfaOffloadC16Mla, SfaOffloadC16TilingDataMla,
            half, half, half, FLASH_DECODE, static_cast<SfaOffloadC16Layout>(LAYOUT_T),
            static_cast<SfaOffloadC16Layout>(KV_LAYOUT_T), TEMPLATE_MODE);
    } else {
        SFA_OFFLOAD_C16_SELECTION_UPDATE_OP_IMPL(SfaOffloadC16Mla, SfaOffloadC16TilingDataMla,
            bfloat16_t, bfloat16_t, bfloat16_t, FLASH_DECODE, static_cast<SfaOffloadC16Layout>(LAYOUT_T),
            static_cast<SfaOffloadC16Layout>(KV_LAYOUT_T), TEMPLATE_MODE);
    }
#endif
}
