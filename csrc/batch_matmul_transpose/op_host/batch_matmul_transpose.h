#include <iostream>
#include <cstring>
#include <mutex>
#include <tuple>
#include <string>
#include "acl/acl.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_data.h"
#include "common_tiling.h"


namespace bmm_trans {
using namespace pp_matmul;

std::unordered_map<c10::string_view, uint16_t> quantModeMap = {
    {"per_channel_symm", 0},
    {"per_channel_asymm", 1},
    {"per_token_symm", 2},
};

std::unordered_map<c10::string_view, uint16_t> formatModeMap = {
    {"ND", 0},
    {"NZ", 1},
};

std::unordered_map<c10::ScalarType, TensorDType> atType2tensorDType = {
    {at::ScalarType::BFloat16, TensorDType::TENSOR_DTYPE_BF16},
    {at::ScalarType::Half, TensorDType::TENSOR_DTYPE_FLOAT16}};

// batch size -> memory index
constexpr uint32_t MAX_CAPTURE_NUM = 1024;

template <typename MapType>
inline int GetModeVal(const MapType &mode_map, c10::optional<c10::string_view> mode_opt, c10::string_view default_mode,
                      const char *mode_name)
{
    std::string modeStr(mode_name);
    c10::string_view mode_str = mode_opt.value_or(default_mode);
    auto it = mode_map.find(mode_str);
    // if input mode is unsupported, use default value
    TORCH_CHECK(it != mode_map.end(), modeStr, c10::str(": Unsupported mode value ", mode_str));
    return it->second;
}

std::tuple<at::Tensor, uint32_t> batch_matmul_transpose_tiling(const at::Tensor &tensor_a, const at::Tensor &tensor_b, at::Tensor &tensor_c,
                                     c10::optional<c10::string_view> format_mode,
                                     c10::optional<c10::string_view> quant_mode)
{
    TORCH_CHECK(tensor_a.device().type() == c10::DeviceType::PrivateUse1 &&
                tensor_a.device() == tensor_b.device() && tensor_a.device() == tensor_c.device(),
                "batch_matmul_transpose expects tensors on the same NPU device");
    auto tensorAShape = tensor_a.sizes();
    auto tensorBShape = tensor_b.sizes();
    auto tensorCShape = tensor_c.sizes();
    uint32_t n;
    uint32_t block_dim;

    //auto &platform = PlatformInfo::Instance();
    HardwareInfo hwInfo;
    std::map<c10::ScalarType, float> dTypeMap = {{at::ScalarType::Half, 2.0}, {at::ScalarType::BFloat16, 2.0}};

    at::ScalarType aType = tensor_a.scalar_type();
    at::ScalarType bType = tensor_b.scalar_type();
    at::ScalarType cType = tensor_c.scalar_type();
    TORCH_CHECK(aType == bType && bType == cType, "tensor type is not the same");
    TORCH_CHECK((aType == at::ScalarType::BFloat16) || (aType == at::ScalarType::Half),
                "tensor type only support half or bf16");

    TensorFormat formatMode = static_cast<TensorFormat>(GetModeVal(formatModeMap, format_mode, "ND", "format_mode"));
    MatMul::QuantMode quantMode =
        static_cast<MatMul::QuantMode>(GetModeVal(quantModeMap, quant_mode, "per_channel_symm", "quant_mode"));

    TORCH_CHECK(tensorAShape.size() == 3, "batch size is not same between srcTensor and dstTensor");
    if (formatMode == TensorFormat::TENSOR_FORMAT_ND) {
        TORCH_CHECK(tensorBShape.size() == 3, "tensor shape should be dim3 in ND format");
        TORCH_CHECK(tensorAShape[2] == tensorBShape[1], "tensor shape is wrong");
        n = tensorBShape[2];
    } else {
        TORCH_CHECK(tensorBShape.size() == 4, "tensor shape should be dim4 in nz format");
        TORCH_CHECK(tensorAShape[2] == tensorBShape[2], "tensor shape is wrong");
        n = tensorBShape[1] * tensorBShape[3];
    }
    TORCH_CHECK(tensorAShape[1] == tensorBShape[0], "tensor shape is wrong");

    OpShape opShape = {.batchSize = static_cast<uint32_t>(tensorAShape[1]),
                       .m = static_cast<uint32_t>(tensorAShape[0]),
                       .k = static_cast<uint32_t>(tensorAShape[2]),
                       .n = n};
    pp_matmul::PpMatmulTilingData matmulTilingData = {
        .opShape = opShape,
    };
    auto dType = atType2tensorDType[aType];
    MatMulInfo mmInfo = {.batchSize = opShape.batchSize,
                         .m = opShape.m,
                         .k = opShape.k,
                         .n = opShape.n,
                         .dtypeA = dType,
                         .dtypeB = dType,
                         .dtypeC = dType,
                         .formatB = formatMode,
                         .mmType = MatMul::MatMulType::MATMUL_EIN_SUM,
                         .inDtype = dTypeMap[aType],
                         .outDtype = dTypeMap[cType],
                         .quantMode = quantMode};
    GetPpMatmulTiling(mmInfo, hwInfo, block_dim, matmulTilingData);
    host_utils::PpMatmulTilingCheck(matmulTilingData);

    TORCH_CHECK(opShape.m > 0 && opShape.m <= MAX_CAPTURE_NUM,
                "batchIdx is out of range: ", static_cast<int64_t>(opShape.m) - 1);

    // A queued kernel or captured graph may still read its tiling after this
    // call returns. Cache immutable buffers by the complete configuration;
    // never overwrite another invocation's buffer just because M matches.
    using TilingKey = std::tuple<int, uint32_t, uint32_t, uint32_t, uint32_t, int, int, int>;
    const TilingKey key{tensor_a.get_device(), opShape.m, opShape.batchSize, opShape.k, opShape.n,
                        static_cast<int>(aType), static_cast<int>(formatMode), static_cast<int>(quantMode)};
    static std::mutex tiling_mutex;
    static std::map<TilingKey, at::Tensor> tiling_cache;
    std::lock_guard<std::mutex> lock(tiling_mutex);
    auto cached = tiling_cache.find(key);
    if (cached == tiling_cache.end()) {
        const uint32_t tiling_size = sizeof(pp_matmul::PpMatmulTilingData);
        // Upload through PyTorch so pending NPU tasks precede this copy,
        // including writes to a buffer the caching allocator has just reused.
        auto host_tiling = at::empty({tiling_size}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
        std::memcpy(host_tiling.data_ptr(), &matmulTilingData, tiling_size);
        auto tiling_tensor = host_tiling.to(tensor_a.device(), /*non_blocking=*/false, /*copy=*/true);
        cached = tiling_cache.emplace(key, std::move(tiling_tensor)).first;
    }
    return std::make_tuple(cached->second, block_dim);

}

}

