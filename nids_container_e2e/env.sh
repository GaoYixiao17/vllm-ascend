#!/usr/bin/env bash
# env.sh — 容器里 source 此文件即可用 dsa_kv_gather 三算子
#
# 用法：
#   source /path/to/nids_container_e2e/env.sh
#
# 前置：容器里已 source CANN 环境
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh

_NIDS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
_ARCH="$(uname -m)"

# 1. 动态库搜索路径（NIDS 核心 + bridge + tiling + torch lib）
_TORCH_LIB=""
if command -v python3 >/dev/null 2>&1; then
    _TORCH_LIB=$(python3 -c "import torch,os;print(os.path.join(os.path.dirname(torch.__file__),'lib'))" 2>/dev/null || true)
    [[ -n "${_TORCH_LIB}" && ! -d "${_TORCH_LIB}" ]] && _TORCH_LIB=""
fi
if [[ -z "${_TORCH_LIB}" ]]; then
    for _cand in \
        /usr/local/lib/python3.12/site-packages/torch/lib \
        /usr/local/lib/python3.11/site-packages/torch/lib \
        /usr/lib/python3.12/site-packages/torch/lib \
        /usr/lib/python3.11/site-packages/torch/lib; do
        [[ -d "${_cand}" ]] && _TORCH_LIB="${_cand}" && break
    done
fi
export LD_LIBRARY_PATH="${_NIDS_DIR}/lib:${_NIDS_DIR}/vendors/vllm-ascend_transformer/op_impl/ai_core/tbe/op_tiling/lib/linux/${_ARCH}:${LD_LIBRARY_PATH:-}"
if [[ -n "${_TORCH_LIB}" ]]; then
    export LD_LIBRARY_PATH="${_TORCH_LIB}:${LD_LIBRARY_PATH}"
fi
# bridge .so 也在 vendor tiling lib 目录，确保 dlopen 找得到
export LD_LIBRARY_PATH="${_NIDS_DIR}/vendors/vllm-ascend_transformer/op_impl/ai_core/tbe/op_tiling:${LD_LIBRARY_PATH}"
# libcust_opapi.so（含 aclnnGetPutBatch/aclnnSendWait 等 vendor 算子符号）在 op_api/lib。
# op_api_common.h 的 GetOpApiFuncAddr 用 dlopen("libcust_opapi.so") 无路径搜索，
# 必须把这个目录加到 LD_LIBRARY_PATH，否则 dlopen 找不到 → 退回系统 libopapi.so → 报
# "aclnnXxx not in libopapi.so"。
export LD_LIBRARY_PATH="${_NIDS_DIR}/vendors/vllm-ascend_transformer/op_api/lib:${LD_LIBRARY_PATH}"

# 2. Python 模块搜索路径（ub_kv_ops pybind）
export PYTHONPATH="${_NIDS_DIR}/python:${_NIDS_DIR}/test:${PYTHONPATH:-}"

# 3. CANN 自定义算子搜索路径
export ASCEND_CUSTOM_OPP_PATH="${_NIDS_DIR}/vendors/vllm-ascend_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"

# 4. URMA 设备名（按 NPU 实际 EID 改）
export UMC_URMA_DEVICE_NAME="${UMC_URMA_DEVICE_NAME:-udmac0d1e4}"

# 5. 日志级别
export UMC_LOG_DEBUG="${UMC_LOG_DEBUG:-1}"

unset _NIDS_DIR _ARCH _TORCH_LIB

echo "[nids_container_e2e] env configured:"
echo "  LD_LIBRARY_PATH        = ${LD_LIBRARY_PATH}"
echo "  PYTHONPATH             = ${PYTHONPATH}"
echo "  ASCEND_CUSTOM_OPP_PATH = ${ASCEND_CUSTOM_OPP_PATH}"
echo "  UMC_URMA_DEVICE_NAME   = ${UMC_URMA_DEVICE_NAME}"
