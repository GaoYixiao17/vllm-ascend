#!/usr/bin/env bash
# install.sh — 容器里一键安装 NIDS e2e 部署包
#
# 把当前包内的 .so 安装到系统路径，让 CANN runtime / torch 能自动发现。
# 不需要 root 时用 ASCEND_CUSTOM_OPP_PATH（env.sh 已配），需要全局可用时跑此脚本。
#
# 用法：
#   tar xzf nids_container_e2e.tar.gz
#   cd nids_container_e2e
#   bash install.sh [--prefix /usr/local]   # 默认 /usr/local
#   source env.sh                           # 配环境变量

set -euo pipefail

PREFIX="/usr/local"
[[ "${1:-}" == "--prefix" ]] && PREFIX="${2:-/usr/local}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ARCH="$(uname -m)"

echo "=== NIDS e2e install ==="
echo "  prefix = ${PREFIX}"
echo "  source = ${SCRIPT_DIR}"
echo ""

# 需要 root 权限写 /usr/local
if [[ "${PREFIX}" == /* ]] && [[ ! -w "${PREFIX}" ]]; then
    if [[ "$(id -u)" -ne 0 ]]; then
        echo "ERROR: 写 ${PREFIX} 需要 root，请 sudo 运行或用 --prefix ~/"
        exit 1
    fi
fi

# 1. 安装 .so 到 ${PREFIX}/lib
# 先删旧的 soname 家族（libumc.so* / libumc_kv.so*），避免旧实体文件残留导致
# ldconfig 仍指向旧 .so（cp -f 只覆盖同名，不删 .so.0/.so.0.1.0）。
mkdir -p "${PREFIX}/lib"
rm -f "${PREFIX}/lib/libumc.so"* "${PREFIX}/lib/libumc_kv.so"*
for _so in libumc.so libumc_kv.so libub_resource_bridge.so libub_init_bridge.so libcust_opmaster_rt2.0.so; do
    # 拷完整 soname 家族（包内 lib/ 含 libumc.so / .so.0 / .so.0.1.0）
    if [[ -e "${SCRIPT_DIR}/lib/${_so}" ]]; then
        cp -a "${SCRIPT_DIR}/lib/${_so}"* "${PREFIX}/lib/" 2>/dev/null || \
            cp -f "${SCRIPT_DIR}/lib/${_so}" "${PREFIX}/lib/"
        echo "  [OK] lib/${_so} -> ${PREFIX}/lib/"
    fi
done

# 2. 安装 vendor 算子包到 CANN 自定义算子目录
_CANN_OPP="${ASCEND_OPP_PATH:-/usr/local/Ascend/ascend-toolkit/latest/opp}"
_VENDOR_DEST="${_CANN_OPP}/vendors"
if [[ -d "${_CANN_OPP}" ]] || mkdir -p "${_CANN_OPP}/vendors" 2>/dev/null; then
    if [[ -d "${_CANN_OPP}" ]]; then
        mkdir -p "${_VENDOR_DEST}"
        cp -a "${SCRIPT_DIR}/vendors/vllm-ascend_transformer" "${_VENDOR_DEST}/"
        echo "  [OK] vendors/vllm-ascend_transformer -> ${_VENDOR_DEST}/"
    else
        echo "  [SKIP] CANN OPP 目录不存在，用 env.sh 的 ASCEND_CUSTOM_OPP_PATH 即可"
    fi
else
    echo "  [SKIP] 无法写入 CANN OPP 目录，用 env.sh 的 ASCEND_CUSTOM_OPP_PATH 即可"
fi

# 3. ldconfig
if command -v ldconfig >/dev/null 2>&1; then
    ldconfig 2>/dev/null || true
fi

echo ""
echo "=== Install done ==="
echo ""
echo "  方式 1（推荐，不污染系统目录）:"
echo "    source ${SCRIPT_DIR}/env.sh"
echo ""
echo "  方式 2（已 install 到系统目录）:"
echo "    export LD_LIBRARY_PATH=${PREFIX}/lib:\${LD_LIBRARY_PATH}"
echo "    export PYTHONPATH=${SCRIPT_DIR}/python:${SCRIPT_DIR}/test:\${PYTHONPATH}"
echo ""
echo "  验证（运行时必需）:"
echo "    python3 -c \"import ub_kv_ops; print('ub_kv_ops OK')\""
echo "    python3 -c \"import ub_kvio_ext; print('ub_kvio_ext OK')\""
echo ""
echo "  验证（测试可选，需完整 torch_npu + CANN 环境）:"
echo "    python3 -c \"import dsa_kv_gather_test; print('test ext OK')\""
echo "    # 若报 undefined symbol / ABI 错误，属环境差异，不影响算子运行"
