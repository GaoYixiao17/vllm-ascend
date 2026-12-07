#!/usr/bin/env bash
# run_e2e.sh —— e2e 启动器模板(规格 §1,2026-12-06)
#
# 运行位置:构建机容器(有 torch/py311 的那个;宿主机 python3 无栈跑不了)。
# 作用:一条命令起 e2e,-u 无缓冲输出实时可见。
#
# 参数面(全部环境变量,不写死):
#   KVIO_E2E_PY       e2e 脚本路径      默认 <repo>/benchmarks/npu_urma_minimal/native_backend_e2e.py
#   KVIO_REPO_ROOT    源码树根          默认脚本位置向上三级
#   KVIO_SERVER       server EID/IP     必填
#   KVIO_CTRL_PORT    控制端口          默认 29761
#   KVIO_LOCAL_EID    本端 EID(--local-ip 注入)
#   KVIO_NPU_ID       NPU 编号(--device 注入)
#   KVIO_URMA_DEV     NPU urma 设备(--urma-device 注入)
#   KVIO_E2E_LIBRARY  libkvio_urma so   默认 ~/kvio-build/libkvio_urma.so
#   KVIO_E2E_KERNEL   kernel.o          默认 ~/kvio-build/kernel.o
#   KVIO_E2E_TRANSPORT  rtp|ctp         默认 rtp
#   KVIO_E2E_PHASE      full|p|d        默认 full。P/D 分离冒烟(ASU 崩溃链规避):
#                                      p = 跑全部写路径后向 server 发 SNAPSHOT
#                                          (server 只存脏页,先查磁盘空间)再退出;
#                                      d = 只跑读路径(gather/GET),server 侧镜像由
#                                          启动时 UMC_RESTORE_IMAGE=1 或 RESTORE 命令
#                                          从 p 轮文件复位。D 轮前需重启 server。
#   KVIO_DEBUG_TP     置 1 时导出 KVIO_DEBUG_TP=1(调试期 TP 日志)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${KVIO_REPO_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"

E2E_PY="${KVIO_E2E_PY:-$REPO_ROOT/benchmarks/npu_urma_minimal/native_backend_e2e.py}"

: "${KVIO_SERVER:?need KVIO_SERVER (server EID or IP)}"
PORT="${KVIO_CTRL_PORT:-29761}"
NPU_ID="${KVIO_NPU_ID:?need KVIO_NPU_ID}"
LOCAL_EID="${KVIO_LOCAL_EID:-}"
URMA_DEV="${KVIO_URMA_DEV:?need KVIO_URMA_DEV}"
LIBRARY="${KVIO_E2E_LIBRARY:-$HOME/kvio-build/libkvio_urma.so}"
KERNEL="${KVIO_E2E_KERNEL:-$HOME/kvio-build/kernel.o}"
TRANSPORT="${KVIO_E2E_TRANSPORT:-rtp}"
PHASE="${KVIO_E2E_PHASE:-full}"
case "$PHASE" in full|p|d) ;; *) echo "KVIO_E2E_PHASE must be full|p|d, got '$PHASE'" >&2; exit 2;; esac

# 1. 清残留:方括号技巧防 pkill 匹配到这条命令自己
pkill -9 -f "[n]ative_backend_e2e" 2>/dev/null || true
sleep 1

# 2. 调试期 TP 日志 + 源码树进 PYTHONPATH
export KVIO_DEBUG_TP="${KVIO_DEBUG_TP:-1}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# 3. -u 不许省:无缓冲,日志实时
LOCAL_ARGS=()
[ -n "$LOCAL_EID" ] && LOCAL_ARGS+=(--local-ip "$LOCAL_EID")

exec python3 -u "$E2E_PY" \
    --bootstrap \
    --server "$KVIO_SERVER" \
    --port "$PORT" \
    --urma-device "$URMA_DEV" \
    --transport "$TRANSPORT" \
    --phase "$PHASE" \
    --device "$NPU_ID" \
    --library "$LIBRARY" \
    --kernel "$KERNEL" \
    "${LOCAL_ARGS[@]}"
