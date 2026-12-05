#!/usr/bin/env bash
# idle_poll.sh —— 空闲守望(规格 §3.1,2026-12-06)
#
# 正确判据(踩过坑,别改):
#   - 常驻进程(app_data/diagnose_server 之类)永远在跑,不当忙碌信号;
#   - 真实空闲 = npu-smi 的 Utilization == 0 且 server 机端口无 ESTABLISHED 连接;
#   - 连续 3 轮干净(每轮 5 分钟)才输出 FREE;30 轮上限。
#
# 参数面:
#   KVIO_SERVER_HOST   server 机 ssh 目标(必填)
#   KVIO_SERVER_SSH    ssh 前缀(默认 ssh)
#   KVIO_NPU_HOST      npu-smi 所在机器(默认同 KVIO_SERVER_HOST)
#   KVIO_NPU_SSH       npu 侧 ssh 前缀(默认同 KVIO_SERVER_SSH)
#   KVIO_NPU_ID        NPU 编号(必填)
#   KVIO_CTRL_PORT     控制端口(默认 29761)
#   KVIO_IDLE_LOG      输出日志文件(必填,FREE 标记写给 auto_verify.sh)
#   KVIO_IDLE_ROUNDS   总轮数上限(默认 30)
#   KVIO_IDLE_NEED     连续干净轮数(默认 3)
#   KVIO_ROUND_SEC     每轮间隔秒(默认 300)
set -euo pipefail

HOST="${KVIO_SERVER_HOST:?need KVIO_SERVER_HOST}"
SSH_CMD="${KVIO_SERVER_SSH:-ssh}"
NPU_HOST="${KVIO_NPU_HOST:-$HOST}"
NPU_SSH="${KVIO_NPU_SSH:-$SSH_CMD}"
NPU_ID="${KVIO_NPU_ID:?need KVIO_NPU_ID}"
PORT="${KVIO_CTRL_PORT:-29761}"
LOG="${KVIO_IDLE_LOG:?need KVIO_IDLE_LOG (FREE marker file for auto_verify.sh)}"
ROUNDS="${KVIO_IDLE_ROUNDS:-30}"
NEED="${KVIO_IDLE_NEED:-3}"
ROUND_SEC="${KVIO_ROUND_SEC:-300}"

run_srv() { $SSH_CMD "$HOST" "$@"; }
run_npu() { $NPU_SSH "$NPU_HOST" "$@"; }

is_idle() {
    # 空闲判据 1:NPU util == 0(不拿进程名当忙碌信号)
    local util
    util="$(run_npu "npu-smi info -t usages -i $NPU_ID 2>/dev/null | grep -i Utilization | head -1")" || util=""
    echo "$util" | grep -qE '[: ]+0([. ]0*)? *%' || {
        echo "  busy: $util" >>"$LOG"; return 1; }
    # 空闲判据 2:server 端口无 ESTABLISHED(UB 地址不可 ping,判活用端口)
    local est
    est="$(run_srv "ss -tn state established 2>/dev/null | grep -c ':$PORT '")" || est=0
    [ "${est:-0}" -eq 0 ] || { echo "  busy: $est established on :$PORT" >>"$LOG"; return 1; }
    return 0
}

: >"$LOG"
echo "[idle_poll] start $(date '+%F %T') host=$HOST npu_host=$NPU_HOST npu=$NPU_ID port=$PORT" >>"$LOG"
clean=0
for r in $(seq 1 "$ROUNDS"); do
    ts="$(date '+%F %T')"
    if is_idle; then
        clean=$((clean + 1))
        echo "[$ts] round $r/$ROUNDS idle (clean $clean/$NEED)" >>"$LOG"
        if [ "$clean" -ge "$NEED" ]; then
            echo "FREE" >>"$LOG"
            echo "[idle_poll] FREE at $ts" >&2
            exit 0
        fi
    else
        clean=0
        echo "[$ts] round $r/$ROUNDS busy, reset" >>"$LOG"
    fi
    sleep "$ROUND_SEC"
done
echo "TIMEOUT" >>"$LOG"
echo "[idle_poll] gave up after $ROUNDS rounds" >&2
exit 1
