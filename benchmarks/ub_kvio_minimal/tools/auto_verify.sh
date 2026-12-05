#!/usr/bin/env bash
# auto_verify.sh —— 自动实测裁决链:等空闲→部署→e2e→crash 签名增量(规格 §3.2,2026-12-06)
#
# drain 修复验证就靠它(规格书改动八的实测裁定,遗留待办第 1 项)。
# 裁决核心:watch 日志基线之后的增量 grep crash 签名计数 0 且 server 存活 = PASS;
#           server.log 尾部应出现 "teardown: flush-done CQE received"。
#
# 参数面(在 idle_poll / deploy_server / run_e2e 的参数面之上追加):
#   KVIO_IDLE_LOG       idle_poll 输出(必填;等 FREE 标记,最长 6h)
#   KVIO_WATCH_LOG      server 机 crash 签名监控日志(必填,如 /var/log/e2e_watch2.log)
#   KVIO_E2E_TIMEOUT    e2e 超时秒(默认 1200 = 20 分钟)
#   KVIO_E2E_LOG        e2e 日志(默认 /tmp/kvio_auto_e2e.log)
#   KVIO_E2E_RC         e2e rc 文件(默认 /tmp/kvio_auto_e2e.rc)
#   KVIO_RESULT         裁决结果文件(必填;PASS/FAIL + server.log 尾部)
#   其余 KVIO_SERVER/KVIO_NPU_ID/... 由 run_e2e.sh 与 deploy_server.sh 消费
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

IDLE_LOG="${KVIO_IDLE_LOG:?need KVIO_IDLE_LOG}"
WATCH_LOG="${KVIO_WATCH_LOG:?need KVIO_WATCH_LOG}"
RESULT="${KVIO_RESULT:?need KVIO_RESULT (output PASS/FAIL file)}"
E2E_TIMEOUT="${KVIO_E2E_TIMEOUT:-1200}"
E2E_LOG="${KVIO_E2E_LOG:-/tmp/kvio_auto_e2e.log}"
E2E_RC="${KVIO_E2E_RC:-/tmp/kvio_auto_e2e.rc}"
HOST="${KVIO_SERVER_HOST:?need KVIO_SERVER_HOST}"
SSH_CMD="${KVIO_SERVER_SSH:-ssh}"
DEPLOY_DIR="${KVIO_DEPLOY_DIR:-\$HOME/kvio-server}"
PORT="${KVIO_CTRL_PORT:-29761}"

WAIT_MAX_H="${KVIO_FREE_WAIT_H:-6}"

run() { $SSH_CMD "$HOST" "$@"; }

step() { echo "[$(date '+%F %T')] [auto_verify] $*" | tee -a "$RESULT.log"; }

: >"$RESULT"
: >"$RESULT.log"

# ---- 1. 等 idle_poll 的 FREE 标记(最长 6h;poller 到期未 FREE 帮忙重启 poller) ----
step "waiting for FREE marker in $IDLE_LOG (max ${WAIT_MAX_H}h)"
deadline=$(( $(date +%s) + WAIT_MAX_H * 3600 ))
while ! grep -q '^FREE$' "$IDLE_LOG" 2>/dev/null; do
    if grep -q '^TIMEOUT$' "$IDLE_LOG" 2>/dev/null; then
        step "idle_poll gave up; restarting poller"
        bash "$SCRIPT_DIR/idle_poll.sh" &
    fi
    [ "$(date +%s)" -ge "$deadline" ] && { echo "FAIL: no FREE within ${WAIT_MAX_H}h" | tee -a "$RESULT"; exit 1; }
    sleep 60
done
step "FREE marker seen"

# ---- 2. 立即复核(防标记过期);不空闲重启 poller 退出 ----
# 单点复核(util + 端口直查,不等整轮):
NPU_ID="${KVIO_NPU_ID:?need KVIO_NPU_ID}"
NPU_HOST="${KVIO_NPU_HOST:-$HOST}"
NPU_SSH="${KVIO_NPU_SSH:-$SSH_CMD}"
util="$($NPU_SSH "$NPU_HOST" "npu-smi info -t usages -i $NPU_ID 2>/dev/null | grep -i Utilization | head -1")" || util=""
est="$(run "ss -tn state established 2>/dev/null | grep -c ':$PORT '")" || est=1
echo "$util" | grep -qE '[: ]+0([. ]0*)? *%' && [ "${est:-1}" -eq 0 ] || {
    echo "FAIL: re-check not idle (util='$util' est=$est); restart idle_poll" | tee -a "$RESULT"
    bash "$SCRIPT_DIR/idle_poll.sh" &
    exit 1
}
step "idle re-check passed (util=0, no established :$PORT)"

# ---- 3. 部署链推新二进制 ----
step "deploying new server binary"
bash "$SCRIPT_DIR/deploy_server.sh"
step "deploy done"

# ---- 4. watch 日志行数基线 ----
BASE="$(run "wc -l < '$WATCH_LOG' 2>/dev/null")"
BASE="${BASE:-0}"
step "watch log baseline = $BASE lines"

# ---- 5. 容器内跑一轮 e2e(20 分钟超时守护;timeout 加在容器内命令上,宿主 docker exec 的 timeout 杀不干净) ----
step "running e2e (timeout ${E2E_TIMEOUT}s)"
CTR="${KVIO_E2E_CONTAINER:?need KVIO_E2E_CONTAINER}"
rm -f "$E2E_RC"
(
    # timeout INSIDE the container command (2026-12-06 review fix): a host-side
    # timeout only kills the docker exec client; the container's python e2e
    # would keep running, holding the NPU and the server connection.
    if docker exec "$CTR" bash -lc "timeout --signal=KILL '$E2E_TIMEOUT' bash $(printf '%q' "$SCRIPT_DIR/run_e2e.sh")" \
        >"$E2E_LOG" 2>&1; then
        echo 0 >"$E2E_RC"
    else
        echo $? >"$E2E_RC"
    fi
) || true
rc="$(cat "$E2E_RC" 2>/dev/null || echo 99)"
step "e2e rc=$rc (log: $E2E_LOG)"

# ---- 6. 裁决:watch 增量 crash 签名计数 + server 存活 + flush-done ----
INC="$(run "tail -n +$((BASE + 1)) '$WATCH_LOG' 2>/dev/null | grep -cEi 'tp level error|ELR|deactivate dev|unexpected_opcode'")"
INC="${INC:-0}"
step "watch increment crash-signature count = $INC"
ALIVE="$(run "pgrep -c -f 'bin/host[_]server'")"
ALIVE="${ALIVE:-0}"
step "server alive procs = $ALIVE"
TAIL="$(run "tail -n 40 $DEPLOY_DIR/server.log 2>/dev/null")"
FLUSH="$(echo "$TAIL" | grep -c 'teardown: flush-done CQE received' || true)"
E2E_PASS="$(grep -q '"status": "PASS"' "$E2E_LOG" 2>/dev/null && echo 1 || echo 0)"

verdict() {
    {
        echo "verdict: $1"
        echo "time: $(date '+%F %T')"
        echo "watch_increment_signatures: $INC"
        echo "server_alive: $ALIVE"
        echo "e2e_status_pass: $E2E_PASS"
        echo "e2e_rc: $rc"
        echo "flush_done_in_server_log: $FLUSH"
        echo "--- server.log tail ---"
        echo "$TAIL"
    } >>"$RESULT"
}

if [ "$INC" -eq 0 ] && [ "$ALIVE" -ge 1 ]; then
    step "PASS: no crash signatures in watch increment, server survived"
    verdict "PASS"
    exit 0
else
    step "FAIL: crash signatures=$INC alive=$ALIVE"
    verdict "FAIL"
    exit 1
fi
