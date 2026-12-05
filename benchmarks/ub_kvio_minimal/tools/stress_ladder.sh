#!/usr/bin/env bash
# stress_ladder.sh —— 梯度压测(规格 §5,2026-12-06)
#
# 按 gather 轮数梯度 45/500/2000/8000 逐级跑 e2e,每级独立超时守护
# (300/900/1800/3600 秒),KVIO_E2E_GATHERS 注入轮数;每级记录 rc/耗时/
# 结果到独立日志;某级失败/超时仍继续下一级(收集不同量级行为,特别是
# 大累计产量跨过 SQ 4096 后的行为——SQ 环几何修复的硬件回归项)。
# timeout 加在容器内命令上(宿主 docker exec 的 timeout 杀不干净容器内子进程)。
#
# 参数面(run_e2e.sh 全套 + 下列):
#   KVIO_E2E_CONTAINER  构建机容器名(必填)
#   KVIO_LADDER         轮数序列(默认 "45 500 2000 8000")
#   KVIO_LADDER_DIR     输出目录(默认 /tmp/kvio_ladder)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CTR="${KVIO_E2E_CONTAINER:?need KVIO_E2E_CONTAINER}"
LADDER="${KVIO_LADDER:-45 500 2000 8000}"
OUTDIR="${KVIO_LADDER_DIR:-/tmp/kvio_ladder}"

# 每级超时(秒),按索引对应默认序列;KVIO_LADDER_TIMEOUTS 可整体覆盖
DEFAULT_TIMEOUTS="300 900 1800 3600"
TIMEOUTS="${KVIO_LADDER_TIMEOUTS:-$DEFAULT_TIMEOUTS}"

timeout_for() {
    local idx="$1" i=0 t
    for t in $TIMEOUTS; do
        i=$((i + 1))
        [ "$i" -eq "$idx" ] && { echo "$t"; return; }
    done
    echo 3600   # 超出序列的级别给最大档
}

mkdir -p "$OUTDIR"
idx=0
for g in $LADDER; do
    idx=$((idx + 1))
    T="$(timeout_for "$idx")"
    LOG="$OUTDIR/ladder_${g}.log"
    RC="$OUTDIR/ladder_${g}.rc"
    ST="$OUTDIR/ladder_${g}.status"
    echo "[stress_ladder] level $idx: gathers=$g timeout=${T}s -> $LOG"
    START="$(date +%s)"
    (
        # timeout INSIDE the container command (2026-12-06 review fix):
        # killing the docker exec client on the host leaves the container's
        # python e2e running — it keeps the NPU and the server connection
        # and poisons the next level. timeout(1) is coreutils, present in
        # the py311 container image.
        if docker exec "$CTR" bash -lc "KVIO_E2E_GATHERS='$g' timeout --signal=KILL '$T' bash $(printf '%q' "$SCRIPT_DIR/run_e2e.sh")" \
            >"$LOG" 2>&1; then
            echo 0 >"$RC"
        else
            echo $? >"$RC"
        fi
    ) || true
    END="$(date +%s)"
    rc="$(cat "$RC" 2>/dev/null || echo 99)"
    pass="$(grep -q '"status": "PASS"' "$LOG" 2>/dev/null && echo PASS || echo FAIL)"
    err="$(grep -oE "error code -?[0-9]+" "$LOG" 2>/dev/null | tail -1 || true)"
    {
        echo "gathers: $g"
        echo "timeout: ${T}s"
        echo "rc: $rc"
        echo "elapsed: $((END - START))s"
        echo "status: $pass"
        echo "last_error: ${err:-none}"
        echo "timestamp: $(date '+%F %T')"
    } >"$ST"
    echo "[stress_ladder] level $idx done: $pass (rc=$rc ${err:+$err} $((END - START))s)"
    # 失败/超时仍继续下一级:收集不同量级行为
done
echo "[stress_ladder] all levels complete; summaries in $OUTDIR/ladder_*.status"
