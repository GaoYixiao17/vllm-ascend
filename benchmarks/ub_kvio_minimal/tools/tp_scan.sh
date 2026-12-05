#!/usr/bin/env bash
# tp_scan.sh —— TP 索引扫描(规格 §6.1,2026-12-06)
#
# 遍历 UMC_TP_INDEX(含 0,1,2,3,63,64,100,124,125,126 这类边界值)跑短 e2e,
# 每轮从日志抓 rtp_import_tpn、错误码、status,汇总写 summary 文件——
# 回答"128 个可见 TP 里哪个真正出补全"。
#
# 参数面(run_e2e.sh 全套 + 下列):
#   KVIO_TP_INDEXES   待扫索引序列(默认边界集)
#   KVIO_SCAN_DIR     输出目录(默认 /tmp/kvio_tp_scan)
#   KVIO_E2E_CONTAINER 构建机容器名(必填)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CTR="${KVIO_E2E_CONTAINER:?need KVIO_E2E_CONTAINER}"
INDEXES="${KVIO_TP_INDEXES:-0 1 2 3 63 64 100 124 125 126}"
OUTDIR="${KVIO_SCAN_DIR:-/tmp/kvio_tp_scan}"
TIMEOUT="${KVIO_SCAN_TIMEOUT:-600}"

mkdir -p "$OUTDIR"
SUMMARY="$OUTDIR/summary.txt"
echo "tp_scan $(date '+%F %T'): indexes=$INDEXES" >"$SUMMARY"
printf "%-6s %-12s %-18s %s\n" "index" "status" "tpn" "last_error" >>"$SUMMARY"

for i in $INDEXES; do
    LOG="$OUTDIR/idx_${i}.log"
    echo "[tp_scan] UMC_TP_INDEX=$i"
    (
        # timeout INSIDE the container command (same 2026-12-06 review fix as
        # stress_ladder/auto_verify: a host-side timeout kills only the
        # docker exec client, never the container's python e2e).
        docker exec "$CTR" bash -lc "UMC_TP_INDEX='$i' timeout --signal=KILL '$TIMEOUT' bash $(printf '%q' "$SCRIPT_DIR/run_e2e.sh")" \
            >"$LOG" 2>&1 && echo 0 || echo $?
    ) >/dev/null 2>&1 || true
    st="$(grep -q '"status": "PASS"' "$LOG" 2>/dev/null && echo PASS || echo FAIL)"
    tpn="$(grep -o "rtp_import_tpn=[0-9]*" "$LOG" 2>/dev/null | tail -1 || echo rtp_import_tpn=NA)"
    err="$(grep -oE "error code -?[0-9]+" "$LOG" 2>/dev/null | tail -1 || true)"
    printf "%-6s %-12s %-18s %s\n" "$i" "$st" "$tpn" "${err:-none}" >>"$SUMMARY"
done
echo "[tp_scan] complete: $SUMMARY"
cat "$SUMMARY"
