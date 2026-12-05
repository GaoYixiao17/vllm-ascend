#!/usr/bin/env bash
# log_diff.sh —— 日志基线差分(规格 §7,2026-12-06;跑在 device OS 上)
#
# 取 messages 自基线的增量,按 hccp|urma|ubcore|tp_list|dev_cb|rs_ub|rs_ctx|
# ENODEV|jetty|jfc 过滤输出前 120 行 + dmesg 差分。
# 用途:e2e 复现前 log_base.sh 打基线,失败后看增量——避免在几十万行全量日志里捞。
#
# 参数面:
#   KVIO_LOG_BASE   基线文件(log_base.sh 输出;默认 /tmp/kvio_log_base.txt)
#   KVIO_DIFF_OUT   输出文件(默认 stdout)
#   KVIO_DIFF_HEAD  过滤后输出行数(默认 120)
#   KVIO_MESSAGES   messages 路径(默认 /var/log/messages)
set -euo pipefail

BASE="${KVIO_LOG_BASE:-/tmp/kvio_log_base.txt}"
MSG="${KVIO_MESSAGES:-/var/log/messages}"
HEADN="${KVIO_DIFF_HEAD:-120}"

[ -f "$BASE" ] || { echo "ERROR: no baseline ($BASE); run log_base.sh first"; exit 1; }
BASE_LINES="$(grep '^messages_lines:' "$BASE" | awk '{print $2}')"
BASE_DMESG="$(grep '^dmesg_lines:' "$BASE" | awk '{print $2}')"

if [ -n "${KVIO_DIFF_OUT:-}" ]; then
    OUT_F="$KVIO_DIFF_OUT"
    : >"$OUT_F"
    out() { printf '%s\n' "$*" >>"$OUT_F"; }
    out_stdin() { while IFS= read -r line; do out "$line"; done; }
else
    out() { printf '%s\n' "$*"; }
    out_stdin() { cat; }
fi

# ---- messages 增量(自基线行),过滤后前 HEADN 行 ----
NOW_LINES="$(wc -l <"$MSG" 2>/dev/null || echo 0)"
out "log_diff $(date '+%F %T') baseline=$BASE_LINES now=$NOW_LINES messages=$MSG"
out "---- messages increment (filtered: hccp|urma|ubcore|tp|...) first $HEADN ----"
tail -n +"$((BASE_LINES + 1))" "$MSG" 2>/dev/null \
    | grep -Ei 'hccp|urma|ubcore|tp_list|dev_cb|rs_ub|rs_ctx|ENODEV|jetty|jfc' \
    | head -"$HEADN" | out_stdin

# ---- dmesg 差分(基线快照之后新增的行) ----
out "---- dmesg diff (after baseline snapshot) ----"
CUR_DMESG="$(mktemp)"
dmesg >"$CUR_DMESG" 2>/dev/null || true
BASE_DMESG_F="$BASE.dmesg"
if [ -f "$BASE_DMESG_F" ]; then
    # 基线快照存在:tail 出基线行数之后的当前行(dmesg 环形缓冲可能翻转,
    # 行数比较只是近似;排序差分兜底翻转场景)
    CUR_LINES="$(wc -l <"$CUR_DMESG" 2>/dev/null || echo 0)"
    if [ "$CUR_LINES" -ge "$BASE_DMESG" ]; then
        tail -n +"$((BASE_DMESG + 1))" "$CUR_DMESG" | head -"$HEADN" | out_stdin
    else
        # 环形缓冲翻转:排序差分(只出现在当前快照里的行)
        comm -13 <(sort "$BASE_DMESG_F") <(sort "$CUR_DMESG") | head -"$HEADN" | out_stdin
    fi
else
    tail -"$HEADN" "$CUR_DMESG" | out_stdin
fi
rm -f "$CUR_DMESG"
out "---- end of diff ----"
