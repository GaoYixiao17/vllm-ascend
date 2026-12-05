#!/usr/bin/env bash
# log_base.sh —— 日志基线记录(规格 §7,2026-12-06;跑在 device OS 上)
#
# 记录 /var/log/messages 行数 + dmesg 全量快照 + 时间戳。
# 输出一个基线文件,log_diff.sh 用它做增量。
#
# 参数面:
#   KVIO_LOG_BASE   基线文件路径(默认 /tmp/kvio_log_base.txt)
#   KVIO_MESSAGES   messages 路径(默认 /var/log/messages)
set -euo pipefail

BASE="${KVIO_LOG_BASE:-/tmp/kvio_log_base.txt}"
MSG="${KVIO_MESSAGES:-/var/log/messages}"

LINES="$(wc -l <"$MSG" 2>/dev/null || echo 0)"
TS="$(date '+%F %T.%N')"
{
    echo "timestamp: $TS"
    echo "messages: $MSG"
    echo "messages_lines: $LINES"
} >"$BASE"

# dmesg 全量快照(基线侧存全量,diff 侧只需要行数与内容尾部)
dmesg >"$BASE.dmesg" 2>/dev/null || true
DMESG_LINES="$(wc -l <"$BASE.dmesg" 2>/dev/null || echo 0)"
echo "dmesg_lines: $DMESG_LINES" >>"$BASE"

echo "[log_base] baseline written: $BASE (messages=$LINES lines, dmesg=$DMESG_LINES lines, at $TS)"
