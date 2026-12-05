#!/usr/bin/env bash
# relay_push.sh —— 无 scp 通道的文件上行(规格 §4,2026-12-06)
#
# 约束背景:中转节点 sshd 可能没有 scp 子系统,文件只能走命令通道。
# 流程:本地 base64 -w0(必须 -w0,默认 76 列换行会截断)→ 30000 字节分块 →
#       逐块经命令通道上行追加到中转临时文件 → 中转 base64 -d 还原 →
#       校验字节数 → 经管道下行到目标机最终路径。
# 全程 SHA256 两端校验,任何一步失败立即退出。
#
# 参数面:
#   KVIO_RELAY_HOST   中转节点 ssh 目标(必填)
#   KVIO_RELAY_SSH    中转 ssh 前缀(默认 ssh)
#   KVIO_FINAL_HOST   目标机 ssh 目标(必填;从中转可达)
#   KVIO_FINAL_PATH   目标机最终路径(必填)
#   KVIO_SSH_PORT     ssh 端口(默认 22)
#   KVIO_CHUNK        base64 分块字节(默认 30000)
# 用法: bash relay_push.sh <本地文件>
set -euo pipefail

FILE="${1:?usage: relay_push.sh <local-file>}"
RELAY_HOST="${KVIO_RELAY_HOST:?need KVIO_RELAY_HOST}"
RELAY_SSH="${KVIO_RELAY_SSH:-ssh}"
FINAL_HOST="${KVIO_FINAL_HOST:?need KVIO_FINAL_HOST}"
FINAL_PATH="${KVIO_FINAL_PATH:?need KVIO_FINAL_PATH}"
PORT="${KVIO_SSH_PORT:-22}"
CHUNK="${KVIO_CHUNK:-30000}"

[ -f "$FILE" ] || { echo "ERROR: no such file: $FILE"; exit 1; }
LOCAL_SHA="$(sha256sum "$FILE" | awk '{print $1}')"
LOCAL_BYTES="$(stat -c %s "$FILE")"
echo "[relay_push] $FILE ($LOCAL_BYTES bytes, sha256 $LOCAL_SHA) -> $FINAL_HOST:$FINAL_PATH via $RELAY_HOST"

TMP="/tmp/kvio_relay_$$"
run_relay() { $RELAY_SSH -p "$PORT" "$RELAY_HOST" "$@"; }

# 中转侧准备临时文件
run_relay "rm -f $TMP $TMP.b64 && touch $TMP.b64" || { echo "ERROR: relay unreachable"; exit 1; }

# 分块上行(base64 -w0;引号简单,逐块追加)
TOTAL="$LOCAL_BYTES"
OFF=0
while [ "$OFF" -lt "$TOTAL" ]; do
    COUNT="$CHUNK"
    REMAIN=$((TOTAL - OFF))
    [ "$COUNT" -gt "$REMAIN" ] && COUNT="$REMAIN"
    dd if="$FILE" bs=1 skip="$OFF" count="$COUNT" status=none 2>/dev/null \
        | base64 -w0 > "/tmp/kvio_relay_part_$$"
    PART="$(cat "/tmp/kvio_relay_part_$$")"
    run_relay "printf '%s' '$PART' >> $TMP.b64" || { echo "ERROR: chunk upload failed at offset $OFF"; run_relay "rm -f $TMP.b64"; exit 1; }
    OFF=$((OFF + COUNT))
    echo "[relay_push]   uploaded $OFF / $TOTAL bytes"
done
rm -f "/tmp/kvio_relay_part_$$"

# 中转侧还原 + 字节数校验
RELAY_SIZE="$(run_relay "base64 -d $TMP.b64 > $TMP && stat -c %s $TMP")"
[ "$RELAY_SIZE" = "$LOCAL_BYTES" ] || { echo "ERROR: relay bytes mismatch ($RELAY_SIZE != $LOCAL_BYTES)"; run_relay "rm -f $TMP $TMP.b64"; exit 1; }
RELAY_SHA="$(run_relay "sha256sum $TMP" | awk '{print $1}')"
[ "$RELAY_SHA" = "$LOCAL_SHA" ] || { echo "ERROR: relay sha mismatch"; run_relay "rm -f $TMP $TMP.b64"; exit 1; }
echo "[relay_push] relay side verified ($RELAY_SHA)"

# 经管道下行到目标机最终路径(命令通道内 cat 落盘)
run_relay "cat $TMP" | $RELAY_SSH -p "$PORT" "$FINAL_HOST" "cat > '$FINAL_PATH'" || {
    echo "ERROR: final hop failed"; run_relay "rm -f $TMP $TMP.b64"; exit 1; }

# 目标机终验:经中转跳查目标机 sha256(嵌套远端命令引号两层,保持简单形态)
FINAL_SHA="$(run_relay "$RELAY_SSH -p $PORT '$FINAL_HOST' \"sha256sum '$FINAL_PATH'\" | awk '{print \$1}'")"
[ "$FINAL_SHA" = "$LOCAL_SHA" ] || { echo "ERROR: final sha mismatch ($FINAL_SHA != $LOCAL_SHA)"; exit 1; }
run_relay "rm -f $TMP $TMP.b64"
echo "[relay_push] DONE: $FINAL_HOST:$FINAL_PATH sha256=$FINAL_SHA"
