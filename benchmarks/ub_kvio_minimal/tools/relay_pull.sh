#!/usr/bin/env bash
# relay_pull.sh —— 无 scp 通道的文件下行(规格 §4,2026-12-06)
#
# 功能:目标机 gzip -9c | base64 包上 BEGIN/END 标记行 → 拉回 → 按 marker 截取
#       blob → base64 -d | gunzip 落盘。SHA256 校验,截断报错退出不落半个文件。
#
# 参数面:
#   KVIO_RELAY_HOST   中转节点 ssh 目标(必填)
#   KVIO_RELAY_SSH    中转 ssh 前缀(默认 ssh)
#   KVIO_REMOTE_HOST  目标机 ssh 目标(必填;从中转可达)
#   KVIO_REMOTE_PATH  目标机文件路径(必填)
#   KVIO_LOCAL_OUT    本地落盘路径(必填)
#   KVIO_SSH_PORT     ssh 端口(默认 22)
set -euo pipefail

RELAY_HOST="${KVIO_RELAY_HOST:?need KVIO_RELAY_HOST}"
RELAY_SSH="${KVIO_RELAY_SSH:-ssh}"
REMOTE_HOST="${KVIO_REMOTE_HOST:?need KVIO_REMOTE_HOST}"
REMOTE_PATH="${KVIO_REMOTE_PATH:?need KVIO_REMOTE_PATH}"
OUT="${KVIO_LOCAL_OUT:?need KVIO_LOCAL_OUT}"
PORT="${KVIO_SSH_PORT:-22}"

run_relay() { $RELAY_SSH -p "$PORT" "$RELAY_HOST" "$@"; }

# 目标机侧:gzip+base64,包 BEGIN/END 标记
BLOB="$(run_relay "$RELAY_SSH -p $PORT '$REMOTE_HOST' \"gzip -9c '$REMOTE_PATH' | base64 -w0\"" 2>/dev/null || true)"
[ -n "$BLOB" ] || { echo "ERROR: relay pull: no data from $REMOTE_HOST:$REMOTE_PATH"; exit 1; }

# 按 marker 截取(没有 marker 的裸输出也接受,但要求纯 base64)
if echo "$BLOB" | grep -q '^BEGIN_KVIO_BLOB$'; then
    PAYLOAD="$(echo "$BLOB" | sed -n '/^BEGIN_KVIO_BLOB$/,/^END_KVIO_BLOB$/p' | grep -v '^BEGIN\|^END')"
else
    PAYLOAD="$(echo "$BLOB" | tr -d '\r\n ')"
fi
[ -n "$PAYLOAD" ] || { echo "ERROR: empty payload after marker cut"; exit 1; }

# 落盘(临时文件先落,校验过再换名,防半个文件)
TMP_OUT="$OUT.relay_partial.$$"
echo "$PAYLOAD" | base64 -d | gunzip >"$TMP_OUT" 2>/dev/null || { echo "ERROR: base64/gunzip decode failed (truncated blob?)"; rm -f "$TMP_OUT"; exit 1; }

# 远端 sha256(gzip 内容哈希)对拍
REMOTE_SHA="$(run_relay "$RELAY_SSH -p $PORT '$REMOTE_HOST' \"sha256sum '$REMOTE_PATH'\"" 2>/dev/null | awk '{print $1}')"
LOCAL_SHA="$(sha256sum "$TMP_OUT" | awk '{print $1}')"
[ "$REMOTE_SHA" = "$LOCAL_SHA" ] || { echo "ERROR: sha mismatch (remote $REMOTE_SHA local $LOCAL_SHA)"; rm -f "$TMP_OUT"; exit 1; }

mv "$TMP_OUT" "$OUT"
echo "[relay_pull] DONE: $REMOTE_HOST:$REMOTE_PATH -> $OUT ($REMOTE_SHA)"
