#!/usr/bin/env bash
# deploy_server.sh —— 一键部署:推送→校验→换血→重启→端口存活(规格 §2,2026-12-06)
#
# 运行位置:能同时摸到构建产物和目标 server 的机器。
# 每步失败即退出(set -e + 显式 check)。
#
# 参数面:
#   KVIO_SERVER_HOST   server 机 ssh 目标(必填,如 root@10.0.0.3)
#   KVIO_SERVER_SSH    ssh 命令前缀(默认 ssh;可加 -p/-i/包装密码)
#   KVIO_LOCAL_BIN     本地新二进制(默认 <repo>/kvio-build 目录下搜 host_server)
#   KVIO_DEPLOY_DIR    目标机部署目录(默认 ~/kvio-server)
#   KVIO_URMA_DEV      server 侧 urma 设备(默认 udma1)
#   KVIO_CTRL_PORT     控制端口(默认 29761)
#   KVIO_CONFIG        server 配置 yaml(默认部署目录下 config.yaml)
#   KVIO_RELAY_HOST    无 scp 时走 relay_push.sh 的中转节点(见 §4)
#   KVIO_SSH_PORT      relay 通道专用 ssh 端口(默认 22)
# 说明:scp 存在则直接推;探测失败(中转节点 sshd 无 scp 子系统)自动转
#       relay_push.sh(base64 分块通道)。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

HOST="${KVIO_SERVER_HOST:?need KVIO_SERVER_HOST (e.g. root@10.0.0.3)}"
SSH_CMD="${KVIO_SERVER_SSH:-ssh}"
DEPLOY_DIR="${KVIO_DEPLOY_DIR:-\$HOME/kvio-server}"
URMA_DEV="${KVIO_URMA_DEV:-udma1}"
PORT="${KVIO_CTRL_PORT:-29761}"
CONFIG="${KVIO_CONFIG:-./config.yaml}"
SSH_PORT="${KVIO_SSH_PORT:-22}"

# 本地二进制定位:显式 > 构建目录默认
BIN="${KVIO_LOCAL_BIN:-}"
if [ -z "$BIN" ]; then
    for c in "$HOME/kvio-build/host_server" \
             "$SCRIPT_DIR/../../../kvio-build/host_server"; do
        [ -x "$c" ] && BIN="$c" && break
    done
fi
[ -n "$BIN" ] && [ -x "$BIN" ] || { echo "ERROR: no local host_server binary (set KVIO_LOCAL_BIN)"; exit 1; }

LOCAL_SHA="$(sha256sum "$BIN" | awk '{print $1}')"
echo "[deploy] local bin: $BIN  sha256: $LOCAL_SHA"

# 远端命令统一走这个;复杂引号命令由调用方保证简单(规格 §8.3)
run()  { $SSH_CMD "$HOST" "$@"; }
push_file() {
    # 优先 scp;探测失败转 relay 通道
    if $SSH_CMD "$HOST" true 2>/dev/null && scp -P "$SSH_PORT" "$BIN" "$HOST:$DEPLOY_DIR/bin/host_server.new" 2>/dev/null; then
        return 0
    fi
    echo "[deploy] scp unavailable (relay sshd without scp subsystem?) — switching to relay_push.sh"
    KVIO_RELAY_HOST="${KVIO_RELAY_HOST:?relay path needs KVIO_RELAY_HOST}" \
    KVIO_FINAL_HOST="$HOST" \
    KVIO_FINAL_PATH="$DEPLOY_DIR/bin/host_server.new" \
    KVIO_SSH_PORT="$SSH_PORT" \
        bash "$SCRIPT_DIR/relay_push.sh" "$BIN"
}

# ---- 1. 推送新二进制 ----
push_file

# ---- 2. 校验 sha256 ----
REMOTE_SHA="$(run "sha256sum $DEPLOY_DIR/bin/host_server.new 2>/dev/null | awk '{print \$1}'")"
[ "$REMOTE_SHA" = "$LOCAL_SHA" ] || { echo "ERROR: sha256 mismatch (local $LOCAL_SHA remote $REMOTE_SHA)"; exit 1; }
echo "[deploy] sha256 verified"

# ---- 3. 停旧进程(方括号防自匹配) ----
run "pkill -f 'bin/host[_]server'" 2>/dev/null || true
sleep 1

# ---- 4. 换血 + 日志轮转 ----
run "cd $DEPLOY_DIR && mv bin/host_server.new bin/host_server && chmod +x bin/host_server && \
     { [ -f server.log ] && mv server.log server.log.old || true; }"
echo "[deploy] binary swapped, old log rotated"

# ---- 5. 重启 ----
run "cd $DEPLOY_DIR && nohup ./run_server.sh $URMA_DEV :: $PORT $CONFIG > server.log 2>&1 < /dev/null &"

# ---- 6. 端口存活轮询(UB 地址不可 ping,判活用端口) ----
for i in $(seq 1 30); do
    LISTENING="$(run "ss -tln | grep -c ':$PORT '")"
    [ "$LISTENING" -ge 1 ] && break
    sleep 2
done
[ "${LISTENING:-0}" -ge 1 ] || { echo "ERROR: port $PORT not listening after 60s"; exit 1; }
echo "[deploy] port $PORT listening"

# 编译时间戳:换血后必查(确认跑的是新二进制)
run "strings $DEPLOY_DIR/bin/host_server | grep 'compiled' | head -1" || true
echo "[deploy] DONE"
