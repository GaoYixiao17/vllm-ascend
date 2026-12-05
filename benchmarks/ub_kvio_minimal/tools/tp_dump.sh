#!/usr/bin/env bash
# tp_dump.sh —— urma_admin TP 表快照(规格 §6.2,2026-12-06;跑在 device OS 上)
#
# 对 /dev/ 下每个 udma 设备:urma_admin show dev <d> tp,过滤
# tp_cnt|ref_cnt|eid|state;附带 dmesg 里 ub/urma/tp 相关尾部行。
# 用于前后对比 TP 残留量。
#
# 参数面:
#   KVIO_DUMP_DEVICES  设备名列表(默认自动枚举 /dev/udma*)
#   KVIO_DUMP_DMESG    dmesg 尾部行数(默认 60)
#   KVIO_DUMP_OUT      输出文件(默认 stdout;给路径则写文件)
set -euo pipefail

DEVICES="${KVIO_DUMP_DEVICES:-}"
if [ -z "$DEVICES" ]; then
    # 枚举 udma 设备(/dev/ 名,排序去重)
    DEVICES="$(ls /dev/ | grep -o 'udma[0-9a-z]*' | sort -u)"
fi
DMESG_LINES="${KVIO_DUMP_DMESG:-60}"

out() {
    if [ -n "${KVIO_DUMP_OUT:-}" ]; then
        printf '%s\n' "$*" >>"$KVIO_DUMP_OUT"
    else
        printf '%s\n' "$*"
    fi
}
[ -n "${KVIO_DUMP_OUT:-}" ] && : >"$KVIO_DUMP_OUT"

out "tp_dump $(date '+%F %T') devices=[$DEVICES]"
for d in $DEVICES; do
    out "---- device $d: urma_admin show dev $d tp (filtered) ----"
    urma_admin show dev "$d" tp 2>/dev/null | grep -E 'tp_cnt|ref_cnt|eid|state' || out "(no tp entries or urma_admin failed)"
done
out "---- dmesg tail (ub/urma/tp) ----"
dmesg 2>/dev/null | grep -Ei 'ub/|urma|ubcore|tp_list|dev_cb|rs_ub|rs_ctx|ENODEV|jetty|jfc' | tail -"$DMESG_LINES" || out "(dmesg empty or filtered to nothing)"
# 注意:urma_admin 没有删除 TP 的命令;残留治理走文档系阶梯
# (模块自调 ubcore_delete_tpid_for_uobj > 残留自愈 > 设备 unregister 软复位 > 重启)
