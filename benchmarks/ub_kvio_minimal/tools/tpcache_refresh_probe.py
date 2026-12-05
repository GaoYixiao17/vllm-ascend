#!/usr/bin/env python3
"""tpcache_refresh_probe.py —— TP 缓存失效探针(规格 §6.3,2026-12-06)

走 OOB 线协议,不依赖 server 机 SSH。三步:
  1. baseline:新连接 announce EID + 查 DESC,拿到 server 缓存的 TP handle;
  2. invalidate:发一个故意失败的 IMPORT(合法五元组字段形状 + 不可能的
     jetty id/token)——host_server.c 把 urma_import_jetty_ex 失败视作悬垂
     TP,触发 tp_cache_invalidate(server 里唯一清缓存的路径);
  3. after:再次 announce + DESC。判读:
       新 handle   = 缓存已刷新(invalidate 生效)
       ERROR tp query failed = 重查询 ENOMEM(TP 配额耗尽,每 EID 对 ≤4)
       同 handle   = invalidate 未生效(FAIL)

依赖 npu_client.py 的 RaSocketControl(仓库已有)。

参数面(环境变量):
  KVIO_SERVER       server EID/IP(必填)
  KVIO_CTRL_PORT    控制端口(默认 29761)
  KVIO_ANNOUNCED_EID 探针使用的客户端 EID(必填;与真实 e2e 同 EID 才能探到该 EID 对的缓存)
  KVIO_PHY_ID       RaSocket rdev 的 phy_id(默认 0;ras_tcp 模式不用)
  KVIO_LOCAL_ADDR   RaSocket rdev 的本端地址(默认同 KVIO_ANNOUNCED_EID)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NPU_CLIENT_DIR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, NPU_CLIENT_DIR)

from npu_client import RaSocketControl  # noqa: E402

SERVER = os.environ.get("KVIO_SERVER", "")
PORT = int(os.environ.get("KVIO_CTRL_PORT", "29761"))
EID = os.environ.get("KVIO_ANNOUNCED_EID", "")
PHY_ID = int(os.environ.get("KVIO_PHY_ID", "0"))
LOCAL_ADDR = os.environ.get("KVIO_LOCAL_ADDR", "") or EID

if not SERVER or not EID:
    sys.exit("need KVIO_SERVER and KVIO_ANNOUNCED_EID")


def parse_desc(reply: str):
    """DESC <eid> <jetty_id> <qp_hex> <key_hex> <addr> <size> <tp_handle>"""
    fields = reply.split()
    if len(fields) < 8 or fields[0] != "DESC":
        return None
    return int(fields[7])   # tp_handle(0 = CTP / 无 TP)


def new_conn():
    """One fresh control connection; construction performs the connect
    (RaSocketControl.__init__ dlopens the provider, whitelists, connects)."""
    return RaSocketControl(PHY_ID, LOCAL_ADDR, SERVER, PORT)


def probe_once(ctl):
    """announce + DESC on a fresh connection; return (tp_handle, raw reply)."""
    reply = ctl.command(f"EID {EID}")
    if reply != "OK":
        raise RuntimeError(f"announce failed: {reply}")
    desc = ctl.command("DESC")
    return parse_desc(desc), desc


def main():
    # ---- 1. baseline ----
    ctl = new_conn()
    base_tp, base_desc = probe_once(ctl)
    print(f"baseline: tp={base_tp}")
    if base_tp is None or base_tp == 0:
        print("PROBE-FAIL: baseline DESC carried no tp (CTP export or query failed)")
        return 2

    # ---- 2. invalidate:故意失败的 IMPORT(字段形状合法,内容不可能) ----
    #   eid 用真实 EID(缓存键),jetty id/token 用不可能的值
    bad = ctl.command(f"IMPORT {EID} 999999 99999999 4242 {base_tp}")
    print(f"invalidate import reply: {bad}")
    # 期望 ERROR peer import failed —— 触发失败路径,tp_cache_invalidate 被调用

    # ---- 3. after:再次 announce + DESC(新连接,同 EID) ----
    ctl2 = new_conn()
    after_tp, after_desc = probe_once(ctl2)

    print(f"after:    tp={after_tp}")
    if after_desc.startswith("ERROR"):
        # ERROR tp query failed = 重查询 ENOMEM(配额耗尽,TP 缓存被清后
        # urma_get_tp_list 又分配不出新的)
        print("VERDICT: QUOTA-EXHAUSTED (cache cleared, re-query hit ENOMEM; "
              "EID-pair TP quota <= 4)")
        return 0
    if after_tp is None or after_tp == 0:
        print("VERDICT: UNKNOWN (after DESC carried no tp)")
        return 2
    if after_tp != base_tp:
        print("VERDICT: REFRESHED (cache invalidated: new handle)")
        return 0
    print("VERDICT: STALE (same handle after invalidation attempt — "
          "tp_cache_invalidate path did not fire)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
