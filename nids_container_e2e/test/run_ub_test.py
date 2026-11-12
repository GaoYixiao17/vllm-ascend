#!/usr/bin/env python3
"""dsa_kv_gather UB 数据通路端到端测试。

L1 构建产物      —— 三个 aclnn 符号 + 三个 kernel 二进制
L2 plan kernel   —— 多核并行下描述符 / hash 表项正确
L3 全命中        —— io_nums == 0，GetPutBatch 走 -53 分支
L4 溢出          —— max_io 上限生效，溢出计数正确
L5 UB 未建链     —— GetPutBatch 返回 -52（resource_ready=0），三段式链路可诊断
L6 端到端建链    —— ub_init + plan + GetPutBatch + SendWait + 数据校验（需 server）

用法:
  python3 run_ub_test.py --level 1
  python3 run_ub_test.py --level all --device 2
  python3 run_ub_test.py --level 6 --server-ip <IP> --local-ip <IP>
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KV_ROOT = HERE.parents[1]
# 优先用环境变量 ASCEND_CUSTOM_OPP_PATH（由 build_e2e.sh / setup_and_test 设置），
# 否则回退到 build_e2e.sh 的产物路径。
_oppp = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
if _oppp and Path(_oppp).is_dir():
    VENDOR = Path(_oppp)
else:
    VENDOR = KV_ROOT.parents[1] / "vllm-ascend" / "csrc" / "build_e2e" / "packages" / "vendors" / "vllm-ascend_transformer"
OPAPI = VENDOR / "op_api" / "lib" / "libcust_opapi.so"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    print(f"  {'[OK]  ' if ok else '[FAIL]'} {name}" + (f"  ({detail})" if detail else ""))
    return ok


def level1() -> bool:
    print("\n=== L1: 构建产物 ===")
    if not check("libcust_opapi.so 存在", OPAPI.is_file(), str(OPAPI)):
        return False
    handle = ctypes.CDLL(str(OPAPI))
    for sym in ("aclnnDsaKvGatherGetWorkspaceSize", "aclnnDsaKvGather",
                "aclnnDsaKvGatherLocalGetWorkspaceSize", "aclnnDsaKvGatherLocal",
                "aclnnGetPutBatchGetWorkspaceSize", "aclnnGetPutBatch",
                "aclnnSendWaitGetWorkspaceSize", "aclnnSendWait"):
        check(f"符号 {sym}", bool(getattr(handle, sym, None)))
    kernel_dir = VENDOR / "op_impl" / "ai_core" / "tbe" / "kernel" / "ascend950"
    for op in ("dsa_kv_gather", "dsa_kv_gather_local", "get_put_batch", "send_wait"):
        d = kernel_dir / op
        files = list(d.glob("*.json")) if d.is_dir() else []
        check(f"kernel {op}", bool(files), f"{len(files)} json")
    return all(ok for _, ok, _ in RESULTS)


def run_script(name: str, script: str, device: int) -> bool:
    print(f"\n=== {name} ===")
    import platform
    env = dict(os.environ)
    env["ASCEND_CUSTOM_OPP_PATH"] = str(VENDOR)
    tiling = VENDOR / "op_impl" / "ai_core" / "tbe" / "op_tiling"
    _arch = platform.machine() or "aarch64"
    env["LD_LIBRARY_PATH"] = f"{tiling}:{tiling}/lib/linux/{_arch}:" + env.get("LD_LIBRARY_PATH", "")
    env["DSAG_DEVICE"] = str(device)
    proc = subprocess.run([sys.executable, str(HERE / script)], env=env,
                          capture_output=True, text=True, timeout=600)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-6:]
    ok = proc.returncode == 0
    check(name, ok, " | ".join(tail[-2:]) if not ok else "")
    if not ok:
        print("\n".join(tail))
    return ok


def run_e2e(args) -> bool:
    """L6 端到端建链测试（需 server，或 --skip-init 跳过建链）。"""
    name = "L6 端到端建链" if not args.skip_init else "L6 端到端（跳过建链）"
    print(f"\n=== {name} ===")
    import platform
    env = dict(os.environ)
    env["ASCEND_CUSTOM_OPP_PATH"] = str(VENDOR)
    tiling = VENDOR / "op_impl" / "ai_core" / "tbe" / "op_tiling"
    _arch = platform.machine() or "aarch64"
    env["LD_LIBRARY_PATH"] = f"{tiling}:{tiling}/lib/linux/{_arch}:" + env.get("LD_LIBRARY_PATH", "")
    env["DSAG_DEVICE"] = str(args.device)
    cmd = [sys.executable, str(HERE / "run_e2e_test.py"),
           "--device", str(args.device),
           "--port", str(args.port),
           "--qp-num", str(args.qp_num),
           "--urma-device", args.urma_device,
           "--jetty-tp", args.jetty_tp,
           "--profile", args.profile,
           "--conn-mode", args.conn_mode]
    if args.skip_init:
        cmd.append("--skip-init")
    else:
        cmd += ["--server-ip", args.server_ip, "--local-ip", args.local_ip]
    if args.dense_slot:
        cmd.append("--dense-slot")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    ok = proc.returncode == 0
    combined = (proc.stdout + proc.stderr).strip().splitlines()
    if not ok:
        # 失败时打印完整输出（诊断打印可能很多，但需要看到真正的 FAIL 行）
        print("---- run_e2e_test.py stdout ----")
        print(proc.stdout)
        print("---- run_e2e_test.py stderr ----")
        print(proc.stderr)
        print("---- end ----")
        # 摘要取最后 2 行用于 check 详情
        tail = combined[-2:] if len(combined) >= 2 else combined
        check(name, ok, " | ".join(tail))
    else:
        check(name, ok, "")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="1")
    parser.add_argument("--device", type=int, default=2)
    # L6 端到端建链参数
    # 默认值适配 A5 NPU7 ↔ ASU 联调环境（可显式覆盖）
    parser.add_argument("--server-ip",
                        default=os.environ.get("DSAG_SERVER_IP",
                                               "0000:0000:0048:0a80:0010:0000:0a64:0a0a"))
    parser.add_argument("--local-ip",
                        default=os.environ.get("DSAG_LOCAL_IP",
                                               "0000:0000:0048:0a80:0010:0000:0a14:0802"))
    parser.add_argument("--port", type=int, default=18515)
    parser.add_argument("--qp-num", type=int, default=8)
    parser.add_argument("--urma-device", default="udmac0d1e4")
    parser.add_argument("--jetty-tp", default="rtp")
    parser.add_argument("--profile", default="ubc")
    parser.add_argument("--conn-mode", default="rm")
    parser.add_argument("--skip-init", action="store_true",
                        help="L6 跳过 ub_init，只验未建链错误码")
    parser.add_argument("--dense-slot", action="store_true",
                        help="L6 使用 dense_slot 算术分支（useDenseSlot=1）")
    args = parser.parse_args()

    if args.level in ("1", "all"):
        level1()
    if args.level in ("2", "all"):
        run_script("L2 plan kernel 描述符", "run_plan_test.py", args.device)
        run_script("L3 全命中路径", "run_hit_test.py", args.device)
        run_script("L4 max_io 溢出", "run_overflow_test.py", args.device)
        run_script("L5 UB 未建链链路", "run_chain_test.py", args.device)
    if args.level in ("6", "all"):
        run_e2e(args)

    print("\n" + "=" * 64)
    failed = [n for n, ok, _ in RESULTS if not ok]
    if failed:
        print(f"  FAILED ({len(failed)}): {', '.join(failed)}")
        return 1
    print(f"  ALL PASSED ({len(RESULTS)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
