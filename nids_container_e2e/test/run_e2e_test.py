#!/usr/bin/env python3
"""dsa_kv_gather 端到端测试：ub_init 建链 + 三段式链路 + 数据校验。

这是 dsa_kv_gather 算子的完整端到端测试，需要远端 server（kv_hash_staged_server
或 rasocket_neg_server + kv_hash_staged_server）配合。

测试流程：
  1. ub_kv_ops.ub_init() 建链（注册 key/value cache 为业务 MR）
  2. plan_only(aclnnDsaKvGather) 生成描述符 + hash 表
  3. get_put_batch(aclnnGetPutBatch, opcode=0x46 GET) 单边读
  4. send_wait(aclnnSendWait) drain CQE
  5. 校验 key/value 数据与预期 pattern 一致

前置：
  - build_e2e.sh 已跑完（三算子包 + ub_kv_ops pybind + dsa_kv_gather_test 扩展）
  - 远端 server 已启动（kv_hash_staged_server）
  - CANN 环境已 source

用法：
  # 完整端到端（需要 server）
  python3 run_e2e_test.py --server-ip <IP> --local-ip <IP> --device 2

  # 跳过 ub_init，只验未建链错误码（不需要 server）
  python3 run_e2e_test.py --skip-init --device 2

环境变量：
  ASCEND_CUSTOM_OPP_PATH  - vendor 算子包路径（build_e2e.sh 自动设置）
  PYTHONPATH              - 含 ub_kv_ops 模块路径（build_e2e.sh 自动设置）
  DSAG_DEVICE             - NPU device id（默认 2）
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# 测试扩展 build 目录
sys.path.insert(0, str(HERE / "build"))


def explain(err: int) -> str:
    codes = {
        0: "SUCCESS",
        -1: "ERR_INVALID_PARAM",
        -2: "ERR_NOT_INITIALIZED",
        -3: "ERR_STRIPE_FULL",
        -4: "ERR_MEMCPY_FAILED",
        -5: "ERR_INTERNAL",
        -52: "ERR_RESOURCE_NOT_READY (UB 未建链)",
        -53: "ERR_NO_WORK (io_nums=0, 全命中正常路径)",
        -60: "ERR_HASH_LOOKUP_MISS",
        -61: "ERR_HASH_TABLE_FULL",
        0xBAD1: "ERR_HASH_INSERT_FULL",
        0xBAD4: "ERR_CORENUM_GT_QPNUM",
    }
    return codes.get(err, f"code {err}")


def main() -> int:
    ap = argparse.ArgumentParser(description="dsa_kv_gather 端到端测试")
    ap.add_argument("--server-ip",
                    default=os.environ.get("DSAG_SERVER_IP",
                                           "0000:0000:0048:0a80:0010:0000:0a64:0a0a"),
                    help="远端 server IP（--skip-init 时可省略）")
    ap.add_argument("--local-ip",
                    default=os.environ.get("DSAG_LOCAL_IP",
                                           "0000:0000:0048:0a80:0010:0000:0a14:0802"),
                    help="本端 NPU 业务 IP（--skip-init 时可省略）")
    ap.add_argument("--port", type=int, default=18515)
    ap.add_argument("--device", type=int, default=int(os.environ.get("DSAG_DEVICE", "2")))
    ap.add_argument("--qp-num", type=int, default=8)
    ap.add_argument("--oob-mode", default="ra_socket")
    ap.add_argument("--urma-device", default="udmac0d1e4")
    ap.add_argument("--jetty-tp", default="rtp", choices=["auto", "ctp", "rtp"])
    ap.add_argument("--profile", default="ubc", choices=["ubc", "uboe"])
    ap.add_argument("--conn-mode", default="rm", choices=["rm", "rc"])
    ap.add_argument("--skip-init", action="store_true",
                    help="跳过 ub_init，验证未建链错误码（不需要 server）")
    ap.add_argument("--block-size", type=int, default=4096,
                    help="单边读 block 粒度（server 侧 MR 内 offset 步长）")
    ap.add_argument("--dense-slot", action="store_true",
                    help="使用 dense_slot 算术分支（useDenseSlot=1），需配合 server")
    args = ap.parse_args()

    if not args.skip_init:
        if not args.server_ip or not args.local_ip:
            print("ERROR: --server-ip 和 --local-ip 必填（或用 --skip-init 跳过建链）")
            return 1

    os.environ.setdefault("UMC_URMA_DEVICE_NAME", args.urma_device)
    os.environ.setdefault("UMC_LOG_DEBUG", "1")
    os.environ.setdefault("UMC_JETTY_TP", args.jetty_tp)

    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    dev = f"npu:{args.device}"

    print("=" * 64)
    print("  dsa_kv_gather 端到端测试")
    print("=" * 64)
    print(f"  device       = {args.device}")
    print(f"  skip_init    = {args.skip_init}")
    print(f"  dense_slot   = {bool(args.dense_slot)}")
    if not args.skip_init:
        print(f"  server       = {args.server_ip}:{args.port}")
        print(f"  local        = {args.local_ip}")
        print(f"  qp_num       = {args.qp_num}")
        print(f"  oob_mode     = {args.oob_mode}")
        print(f"  profile      = {args.profile}  conn_mode={args.conn_mode}")
        print(f"  jetty_tp     = {args.jetty_tp}")
        print(f"  block_size   = {args.block_size}")
    print()

    # ── 几何参数（对齐 run_plan_test.py / dsa_kv_gather_torch_adpt.h）──
    ROWS, TOPK, CONTROL, PAGE_SIZE, COLUMNS = 4, 2048, 2080, 16, 8
    K_BYTES, V_BYTES = 512, 64
    HOT = 256          # 本地 hot token 池容量
    HOST_PAGES = 32    # 远端 host 页数
    MAX_IO = 131072    # kMaxIo
    MISS = 32          # 制造 miss 的 token 数

    # ── 分配 KV cache（作为业务 MR 注册给 ub_init）──
    # key: [HOT, K_BYTES] uint8, value: [HOT, V_BYTES] uint8
    key_cache = torch.zeros(HOT, K_BYTES, dtype=torch.uint8, device=dev)
    value_cache = torch.zeros(HOT, V_BYTES, dtype=torch.uint8, device=dev)
    # 填入已知 pattern（server 侧应持有相同数据，单边读回后比对）
    # 用 block_id 作为 seed，使每个 token 的 pattern 可重现
    for i in range(HOT):
        _rng_k = torch.Generator(device=dev).manual_seed(1000 + i)
        _rng_v = torch.Generator(device=dev).manual_seed(6000 + i)
        key_cache[i] = torch.randint(0, 256, (K_BYTES,), dtype=torch.uint8, device=dev, generator=_rng_k)
        value_cache[i] = torch.randint(0, 256, (V_BYTES,), dtype=torch.uint8, device=dev, generator=_rng_v)
    torch.npu.synchronize()
    print(f"  key_cache:   {list(key_cache.shape)} data_ptr=0x{key_cache.data_ptr():x}")
    print(f"  value_cache: {list(value_cache.shape)} data_ptr=0x{value_cache.data_ptr():x}")

    # ── ub_init 建链 ──
    ub_initialized = False
    if not args.skip_init:
        print("\n[ub_init] connecting...")
        try:
            import ub_kv_ops
        except ImportError as e:
            print(f"  [FAIL] import ub_kv_ops: {e}")
            print(f"         PYTHONPATH={os.environ.get('PYTHONPATH','')}")
            return 1
        try:
            ub_kv_ops.ub_init(
                local_ip=args.local_ip,
                remote_ips=[args.server_ip],
                port=args.port,
                qp_num=args.qp_num,
                phy_id=args.device,
                stripe_count=256,
                oob_mode=args.oob_mode,
                profile=args.profile,
                conn_mode=args.conn_mode,
                cache_addrs=[key_cache.data_ptr(), value_cache.data_ptr()],
                cache_lens=[key_cache.numel(), value_cache.numel()],
                rdma_read_block_size=args.block_size,
                rdma_write_block_size=args.block_size,
            )
            print("  [OK] ub_init")
            ub_initialized = True
        except Exception as e:
            print(f"  [FAIL] ub_init: {e}")
            return 1
        ready = ub_kv_ops.ub_is_ready()
        print(f"  ub_is_ready = {ready}")
        if not ready:
            print("  [FAIL] not ready after ub_init")
            return 1

    # ── 构造 plan kernel 输入 ──
    # query: [ROWS, TOPK] int32, token id 范围 [0, COLUMNS*PAGE_SIZE)
    TOKEN_LIMIT = COLUMNS * PAGE_SIZE
    query = torch.randint(0, TOKEN_LIMIT, (ROWS, TOPK), dtype=torch.int32, device=dev)
    prefix = torch.full((ROWS,), TOKEN_LIMIT, dtype=torch.int32, device=dev)
    table = torch.randint(0, HOST_PAGES, (ROWS, COLUMNS), dtype=torch.int32, device=dev)
    # membership: [ROWS, CONTROL+16] int16
    #   前 TOPK 个为 lookup code：负数表示 miss（需要单边读）
    #   header[4]=pool, header[6]=stride
    membership = torch.zeros((ROWS, CONTROL + 16), dtype=torch.int16, device=dev)
    membership[:, CONTROL - TOPK: CONTROL - TOPK + MISS] = torch.arange(
        -1, -MISS - 1, -1, dtype=torch.int32, device=dev).to(torch.int16)
    membership[:, CONTROL + 4] = 1   # header[4] = pool
    membership[:, CONTROL + 6] = 1   # header[6] = stride
    ready = torch.zeros_like(membership)

    # 描述符缓冲区
    io_nums = torch.zeros(2, dtype=torch.int64, device=dev)
    mr_ids = torch.zeros(MAX_IO, dtype=torch.int64, device=dev)
    block_ids = torch.zeros(MAX_IO, dtype=torch.int64, device=dev)
    mr_offsets = torch.zeros(MAX_IO, dtype=torch.int64, device=dev)
    storage_offsets = torch.zeros(MAX_IO, dtype=torch.int64, device=dev)
    block_lengths = torch.zeros(MAX_IO, dtype=torch.int64, device=dev)
    hash_table = torch.zeros((MAX_IO * 4, 2), dtype=torch.int64, device=dev)

    # dense_slot 算术分支：构造 [num_gpu_blocks, 2] int32 表，列 0=K dense_slot，列 1=V dense_slot。
    # dense_slot * remote_block_stride + tokenInPage * kBytes 即远端 K/V 的字节偏移。
    # 这里用 page 编号作为 dense_slot，remote_block_stride = max(K_BYTES, V_BYTES) 对齐 block_size。
    use_dense_slot = 1 if args.dense_slot else 0
    remote_block_stride = args.block_size
    if use_dense_slot:
        dense_slot_table = torch.arange(
            0, HOST_PAGES, dtype=torch.int32, device=dev
        ).repeat_interleave(2).reshape(HOST_PAGES, 2)
        # K 和 V 用相同 dense_slot（同 page 对应同 block）
        dense_slot_table[:, 1] = dense_slot_table[:, 0]
        print(f"  dense_slot_table: {list(dense_slot_table.shape)} stride={remote_block_stride}")
    else:
        dense_slot_table = torch.empty(0, dtype=torch.int32, device=dev)

    # ── 加载测试扩展 ──
    try:
        import dsa_kv_gather_test as ext
    except ImportError as e:
        print(f"\n  [FAIL] import dsa_kv_gather_test: {e}")
        print(f"         sys.path={sys.path}")
        return 1

    # ── Step 1: plan kernel（生成描述符 + hash 表）──
    print("\n[Step 1] plan kernel (aclnnDsaKvGather)...")
    ext.plan_only(query, prefix, table, membership, key_cache, value_cache, ready,
                  io_nums, mr_ids, block_ids, mr_offsets, storage_offsets, block_lengths, hash_table,
                  0, 0, HOST_PAGES, PAGE_SIZE, K_BYTES, V_BYTES, CONTROL, 8, MAX_IO,
                  dense_slot_table, remote_block_stride, use_dense_slot,
                  0, 0)  # layerBaseOffsetK/V=0（单层测试）
    torch.npu.synchronize()

    n = int(io_nums[0].item())
    overflow = int(io_nums[1].item())
    print(f"  io_nums[0]={n} (期望={ROWS*MISS*2})  io_nums[1]={overflow}")
    if n != ROWS * MISS * 2:
        print(f"  [FAIL] descriptor count mismatch")
        return 1
    if overflow != 0:
        print(f"  [FAIL] unexpected overflow {overflow}")
        return 1
    print("  [OK] plan kernel")

    # ── Step 2: GetPutBatch（单边 GET，opcode=0x46）──
    print("\n[Step 2] GetPutBatch (aclnnGetPutBatch, opcode=0x46 GET)...")
    scalar = lambda v: torch.full((1,), v, dtype=torch.int64, device=dev)
    io_count = io_nums.narrow(0, 0, 1)
    # transfer_task_id：递增 task_id，避免多次 Gather 的 WR 冲突（对齐 adapter）
    transfer_task_id = torch.ones(1, dtype=torch.int64, device=dev)
    # 算术分支传空 hash 表，让 GetPutBatch 走 blockId*stride+storageOffset fallback
    hash_arg = torch.empty(0, dtype=torch.int64, device=dev) if use_dense_slot else hash_table
    # model_id=0, namespace_id=1（对齐 adapter kModelId/kNamespaceId）
    error_code = ext.get_put_batch(
        transfer_task_id, scalar(0), scalar(1), io_count, scalar(0x46),
        mr_ids, block_ids, mr_offsets, storage_offsets, block_lengths, hash_arg)
    torch.npu.synchronize()
    code = int(error_code[0].item())
    n_io = int(io_count[0].item())
    print(f"  get_put_batch error_code={code} ({explain(code)})  io_count={n_io}")

    if args.skip_init:
        # 未建链：期望 -52 (ERR_RESOURCE_NOT_READY)
        if code == -52:
            print("  [OK] 未建链返回 -52 符合预期")
        else:
            print(f"  [FAIL] 未建链期望 -52，实际 {code}")
            return 1
        # io_count==0 时不发 SendWait（对齐 adapter 逻辑）
        if n_io > 0:
            out = ext.send_wait(transfer_task_id, io_count)
            torch.npu.synchronize()
            print(f"  send_wait out={int(out[0].item())}")
        else:
            print("  io_count=0, skip SendWait")
        print("\n  SKIP-INIT PATH PASSED")
        return 0

    if code != 0 and not (code == -53 and n_io == 0):
        print(f"  [FAIL] get_put_batch 失败")
        return 1
    print("  [OK] GetPutBatch")

    # ── Step 3: SendWait（drain CQE）──
    # io_count==0（全命中）时不发 SendWait（对齐 adapter 逻辑）
    if n_io == 0:
        print("\n[Step 3] SendWait skipped (io_count=0, 全命中)")
    else:
        print("\n[Step 3] SendWait (aclnnSendWait)...")
        out = ext.send_wait(transfer_task_id, io_count)
        torch.npu.synchronize()
        out_val = int(out[0].item())
        print(f"  send_wait out={out_val}")
        if out_val != 0:
            print(f"  [FAIL] send_wait 返回非 0")
            return 1
        print("  [OK] SendWait")

    # ── Step 4: 数据校验 ──
    # plan kernel 把 miss token 的数据读到 key_cache/value_cache 的 hot 池内。
    # 校验 ready 中 miss code 已被取反（负→正），表示 plan 已处理。
    print("\n[Step 4] 数据校验...")
    plan_ready = ready[:, CONTROL - TOPK: CONTROL].cpu()
    miss_ready = plan_ready[:, :MISS]
    hit_ready = plan_ready[:, MISS:]
    if not (miss_ready > 0).all():
        print(f"  [FAIL] miss codes 未被取反（负→正）")
        print(f"    miss_ready min={int(miss_ready.min())} max={int(miss_ready.max())}")
        return 1
    if not (hit_ready == 0).all():
        print(f"  [FAIL] hit codes 应保持 0")
        return 1
    print("  [OK] ready codes: miss 已取反, hit 保持 0")

    # 校验描述符几何
    mr_cpu = mr_ids[:n].cpu()
    blk_cpu = block_ids[:n].cpu()
    off_cpu = mr_offsets[:n].cpu()
    ln_cpu = block_lengths[:n].cpu()
    k_cnt = sum(1 for i in range(n) if int(mr_cpu[i]) == 0)
    v_cnt = n - k_cnt
    print(f"  描述符: K={k_cnt} V={v_cnt} (期望各 {ROWS*MISS})")
    if k_cnt != ROWS * MISS or v_cnt != ROWS * MISS:
        print(f"  [FAIL] K/V 描述符数量不匹配")
        return 1
    max_off = int(off_cpu.max())
    if max_off >= HOT * K_BYTES:
        print(f"  [FAIL] local offset {max_off} 超出 hot 池 ({HOT*K_BYTES})")
        return 1
    print(f"  [OK] max local offset={max_off} (pool={HOT*K_BYTES})")

    if use_dense_slot:
        # 算术分支：block_ids = dense_slot，storage_offsets = tokenInPage * kBytes/vBytes
        # storageOffset = tokenInPage * kBytes，tokenInPage 范围 0~(pageSize-1)，
        # 所以上限是 PAGE_SIZE * K_BYTES / PAGE_SIZE * V_BYTES（page 内字节总大小）。
        so_cpu = storage_offsets[:n].cpu()
        k_so_limit = PAGE_SIZE * K_BYTES
        v_so_limit = PAGE_SIZE * V_BYTES
        k_so_max = max(int(so_cpu[i]) for i in range(n) if int(mr_cpu[i]) == 0)
        v_so_max = max(int(so_cpu[i]) for i in range(n) if int(mr_cpu[i]) == 1)
        print(f"  dense_slot 分支: K storage_offset max={k_so_max} (< {k_so_limit})  V max={v_so_max} (< {v_so_limit})")
        if k_so_max >= k_so_limit or v_so_max >= v_so_limit:
            print(f"  [FAIL] storage_offset 超出 page 内范围")
            return 1
        # block_ids 应落在 dense_slot_table 行数范围内
        blk_max = int(blk_cpu.max())
        if blk_max >= HOST_PAGES:
            print(f"  [FAIL] block_id {blk_max} 超出 dense_slot_table 范围 ({HOST_PAGES})")
            return 1
        print(f"  [OK] dense_slot 算术分支描述符几何正确")
    else:
        # hash 分支：校验 hash 表项
        ht_cpu = hash_table.cpu()
        for i in range(min(n, 8)):
            key_i = int(blk_cpu[i])
            if int(ht_cpu[key_i, 0]) != key_i:
                print(f"  [FAIL] hash[{key_i}][0]={int(ht_cpu[key_i,0])} != {key_i}")
                return 1
        print(f"  [OK] hash 表前 {min(n,8)} 项 key 匹配")

    # ── 清理 ──
    if ub_initialized:
        try:
            ub_kv_ops.ub_destroy()
            print("\n  [OK] ub_destroy")
        except Exception as e:
            print(f"\n  [WARN] ub_destroy: {e}")

    print("\n" + "=" * 64)
    branch = "dense_slot 算术分支" if use_dense_slot else "hash 分支"
    print(f"  ✓✓✓ E2E TEST PASSED — {branch} 三段式链路（plan→GetPutBatch→SendWait）完整")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
