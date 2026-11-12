#!/usr/bin/env python3
"""验证 plan kernel 生成的描述符与 hash 表项。"""
import os, sys
import torch
import torch_npu

OPP = os.environ["ASCEND_CUSTOM_OPP_PATH"]
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "build"))
import dsa_kv_gather_test as ext

DEVICE = int(os.environ.get("DSAG_DEVICE", "2"))
dev = f"npu:{DEVICE}"
torch.npu.set_device(DEVICE)
ROWS, TOPK, CONTROL, PAGE_SIZE, COLUMNS = 4, 2048, 2080, 16, 8
K_BYTES, V_BYTES, HOT, HOST_PAGES = 512, 64, 256, 32
MAX_IO = 131072
MISS = 32

TOKEN_LIMIT = COLUMNS * PAGE_SIZE   # token 必须落在 page table 覆盖范围内
query = torch.randint(0, TOKEN_LIMIT, (ROWS, TOPK), dtype=torch.int32, device=dev)
prefix = torch.full((ROWS,), TOKEN_LIMIT, dtype=torch.int32, device=dev)
table = torch.randint(0, HOST_PAGES, (ROWS, COLUMNS), dtype=torch.int32, device=dev)
membership = torch.zeros((ROWS, CONTROL + 16), dtype=torch.int16, device=dev)
membership[:, CONTROL - TOPK: CONTROL - TOPK + MISS] = torch.arange(-1, -MISS - 1, -1, dtype=torch.int32, device=dev).to(torch.int16)
membership[:, CONTROL + 4] = 1   # header[4] = pool
membership[:, CONTROL + 6] = 1   # header[6] = stride
ready = torch.zeros_like(membership)
key = torch.zeros((HOT, K_BYTES), dtype=torch.uint8, device=dev)
value = torch.zeros((HOT, V_BYTES), dtype=torch.uint8, device=dev)
io_nums = torch.zeros(2, dtype=torch.int64, device=dev)
mr_ids = torch.zeros(MAX_IO, dtype=torch.int64, device=dev)
block_ids = torch.zeros(MAX_IO, dtype=torch.int64, device=dev)
mr_offsets = torch.zeros(MAX_IO, dtype=torch.int64, device=dev)
storage_offsets = torch.zeros(MAX_IO, dtype=torch.int64, device=dev)
block_lengths = torch.zeros(MAX_IO, dtype=torch.int64, device=dev)
hash_table = torch.zeros((MAX_IO * 4, 2), dtype=torch.int64, device=dev)

ext.plan_only(query, prefix, table, membership, key, value, ready,
              io_nums, mr_ids, block_ids, mr_offsets, storage_offsets, block_lengths, hash_table,
              0, 0, HOST_PAGES, PAGE_SIZE, K_BYTES, V_BYTES, CONTROL, 8, MAX_IO,
              torch.empty(0, dtype=torch.int32, device=dev), 0, 0, 0, 0)
torch.npu.synchronize()

n = int(io_nums[0].item()); overflow = int(io_nums[1].item())
print(f"io_nums[0]={n} io_nums[1]={overflow}")
assert n == ROWS * MISS * 2, f"expected {ROWS*MISS*2} descriptors, got {n}"
assert overflow == 0, f"unexpected overflow {overflow}"

mr = mr_ids[:n].cpu(); blk = block_ids[:n].cpu()
off = mr_offsets[:n].cpu(); ln = block_lengths[:n].cpu()
ht = hash_table.cpu()

# 每条描述符的 hash 项必须存在且 remoteOffset 与期望一致
ok = 0
for i in range(n):
    key_i = int(blk[i])
    assert key_i == 2 * (i + 1), f"descriptor {i}: key {key_i} != {2*(i+1)}"
    assert int(ht[key_i, 0]) == key_i, f"hash[{key_i}][0] mismatch"
    assert int(ht[key_i, 1]) >= 0, f"hash[{key_i}][1] negative"
    assert int(mr[i]) in (0, 1), f"descriptor {i}: mr_id {int(mr[i])}"
    assert int(ln[i]) in (K_BYTES, V_BYTES), f"descriptor {i}: len {int(ln[i])}"
    ok += 1

# K/V 成对：偶数下标 K，奇数下标 V
k_cnt = sum(1 for i in range(n) if int(mr[i]) == 0)
v_cnt = n - k_cnt
print(f"K descriptors={k_cnt} V descriptors={v_cnt} hash entries verified={ok}")
assert k_cnt == ROWS * MISS and v_cnt == ROWS * MISS

# ready 里 miss code 应被取反（负 -> 正）
plan = ready[:, CONTROL - TOPK: CONTROL].cpu()
assert (plan[:, :MISS] > 0).all(), "miss codes not flipped in ready"
assert (plan[:, MISS:] == 0).all(), "unexpected non-zero codes"

# 描述符的 local offset 必须落在 hot token 池内
max_off = int(off.max())
assert max_off < HOT * K_BYTES, f"local offset {max_off} out of pool"
print(f"max local offset={max_off} (pool={HOT*K_BYTES})")
print("PLAN TEST PASSED")
