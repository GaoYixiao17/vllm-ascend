#!/usr/bin/env python3
"""max_io 溢出：超出上限的描述符被丢弃，io_nums 稳定在 max_io，溢出计数进 io_nums[1]。"""
import os, sys
import torch
import torch_npu
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "build"))
import dsa_kv_gather_test as ext

DEVICE = int(os.environ.get("DSAG_DEVICE", "2"))
torch.npu.set_device(DEVICE)
dev = f"npu:{DEVICE}"
ROWS, TOPK, CONTROL, PAGE_SIZE, COLUMNS = 4, 2048, 2080, 16, 8
K_BYTES, V_BYTES, HOT, HOST_PAGES = 512, 64, 256, 32
MAX_IO = 64          # 故意小于 4*32*2=256
MISS = 32

query = torch.randint(0, COLUMNS * PAGE_SIZE, (ROWS, TOPK), dtype=torch.int32, device=dev)
prefix = torch.full((ROWS,), COLUMNS * PAGE_SIZE, dtype=torch.int32, device=dev)
table = torch.randint(0, HOST_PAGES, (ROWS, COLUMNS), dtype=torch.int32, device=dev)
membership = torch.zeros((ROWS, CONTROL + 16), dtype=torch.int16, device=dev)
membership[:, CONTROL - TOPK:CONTROL - TOPK + MISS] = torch.arange(
    -1, -MISS - 1, -1, dtype=torch.int32, device=dev).to(torch.int16)
membership[:, CONTROL + 4] = 1
membership[:, CONTROL + 6] = 1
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

n, overflow = int(io_nums[0].item()), int(io_nums[1].item())
print(f"io_nums=[{n}, {overflow}] (max_io={MAX_IO}, demanded={ROWS*MISS*2})")
assert n <= MAX_IO, f"io_nums {n} exceeded max_io {MAX_IO}"
assert overflow > 0, "expected dropped descriptors to be counted"
assert n + overflow == ROWS * MISS * 2, f"{n}+{overflow} != {ROWS*MISS*2}"
print("OVERFLOW PATH PASSED")
