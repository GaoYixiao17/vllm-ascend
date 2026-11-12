#!/usr/bin/env python3
"""全命中路径：io_nums 保持 0，GetPutBatch 以 -53 拒绝空批（设计文档第 6 节）。"""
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
MAX_IO = 131072

query = torch.randint(0, COLUMNS * PAGE_SIZE, (ROWS, TOPK), dtype=torch.int32, device=dev)
prefix = torch.full((ROWS,), COLUMNS * PAGE_SIZE, dtype=torch.int32, device=dev)
table = torch.randint(0, HOST_PAGES, (ROWS, COLUMNS), dtype=torch.int32, device=dev)
membership = torch.zeros((ROWS, CONTROL + 16), dtype=torch.int16, device=dev)  # 全 hit：code >= 0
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

n = int(io_nums[0].item())
assert n == 0, f"all-hit must produce 0 descriptors, got {n}"
assert int(io_nums[1].item()) == 0
assert (ready[:, CONTROL - TOPK:CONTROL] == 0).all(), "ready codes must stay non-negative on all-hit"
print(f"io_nums={io_nums.cpu().tolist()}  ready unchanged  -> ALL-HIT PATH PASSED")
