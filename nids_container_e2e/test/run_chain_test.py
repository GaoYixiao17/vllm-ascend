#!/usr/bin/env python3
"""L5: 三段式链路在 UB 未建链时的行为。

plan kernel 正常产出描述符；GetPutBatch 因 resource_ready=0 返回 -52，
SendWait 无未完成 WR 直接返回。验证组合层能识别并上报该状态。
"""
import os, sys
import torch
import torch_npu
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "build"))
import dsa_kv_gather_test as ext

DEVICE = int(os.environ.get("DSAG_DEVICE", "2"))
torch.npu.set_device(DEVICE)
dev = f"npu:{DEVICE}"
ROWS, TOPK, CONTROL, PAGE_SIZE, COLUMNS = 2, 2048, 2080, 16, 8
K_BYTES, V_BYTES, HOT, HOST_PAGES = 512, 64, 64, 32
MAX_IO, MISS = 1024, 8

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
n = int(io_nums[0].item())
assert n == ROWS * MISS * 2, f"expected {ROWS*MISS*2} descriptors, got {n}"

# 直接调 GetPutBatch（未 ub_init，resource_ready=0）
scalar = lambda v: torch.full((1,), v, dtype=torch.int64, device=dev)
# model_id=0, namespace_id=1（对齐 adapter kModelId/kNamespaceId）
error_code = ext.get_put_batch(scalar(1), scalar(0), scalar(1), scalar(n), scalar(0x46),
                  mr_ids, block_ids, mr_offsets,
                  torch.zeros(MAX_IO, dtype=torch.int64, device=dev),
                  block_lengths, hash_table)
out = ext.send_wait(scalar(1), scalar(n))
torch.npu.synchronize()
code = int(error_code[0].item())
print(f"descriptors={n}  get_put_batch error_code={code}  send_wait out={int(out[0].item())}")
assert code == -52, f"expected -52 (resource_ready=0), got {code}"
print("UNINITIALIZED-LINK PATH PASSED")
