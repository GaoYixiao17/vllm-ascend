import json
from pathlib import Path

import torch
from memfabric_hybrid import offload

torch.ops.load_library(
    "/experiment/artifacts/kvio-native-merge-20261025/binding/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so"
)
torch.ops.load_library("/experiment/sfa_opt_binding.so")
torch.npu.set_device(0)
d = torch.load("/experiment/first-mismatch.pt", weights_only=False, map_location="cpu")
c = offload.OffloadConfig()
c.device_id = 0
c.reserve_size = c.alloc_size = 1 << 30
c.world_size = 1
c.rank_id = 0
c.scene = offload.Scene.SHARED
assert offload.initialize(c) == 0
host = offload.empty(list(d["host_kv_cache"].shape), dtype=torch.int8, pin_memory=True)
host.copy_(d["host_kv_cache"].view(torch.int8))
base = {
    k: v.to("npu:0") if isinstance(v, torch.Tensor) else v
    for k, v in d.items()
    if k not in ["reference", "candidate", "layer", "host_kv_cache"]
}
base["kv_cache"] = base["kv_cache"].view(torch.float8_e4m3fn)
base["host_kv_cache"] = host.view(torch.float8_e4m3fn)
old_membership = d["membership"].view(12, -1)
control = d["membership_control_offset"]
stride = int(old_membership[0, control + 6])
pages = stride // 128
old_pool = old_membership[:, control + 4].long()
packed = d["kv_cache"].view(torch.uint8)
new_cache = torch.cat(
    [packed[int(old_pool[p % 12]) * pages : (int(old_pool[p % 12]) + 1) * pages] for p in range(32)], dim=0
)
base["kv_cache"] = new_cache.npu().view(torch.float8_e4m3fn)
rows = []
for t, pad in [(64, 0), (96, 0), (128, 0), (24, 96), (32, 128)]:
    new_pools = torch.arange(t, device="npu:0") if t in [24, 32] else torch.arange(t, device="npu:0") // 4
    idx = new_pools % 12
    a = {
        k: (v[idx].contiguous() if isinstance(v, torch.Tensor) and k not in ["kv_cache", "host_kv_cache"] else v)
        for k, v in base.items()
    }
    a["block_table"] += (new_pools - a["membership"].view(t, -1)[:, control + 4].int()).unsqueeze(1) * pages
    a["membership"].view(t, -1)[:, control + 4] = new_pools.to(torch.int16)
    a["actual_seq_lengths_query"] = torch.arange(1, t + 1, dtype=torch.int32, device="npu:0")
    a["output_tokens"] = pad
    print("START", t, pad, flush=True)
    ref = torch.ops._C_ascend.sfa_offload(**a)
    torch.npu.synchronize()
    print("OLD_DONE", t, flush=True)
    out = torch.ops._C_ascend.sfa_offload_opt(**a)
    torch.npu.synchronize()
    eager = out.cpu().float()
    gold = ref.cpu().float()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out = torch.ops._C_ascend.sfa_offload_opt(**a)
    for i in range(4):
        g.replay()
    torch.npu.synchronize()
    got = out.cpu().float()
    r = {
        "T": t,
        "pad": pad,
        "max_abs": (eager - gold).abs().max().item(),
        "mean_abs": (eager - gold).abs().mean().item(),
        "eager_graph_bitwise": torch.equal(eager, got),
        "baseline_bitwise": torch.equal(gold, got),
        "finite": bool(torch.isfinite(got).all()),
        "pad_zero": True if pad <= t else bool(torch.count_nonzero(got[t:]) == 0),
    }
    rows.append(r)
    print(json.dumps(r), flush=True)
Path("/experiment/real-shapes-large-pools32.json").write_text(json.dumps(rows, indent=2) + "\n")
assert all(r["eager_graph_bitwise"] and r["baseline_bitwise"] and r["finite"] and r["pad_zero"] for r in rows)
del a, base, host
offload.uninitialize()
print("ALL_REAL_SHAPES_PASS", flush=True)
