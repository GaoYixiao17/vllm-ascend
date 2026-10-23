# ruff: noqa: I001, E402
# Import order installs experiment hooks before importing vLLM/NPU modules.
"""Compare FP8 offload hits and mapped Host misses against native A5 attention."""

import sys
import json
import gc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner"))
import a5_offload_compat  # noqa: F401 - installs import hooks
import torch
import torch_npu  # noqa: F401 - registers NPU support
import vllm_ascend

vllm_ascend.__path__.insert(0, "/workspace/mxfp4-offload/binding")
from vllm_ascend.utils import enable_custom_op

enable_custom_op()
from memfabric_hybrid import offload

torch.npu.set_device(0)
config = offload.OffloadConfig()
config.device_id = 0
config.reserve_size = 64 * 1024 * 1024
config.alloc_size = config.reserve_size
config.world_size = 1
config.rank_id = 0
config.scene = offload.Scene.SHARED
assert offload.initialize(config) == 0
try:
    torch.manual_seed(1024)
    p = Path("/workspace/mxfp4-offload/capture/rank0")
    payload = torch.load(p / "layer000.pt", weights_only=True, mmap=True)["k"][:32].contiguous()
    host = offload.empty([32, 128, 656], dtype=torch.int8, pin_memory=True).view(torch.float8_e4m3fn)
    host.view(torch.uint8).copy_(payload.view(torch.uint8).reshape(host.shape))
    cache = payload.view(torch.uint8).npu().view(torch.float8_e4m3fn)
    q = torch.randn((1, 64, 576), dtype=torch.bfloat16, device="npu")

    def dev(x, dtype=torch.int32):
        return torch.tensor(x, dtype=dtype, device="npu")

    topk = torch.arange(2048, dtype=torch.int32, device="npu").reshape(1, 2048)
    bt = torch.arange(32, dtype=torch.int32, device="npu").reshape(1, 32)
    qlen = dev([1])
    klen = dev([4096])
    prefix = dev([4096])
    native = torch_npu.npu_kv_quant_sparse_flash_attention(
        query=q,
        key=cache,
        value=cache,
        sparse_indices=topk.unsqueeze(1),
        scale_value=576**-0.5,
        sparse_block_size=1,
        block_table=bt,
        actual_seq_lengths_query=qlen,
        actual_seq_lengths_kv=klen,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        key_quant_mode=2,
        value_quant_mode=2,
        rope_head_dim=64,
    )
    native = native.cpu().float()
    print("native", {"finite": bool(torch.isfinite(native).all()), "norm": native.norm().item()}, flush=True)
    results = []
    for mode in ("resident", "host_miss", "host_install", "current_commit"):
        host.view(torch.uint8).copy_(payload.view(torch.uint8).reshape(host.shape))
        cache.view(torch.uint8).copy_(payload.view(torch.uint8).npu())
        membership = torch.zeros((1, 16400), dtype=torch.int16)
        membership[0, 16384 + 6] = 4096
        membership[0, 16384 + 8] = 1
        membership[0, 14336:16384] = 1 if mode in ("resident", "current_commit") else (0 if mode == "host_miss" else -1)
        if mode in ("host_miss", "host_install"):
            cache.view(torch.uint8).zero_()
        if mode == "current_commit":
            membership[0, 16384 + 11] = 4095
            membership[0, 16384 + 13] = 1
            membership[0, 16384 + 14] = 4095
            membership[0, 16384 + 15] = 0x5A57
            host.view(torch.uint8)[-1, -1].zero_()
        result = torch.ops._C_ascend.sfa_offload(
            query=q,
            kv_cache=cache.reshape(32, 128, 656),
            host_kv_cache=host,
            topk_indices=topk,
            membership=membership.npu(),
            block_table=bt,
            block_status=torch.zeros((1, 1), dtype=torch.int32, device="npu"),
            host_block_table=bt,
            actual_seq_lengths_query=qlen,
            actual_seq_lengths_kv=klen,
            stable_prefix_lens=prefix,
            scale_value=576**-0.5,
            resident_indices=topk.unsqueeze(1),
            resident_seq_lengths=klen,
            membership_control_offset=16384,
            output_tokens=0,
        )
        torch.npu.synchronize()
        if mode == "host_install":
            assert torch.equal(cache.view(torch.uint8)[:16].cpu(), payload.view(torch.uint8)[:16]), (
                "Host miss was not installed"
            )
        if mode == "current_commit":
            assert torch.equal(host.view(torch.uint8)[-1, -1], payload.view(torch.uint8)[-1, -1, 0]), (
                "Current KV was not committed"
            )
        result = result.cpu().float()
        finite = bool(torch.isfinite(result).all())
        row = {
            "mode": mode,
            "finite": finite,
            "max_abs_diff": (result - native).abs().max().item(),
            "matches": bool(torch.allclose(result, native, atol=0.02, rtol=0.02)),
        }
        results.append(row)
        print(json.dumps(row), flush=True)
    Path("/workspace/mxfp4-offload/probe-sfa-fp8-result.json").write_text(json.dumps(results, indent=2))
    assert all(r["matches"] and r["finite"] for r in results), results
finally:
    if "host" in locals():
        del host
    gc.collect()
    offload.uninitialize()
