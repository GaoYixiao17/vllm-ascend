# SPDX-License-Identifier: Apache-2.0
"""Real snapshot FP8 standard SFA: mapped bytes, both plan layouts, Eager/Graph."""

import argparse
import gc
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from memfabric_hybrid import offload

from vllm_ascend.utils import enable_custom_op


def run(args):
    print("STAGE enable_custom_op", flush=True)
    enable_custom_op()
    if args.library:
        torch.ops.load_library(args.library)
    print("STAGE binding_loaded", flush=True)
    namespace, name = args.operator.split(".", 1)
    op = getattr(getattr(torch.ops, namespace), name)
    torch.manual_seed(1024)
    payload = torch.load(args.snapshot, weights_only=True, mmap=True)["k"][:32].contiguous()
    assert payload.dtype == torch.float8_e4m3fn and tuple(payload.shape) == (32, 128, 1, 656)
    raw = payload.view(torch.uint8).reshape(32, 128, 656)
    host = offload.empty([32, 128, 656], dtype=torch.int8, pin_memory=True).view(torch.float8_e4m3fn)
    cache = payload.view(torch.uint8).npu().view(torch.float8_e4m3fn)
    q = torch.randn((1, 64, 576), dtype=torch.bfloat16, device="npu")
    topk = torch.arange(2048, dtype=torch.int32, device="npu").reshape(1, 2048)
    table = torch.arange(32, dtype=torch.int32, device="npu").reshape(1, 32)
    qlen = torch.tensor([1], dtype=torch.int32, device="npu")
    klen = torch.tensor([4096], dtype=torch.int32, device="npu")
    # Use the model binding: bundled A5 ACLNN adds LSE outputs. The similarly
    # named torch_npu single-output binding has a different ABI and is unsafe.
    print("STAGE native_reference_start", flush=True)
    reference = (
        torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention(
            query=q,
            key=cache,
            value=cache,
            sparse_indices=topk.unsqueeze(1),
            scale_value=576**-0.5,
            sparse_block_size=1,
            block_table=table,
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
            return_softmax_lse=False,
        )[0]
        .cpu()
        .float()
    )
    assert torch.isfinite(reference).all()
    print("STAGE native_reference_pass", flush=True)
    rows = []
    for control in (16384, 2080):
        for mode in ("resident", "host_miss", "host_install", "current_commit"):
            membership = torch.zeros((1, control + 16), dtype=torch.int16)
            membership[0, control + 6] = 4096
            membership[0, control + 8] = 1
            codes = torch.arange(1, 2049, dtype=torch.int16) if control == 2080 else torch.ones(2048, dtype=torch.int16)
            if mode == "host_miss":
                codes.zero_()
            elif mode == "host_install":
                codes.neg_()
            membership[0, control - 2048 : control] = codes
            if mode == "current_commit":
                membership[0, control + 11] = 4095
                membership[0, control + 13] = 1
                membership[0, control + 14] = 4095
                membership[0, control + 15] = 0x5A57
            inputs = dict(
                query=q,
                kv_cache=cache.reshape(32, 128, 656),
                host_kv_cache=host,
                topk_indices=topk,
                membership=membership.npu(),
                block_table=table,
                block_status=torch.zeros((1, 1), dtype=torch.int32, device="npu"),
                host_block_table=table,
                actual_seq_lengths_query=qlen,
                actual_seq_lengths_kv=klen,
                stable_prefix_lens=klen,
                scale_value=576**-0.5,
                resident_indices=topk.unsqueeze(1),
                resident_seq_lengths=klen,
                membership_control_offset=control,
                output_tokens=0,
            )

            def reset(mode=mode):
                host.view(torch.uint8).copy_(raw)
                cache.view(torch.uint8).copy_(payload.view(torch.uint8).npu())
                if mode in ("host_miss", "host_install"):
                    cache.view(torch.uint8).zero_()
                if mode == "current_commit":
                    host.view(torch.uint8)[-1, -1].zero_()
                torch.npu.synchronize()

            def verify(output, execution, control=control, mode=mode):
                torch.npu.synchronize()
                result = output.cpu().float()
                diff = (result - reference).abs().max().item()
                assert torch.isfinite(result).all() and torch.allclose(result, reference, atol=0.02, rtol=0.02), (
                    control,
                    mode,
                    execution,
                    diff,
                )
                if mode == "host_install":
                    assert torch.equal(cache.view(torch.uint8)[:16].cpu(), payload.view(torch.uint8)[:16])
                if mode == "current_commit":
                    assert torch.equal(host.view(torch.uint8)[-1, -1], raw[-1, -1])
                row = dict(control=control, mode=mode, execution=execution, max_abs_diff=diff, passed=True)
                rows.append(row)
                print(json.dumps(row), flush=True)

            print(f"STAGE case {control} {mode} eager_start", flush=True)
            reset()
            verify(op(**inputs), "eager")
            reset()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                output = op(**inputs)
            for replay in range(2):
                reset()
                graph.replay()
                verify(output, f"graph-{replay}")
            del graph, output, inputs
    torch.npu.synchronize()
    return dict(status="PASS", checks=rows, max_memory_allocated=torch.npu.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--library")
    parser.add_argument("--operator", default="_C_ascend.sfa_offload")
    args = parser.parse_args()
    torch.npu.set_device(0)
    config = offload.OffloadConfig()
    config.device_id = 0
    config.reserve_size = 64 * 1024 * 1024
    config.alloc_size = config.reserve_size
    config.world_size = 1
    config.rank_id = 0
    config.scene = offload.Scene.SHARED
    print("STAGE offload_initialize", flush=True)
    assert offload.initialize(config) == 0
    print("STAGE offload_ready", flush=True)
    try:
        result = run(args)
        Path(args.result).write_text(json.dumps(result, indent=2) + "\n")
    finally:
        torch.npu.synchronize()
        gc.collect()
        print("STAGE offload_close", flush=True)
        offload.uninitialize()
        print("STAGE offload_closed", flush=True)


if __name__ == "__main__":
    main()
