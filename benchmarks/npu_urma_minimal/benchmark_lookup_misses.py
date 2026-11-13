#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Matched Lookup -> descriptor plan -> real URMA GET timing (not SFA/Decode).

State restoration, remote upload and byte verification are outside NPU timing.
Both variants use actual URMA. The baseline uses the original dense planner.
"""

import argparse
import hashlib
import json
import statistics
import subprocess
from pathlib import Path
from types import SimpleNamespace


def matrix(smoke=False, smoke_rows=1):
    return [
        dict(rows=q, hit_rate=rate, overlap=overlap)
        for q in ((smoke_rows,) if smoke else (1, 4))
        for rate in (0.0, 0.9, 1.0)
        for overlap in (("high",) if smoke and smoke_rows == 1 else ("low", "high"))
    ]


def manifest(args):
    root = Path(__file__).resolve().parents[2]

    def git(*command):
        return subprocess.check_output(["git", "-C", str(root), *command])

    files = [
        "benchmarks/npu_urma_minimal/benchmark_lookup_misses.py",
        "csrc/torch_binding.cpp",
        "csrc/torch_binding_meta.cpp",
        "csrc/attention/dsa_lookup/dsa_lookup_torch_adpt.h",
        "csrc/attention/dsa_lookup/op_host/dsa_lookup_proto.cpp",
        "csrc/attention/dsa_lookup/op_host/dsa_lookup_tiling.cpp",
        "csrc/attention/dsa_lookup/op_kernel/arch35/dsa_lookup_simt.h",
        "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/kvio_descriptors.py",
        "csrc/kvio_urma/runtime.cpp",
        "csrc/kvio_urma/kernel.cpp",
        "vllm_ascend/ops/triton/kvio_plan.py",
        "vllm_ascend/ops/triton/kvio_miss_plan.py",
        "vllm_ascend/ops/triton/kvio_logical_plan.py",
        "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/kvio_urma.py",
    ]
    artifacts = {}
    for name in ("library", "kernel"):
        value = getattr(args, name)
        if value:
            artifacts[name] = hashlib.sha256(Path(value).read_bytes()).hexdigest()
    sources = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in files}
    if args.source_manifest:
        provenance = json.loads(args.source_manifest.read_text())
        if provenance["sources"] != sources:
            raise ValueError("Source snapshot differs from the supplied provenance manifest")
    else:
        provenance = dict(
            checkout=git("rev-parse", "HEAD").decode().strip(),
            dirty_patch_sha256=hashlib.sha256(git("diff", "HEAD")).hexdigest(),
        )
    return dict(
        artifacts=artifacts,
        scope="Lookup_descriptor_GET_chain_only",
        baseline="57b2dcf8a622b8eb1b49da2bf2eb18dfe0e6ba3c",
        checkout=provenance["checkout"],
        dirty_patch_sha256=provenance["dirty_patch_sha256"],
        sources=sources,
        cases=matrix(args.smoke, args.smoke_rows),
        source_tokens=max(4096, args.smoke_rows * 2048) if args.smoke else 65536,
        topk=2048,
        token_bytes=576,
        aivs=args.aivs,
        warmup=args.warmup,
        iterations=args.iterations,
        rounds=1 if args.smoke and not args.measure else 2,
        native_abi=4,
        window=args.window,
        smoke=args.smoke,
        timing="NPU events; reset/upload/checks excluded",
        status="PREPARED_NOT_MEASURED",
    )


def run_case(args, case, export):
    import torch
    import torch_npu  # noqa: F401
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_urma import KVIOPrimitiveURMA

    q, topk, page, width = case["rows"], 2048, 128, 576
    source_tokens = max(4096, q * topk) if args.smoke else 65536
    slots, stride = 8192 + q * topk, 8192 + q * topk + 3 * page
    options = dict(dtype=torch.int32, device="npu")
    query_cpu = torch.arange(topk).repeat(q, 1)
    if case["overlap"] == "low":
        query_cpu += torch.arange(q)[:, None] * topk
    hits = torch.unique(query_cpu[:, : int(topk * case["hit_rate"])])
    resident = torch.cat((torch.arange(4096), torch.arange(slots // 2, slots // 2 + 4096)))[: len(hits)]
    index = torch.full((1, 81920), -1, **options)
    reverse = torch.full((1, slots), -1, **options)
    initial_free = (
        torch.arange(q, **options)[:, None, None] * 1024
        + torch.arange(2, **options)[None, :, None] * (slots // 2)
        + torch.arange(1024, **options)[None, None, :]
        + 4096
    ).flatten()[None]
    free = initial_free.clone()
    heads = torch.zeros((1, q * 2 * 16), **options)
    initial_index = index.clone()
    initial_reverse = reverse.clone()
    initial_index[0, hits.to("npu")] = resident.to("npu", dtype=torch.int32)
    initial_reverse[0, resident.to("npu")] = hits.to("npu", dtype=torch.int32)
    query = query_cpu.to("npu", dtype=torch.int32)
    ids = torch.ones(1, device="npu", dtype=torch.int64)
    lengths = torch.tensor([source_tokens + q], **options)
    cumulative = torch.tensor([q], **options)
    table = torch.arange(81920 // page, **options)[None]
    local = torch.empty((1, stride, 1, width), device="npu", dtype=torch.uint8)
    config = SimpleNamespace(
        kvio_urma_endpoint=args.endpoint,
        kvio_urma_library=args.library,
        kvio_urma_kernel=args.kernel,
        kvio_urma_device=getattr(args, "urma_device", "udmac0d1e2"),
        kvio_urma_aivs=args.aivs,
        kvio_urma_window=getattr(args, "window", 16),
    )
    capacity = max(4096, q * topk) if args.smoke else 131072
    primitive = KVIOPrimitiveURMA((local,), source_tokens * width, config, max_io=capacity)
    # Upload through the same real NPU PUT path, one bounded chunk at a time.
    ws = primitive.workspace
    source = (
        (torch.arange(source_tokens * width, dtype=torch.int32) % 251).to(torch.uint8).reshape(source_tokens, width)
    )
    source_npu = source.to("npu")
    # Registering source separately avoids using the resident KV buffer as ingress scratch.
    upload = KVIOPrimitiveURMA((source_npu,), source_tokens * width, config, max_io=capacity)
    try:
        up = upload.workspace
        up.io_nums.copy_(torch.tensor([1, 0], device="npu", dtype=torch.int64))
        up.mr_ids[0] = 0
        up.mr_offsets[0] = 0
        up.block_lengths[0] = source_tokens * width
        up.remote_offsets[0] = 0
        from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_descriptors import PUT_OPCODE

        upload.transfer(PUT_OPCODE)
        torch.npu.synchronize()
        assert int(up.error_code.cpu()[0]) == 0
    finally:
        upload.close()
    ready = torch.empty((q, 1, 2096), device="npu", dtype=torch.int16)
    keymeta = torch.tensor([0, source_tokens // page], dtype=torch.int64)
    empty = torch.empty(0, device="npu", dtype=torch.uint8)
    samples = {p: [] for p in ["lookup_us", "plan_us", "get_us", "chain_us"]}
    signature = None
    try:
        for trial in range(args.warmup + args.iterations):
            index.copy_(initial_index)
            reverse.copy_(initial_reverse)
            free.copy_(initial_free)
            heads.zero_()
            local.fill_(0xA5)
            if hits.numel():
                local.view(stride, width).index_copy_(0, resident.to("npu"), source_npu[hits.to("npu")])
            torch.npu.synchronize()
            events = [torch.npu.Event(enable_timing=True) for _ in range(4)]
            events[0].record()
            result = torch.ops._C_ascend.dsa_lookup_prepare_plan(
                index,
                reverse,
                free,
                heads,
                query,
                ids,
                lengths,
                cumulative,
                table,
                q - 1,
                stride,
                False,
                False,
                True,
                0,
                export,
            )
            events[1].record()
            member, packed = result[1].unsqueeze(1), result[2]
            offset = q * (2048 + 6)
            expanded_query = packed[offset : offset + q * 2048].view(q, 2048)
            offset += q * 2048 + q + q + 2 * q
            prefixes = packed[offset : offset + 3 * q].view(3, q)[0]
            token_table = packed[offset + 3 * q : offset + 3 * q + q * table.shape[1]].view(q, -1)
            primitive.plan(
                expanded_query,
                member,
                prefixes,
                token_table,
                local,
                empty,
                keymeta,
                keymeta,
                ready,
                page,
                2080,
                32,
                key_mr_id=0,
                value_mr_id=0,
                miss_ranks=result[3] if export else None,
            )
            events[2].record()
            primitive.transfer()
            events[3].record()
            events[3].synchronize()
            assert int(ws.error_code.cpu()[0]) == 0
            count = int(ws.io_nums.cpu()[0])
            assert int(ws.wait_out.cpu()[0]) == count
            want = q * (topk - int(topk * case["hit_rate"]))
            assert count == want, (count, want)
            descriptors = torch.stack((ws.mr_ids[:count], ws.mr_offsets[:count], ws.block_lengths[:count]), 1).cpu()
            remote = ws.remote_offsets[:count].cpu()
            signature = hashlib.sha256(descriptors.numpy().tobytes() + remote.numpy().tobytes()).hexdigest()
            codes = ready[:, :, 32:2080].view(q, topk).cpu().to(torch.int64)
            actual = local.view(stride, width).cpu()
            for row in range(q):
                torch.testing.assert_close(actual[codes[row] - 1], source[query_cpu[row]])
            if trial >= args.warmup and (not args.smoke or getattr(args, "measure", False)):
                for key, a, b in [("lookup_us", 0, 1), ("plan_us", 1, 2), ("get_us", 2, 3), ("chain_us", 0, 3)]:
                    samples[key].append(events[a].elapsed_time(events[b]) * 1000)
        stats = {
            k: dict(p50=statistics.median(v), p95=sorted(v)[max(0, int(len(v) * 0.95) - 1)])
            for k, v in samples.items()
            if v
        }
        return dict(
            **case,
            variant="exported_misses" if export else "dense_baseline",
            statistics=stats,
            descriptor_sha256=signature,
            descriptors=count,
            status="PASS",
            samples=samples,
            peak_allocated_bytes=torch.npu.max_memory_allocated(),
            peak_reserved_bytes=torch.npu.max_memory_reserved(),
        )
    finally:
        primitive.close()


def main(args):
    if args.smoke:
        args.aivs = 2
        if not args.measure:
            args.warmup, args.iterations = 0, 1
    args.output.mkdir(parents=True, exist_ok=False)
    data = manifest(args)
    (args.output / "manifest.json").write_text(json.dumps(data, indent=2) + "\n")
    if args.prepare_only:
        return
    if not all((args.endpoint, args.library, args.kernel)):
        raise ValueError("Real endpoint/library/kernel are required")
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    if args.smoke:
        torch.npu.set_per_process_memory_fraction(0.005)
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    from triton.tools.get_ascend_devices import is_compile_on_910_95

    device_name = torch.npu.get_device_name(0)
    if "950" in device_name and not is_compile_on_910_95:
        raise RuntimeError("Triton import-time A5 detection failed; provide functioning npu-smi before Python starts")
    data["runtime"] = dict(
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        device=device_name,
        triton_a5_detection=bool(is_compile_on_910_95),
    )
    data["lookup_schema"] = str(torch.ops._C_ascend.dsa_lookup_prepare_plan.default._schema)
    (args.output / "manifest.json").write_text(json.dumps(data, indent=2) + "\n")
    results = []
    for repetition in range(1 if args.smoke and not args.measure else 2):
        for case in matrix(args.smoke, args.smoke_rows):
            pair = [run_case(args, case, variant) for variant in (False, True)]
            assert pair[0]["descriptor_sha256"] == pair[1]["descriptor_sha256"]
            results.extend(dict(round=repetition, **v) for v in pair)
            (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    data["status"] = "CORRECTNESS_PASS_NO_PERFORMANCE_CLAIM" if args.smoke and not args.measure else "PASS"
    (args.output / "manifest.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, help="Verified source provenance for an exported snapshot")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Small source pool, two URMA AIVs; correctness only")
    parser.add_argument("--smoke-rows", type=int, choices=(1, 4), default=1)
    for field in ["endpoint", "library", "kernel"]:
        parser.add_argument("--" + field)
    parser.add_argument("--urma-device", default="udmac0d1e2", help="Local NPU-side RA endpoint; topology-dependent")
    parser.add_argument("--aivs", type=int, default=64)
    parser.add_argument("--window", type=int, choices=(1, 2, 4, 8, 16), default=16)
    parser.add_argument("--measure", action="store_true", help="Collect two timing rounds, including with --smoke")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    main(parser.parse_args())
