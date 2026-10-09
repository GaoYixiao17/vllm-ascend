# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Replay full-model 64K offload decode and collect an independent DP0 profile."""

import argparse
import csv
import hashlib
import json
import os
import shlex
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
REPO = BUNDLE.parents[1]
COUNTERS = (
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
)


def fetch(port, endpoint):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{endpoint}", timeout=10) as response:
        return response.read()


def counter(raw, name):
    return sum(float(line.rsplit(" ", 1)[1]) for line in raw.splitlines() if line.startswith(name + "{"))


def build_arguments(options):
    """Use the measured TP1/DP16/EP16 C8 configuration; vary only BS and budget."""
    # 64K/128 = 512 prefix blocks, plus five decode blocks and shared headroom.
    blocks = options.num_gpu_blocks or (517 * options.local_bs + 8)
    args = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(options.model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(options.port),
        "--served-model-name",
        "glm-full-li-c8",
        "--tensor-parallel-size",
        "1",
        "--data-parallel-size",
        "16",
        "--data-parallel-size-local",
        "16",
        "--api-server-count",
        "1",
        "--enable-expert-parallel",
        "--quantization",
        "ascend",
        "--trust-remote-code",
        "--no-enable-prefix-caching",
        "--seed",
        "1024",
        "--max-model-len",
        "67584",
        "--max-num-seqs",
        str(options.local_bs),
        "--max-num-batched-tokens",
        str(4 * options.local_bs),
        "--gpu-memory-utilization",
        str(options.memory_utilization),
        "--kv-cache-dtype",
        "int8",
        "--attention-config",
        json.dumps({"indexer_kv_dtype": "int8"}),
        "--speculative-config",
        json.dumps({"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": True}),
        "--additional-config",
        json.dumps(
            {
                "enable_fused_mc2": 0,
                "sparse_kv_offload_config": {
                    "enabled": True,
                    "lookup_backend": "turbo_lookup",
                    "async_maintain": True,
                    "keep_device_kv_cache": False,
                    "dram_size_per_dp_GB": 48,
                    "topk_buffer_size": 4096,
                },
            }
        ),
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "SfaRemoteD2HConnector",
                "kv_role": "kv_consumer",
                "kv_port": 43310,
                "engine_id": "matrix-turbo-no-prefetch-exact",
                "kv_connector_extra_config": {
                    "transfer_backend": "memfabric",
                    "memfabric_transfer_protocol": "sdma",
                    "use_layerwise": True,
                },
            }
        ),
        "--compilation-config",
        json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4 * options.local_bs]}),
        "--num-gpu-blocks-override",
        str(blocks),
    ]
    return args, blocks


def check_inputs(input_path, snapshot):
    summary = json.loads((input_path / "capture_summary.json").read_text())
    manifest = json.loads((snapshot / "manifest.json").read_text())
    tokens = json.loads((input_path / "tokenize.json").read_text())["tokens"]
    assert len(tokens) == manifest["prompt_tokens"] == 65536
    assert summary["status"] == "captured_rank_consistency_passed"
    assert hashlib.sha256((input_path / "request.json").read_bytes()).hexdigest() == summary["request_sha256"]
    assert len(manifest["layers"]) == 79
    for layer in manifest["layers"]:
        assert (snapshot / layer["file"]).is_file(), layer["file"]
    print("64K snapshot/input check passed: 79 layers, 65536 tokens", flush=True)


def prepare(options):
    """Generate isolated worker hooks and record the exact launch and source."""
    run = options.output.resolve()
    model_config = json.loads((options.model / "config.json").read_text())
    if model_config["num_hidden_layers"] != 78:
        raise ValueError("This replay supports the full 78-layer GLM-5.2 checkpoint")
    args, blocks = build_arguments(options)
    run.mkdir(parents=True, exist_ok=False)
    config = {
        "port": options.port,
        "prefetch": False,
        "args": args,
        "capacity": options.local_bs,
        "num_gpu_blocks": blocks,
        "model": str(options.model.resolve()),
        "main_layers": 78,
        "input": str(options.input.resolve()),
        "snapshot": str(options.snapshot.resolve()),
    }
    (run / "config.json").write_text(json.dumps(config, indent=2))
    (run / "control.json").write_text(json.dumps({"label": "startup", "bs": options.local_bs, "profile": False}))
    boot = run / "bootstrap"
    boot.mkdir()
    (boot / "sitecustomize.py").write_text((BUNDLE / "worker_bootstrap.py").read_text())
    (boot / "benchmark_paths.py").write_text(
        "from pathlib import Path\n"
        + "\n".join(
            [
                f"RUN = Path({str(run)!r})",
                f"INPUT = Path({str(options.input.resolve())!r})",
                f"SNAPSHOT = Path({str(options.snapshot.resolve())!r})",
                "BINDING_DIR = None"
                if options.binding_dir is None
                else f"BINDING_DIR = Path({str(options.binding_dir.resolve())!r})",
            ]
        )
        + "\n"
    )
    launch = ["#!/usr/bin/env bash", "set -eo pipefail"]
    if options.env:
        launch.append("source " + shlex.quote(str(options.env.resolve())))
    launch.append(
        "export PYTHONPATH=" + shlex.quote(str(boot) + ":" + str(BUNDLE) + ":" + str(REPO)) + ":${PYTHONPATH:-}"
    )
    if options.binding_dir:
        launch.append(
            "export LD_LIBRARY_PATH=" + shlex.quote(str(options.binding_dir.resolve())) + ":${LD_LIBRARY_PATH:-}"
        )
    launch += [
        "export HCCL_BUFFSIZE=512 VLLM_PORT=55710 VLLM_DP_MASTER_PORT=55810 VLLM_NO_USAGE_STATS=1",
        "cd " + shlex.quote(str(REPO)),
        "exec numactl --interleave=all " + shlex.join(args),
        "",
    ]
    (run / "launch.sh").write_text("\n".join(launch))
    provenance = {
        "repo_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "snapshot": str(options.snapshot.resolve()),
        "script_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in BUNDLE.glob("*.py")},
    }
    if options.env:
        provenance["env_path"] = str(options.env.resolve())
        provenance["env_sha256"] = hashlib.sha256(options.env.read_bytes()).hexdigest()
    if options.binding_dir:
        provenance["binding_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in options.binding_dir.glob("*.so")
        }
    (run / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (run / "source.diff").write_bytes(subprocess.check_output(["git", "diff", "HEAD"], cwd=REPO))
    return run, config


def measure(run, config, label, profiling=False):
    (run / "control.json").write_text(json.dumps({"label": label, "bs": config["capacity"], "profile": profiling}))
    before = fetch(config["port"], "/metrics")
    (run / (label + "-metrics-before.txt")).write_bytes(before)
    with (run / (label + "-client.log")).open("w") as log:
        subprocess.run(
            [
                sys.executable,
                str(BUNDLE / "client.py"),
                "--port",
                str(config["port"]),
                "--input",
                config["input"],
                "--output-root",
                str(run),
                "--local-bs",
                str(config["capacity"]),
                "--run",
                label,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
        )
    after = fetch(config["port"], "/metrics")
    (run / (label + "-metrics-after.txt")).write_bytes(after)
    result = json.loads((run / label / "summary.json").read_text())
    assert result["completed"] == 16 * config["capacity"] and result["every_dp_reached_local_bs"]
    result["counters"] = {name: counter(after.decode(), name) - counter(before.decode(), name) for name in COUNTERS}
    print(label, result["mean_stable_tpot_ms"], flush=True)
    return result


def main():
    # Warmup and profiling are separate from the three measured decode rounds.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env", type=Path, help="Source this shell fragment before launching vLLM")
    parser.add_argument("--binding-dir", type=Path, help="Optional directory containing a matching Torch extension")
    parser.add_argument("--model", type=Path, default=Path("/data/model/GLM-5.2-w4a8c8"))
    parser.add_argument(
        "--input", type=Path, required=True, help="Directory with request/tokenize/capture_summary JSON"
    )
    parser.add_argument(
        "--snapshot", type=Path, help="KV manifest/payload directory; defaults to the capture summary path"
    )
    parser.add_argument("--port", type=int, default=8440)
    parser.add_argument("--memory-utilization", type=float, default=0.95)
    parser.add_argument("--num-gpu-blocks", type=int)
    parser.add_argument("--local-bs", type=int, default=10)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args()
    if options.local_bs <= 0 or not 0 < options.memory_utilization <= 1:
        parser.error("local-bs must be positive and memory-utilization must be in (0, 1]")
    if options.num_gpu_blocks is not None and options.num_gpu_blocks <= 0:
        parser.error("num-gpu-blocks must be positive")
    if options.env:
        assert options.env.is_file(), options.env
    if options.binding_dir:
        assert options.binding_dir.is_dir(), options.binding_dir
    if options.snapshot is None:
        options.snapshot = Path(json.loads((options.input / "capture_summary.json").read_text())["snapshot"])
    check_inputs(options.input, options.snapshot)
    run, config = prepare(options)
    print("Output:", run, flush=True)
    if options.prepare_only:
        return
    with (run / "service.log").open("w") as log:
        process = subprocess.Popen(
            ["bash", str(run / "launch.sh")], stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    (run / "server.pid").write_text(str(process.pid))
    try:
        deadline = time.monotonic() + 7200
        while True:
            if process.poll() is not None:
                raise RuntimeError("Server exited; see " + str(run / "service.log"))
            if "EngineCore failed to start." in (run / "service.log").read_text(errors="replace"):
                raise RuntimeError("Engine initialization failed; see service.log")
            try:
                fetch(config["port"], "/health")
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Model startup timed out")
                time.sleep(3)
        checks = list(run.glob("runtime-c8-dp*.json"))
        assert len(checks) == 16
        assert all(json.loads(path.read_text())["enable_sparse_li_c8"] for path in checks)
        prefix = f"bs{options.local_bs}"
        measure(run, config, prefix + "-r0")
        audit = json.loads((run / f"graph-bs{options.local_bs}-dp0.json").read_text())
        assert audit["graph_tokens"] == 4 * options.local_bs and "FULL" in audit["graph_mode"], audit
        rounds = [measure(run, config, f"{prefix}-r{i}") for i in (1, 2, 3)]
        counts = {key: sum(row["counters"][key] for row in rounds) for key in COUNTERS}
        drafts, proposed, accepted = (counts[key] for key in COUNTERS)
        result = {
            "model": config["model"],
            "main_layers": config["main_layers"],
            "local_bs": options.local_bs,
            "global_bs": 16 * options.local_bs,
            "prompt_tokens": 65536,
            "output_tokens": 512,
            "stable_token_window": [64, 448],
            "round_tpot_ms": [row["mean_stable_tpot_ms"] for row in rounds],
            "tpot_ms": statistics.mean(row["mean_stable_tpot_ms"] for row in rounds),
            "aggregate_tps": statistics.mean(row["steady_global_tps"] for row in rounds),
            "mtp_acceptance": accepted / proposed if proposed else None,
            "tokens_per_step": 1 + accepted / drafts if drafts else None,
            "graph_audit": audit,
            "prefetch": False,
            "tps_definition": "sum of per-request steady output token rates across 16 ranks",
        }
        (run / "summary.json").write_text(json.dumps(result, indent=2))
        measure(run, config, prefix + "-profile", profiling=True)
        folder = run / (prefix + "-profile/profile")
        assert (folder / "collection.done").exists(), "Profile hook did not finish"
        with (run / "profile-parse.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from torch_npu.profiler.profiler import analyse; "
                    'import sys; analyse(sys.argv[1], max_process_number=8, export_type="text")',
                    str(folder),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=600,
            )
        paths = list(folder.rglob("kernel_details.csv"))
        assert paths, "No kernel_details.csv after profile parsing"
        with paths[-1].open() as stream:
            rows = list(csv.DictReader(stream))
        decode_steps = sum("rejection_greedy_sample_triton" in row["Name"] for row in rows)
        assert decode_steps >= 10, decode_steps
        assert any("LightningIndexerQuant" in row["Type"] for row in rows)
        result.update(profile=str(paths[-1]), profiled_decode_steps=decode_steps)
        (run / "summary.json").write_text(json.dumps(result, indent=2))
        subprocess.run([sys.executable, str(BUNDLE / "check_repeatability.py"), str(run)], check=True)
        analysis = run / "profile-analysis.json"
        subprocess.run(
            [sys.executable, str(BUNDLE / "analyze_profile.py"), str(paths[-1]), "--output", str(analysis)], check=True
        )
        subprocess.run(
            [
                sys.executable,
                str(BUNDLE / "write_profile_reports.py"),
                str(analysis),
                str(run / "summary.json"),
                "--output",
                str(run),
            ],
            check=True,
        )
        complete_steps = json.loads(analysis.read_text())["complete_steps"]
        assert complete_steps >= 10, complete_steps
        result["profiled_decode_steps"] = complete_steps
        result["status"] = "passed"
        (run / "summary.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == "__main__":
    main()
