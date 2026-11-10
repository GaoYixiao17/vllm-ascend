# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Replay full-model 64K offload decode and collect independent rank profiles."""

import argparse
import concurrent.futures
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
REPLAY_MAX_MODEL_LEN = 67584
REPLAY_BLOCK_SIZE = 128
# A5 host has eight cards; the historical A3 acceptance used sixteen.
DP_SIZE = 8  # overridden by --dp-size
REPLAY_TOPK = 2048
REPLAY_STABLE_WINDOW = (80, 464)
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
    backend = getattr(options, "transfer_backend", "memfabric")
    mock = getattr(options, "kvio_mock", False)
    eager = getattr(options, "enforce_eager", False)
    if backend == "kvio" and not mock:
        raise ValueError("KVIO acceptance requires --kvio-mock")
    if mock and backend != "kvio":
        raise ValueError("--kvio-mock requires --transfer-backend kvio")
    # 64K/128 = 512 prefix blocks, plus five decode blocks and shared headroom.
    # Reserve the pool's null block as well as one max-length request.
    minimum_blocks = (REPLAY_MAX_MODEL_LEN + REPLAY_BLOCK_SIZE - 1) // REPLAY_BLOCK_SIZE + 1
    blocks = options.num_gpu_blocks or max(517 * options.local_bs + 8, minimum_blocks)
    offload = {
        "enabled": True,
        "lookup_backend": "turbo_lookup",
        "async_maintain": True,
        "keep_device_kv_cache": False,
        "dram_size_per_dp_GB": 48,
        "topk_buffer_size": 4096,
        "prefetch_indexshare_kv": False,
        "enable_prefetch_with_hidden_states": False,
        "prefetch_top_k": REPLAY_TOPK,
    }
    indexshare = getattr(options, "prefetch_indexshare_kv", False)
    prediction = getattr(options, "prefetch_hidden_states", False)
    if indexshare or prediction:
        offload.update(prefetch_indexshare_kv=indexshare, enable_prefetch_with_hidden_states=prediction)
    if prediction:
        offload["prefetch_top_k"] = REPLAY_TOPK
    if backend == "kvio":
        if indexshare or prediction:
            raise ValueError("KVIO mock acceptance currently requires both prefetch options disabled")
        offload.update(transfer_backend="kvio", kvio_mock=True)
    transfer = {
        "kv_connector": "KVIOMockSnapshotConnector" if backend == "kvio" else "SfaRemoteD2HConnector",
        "kv_role": "kv_consumer",
        "kv_port": getattr(options, "kv_port", 43310),
        "engine_id": "matrix-turbo-no-prefetch-exact",
        "kv_connector_extra_config": {"transfer_backend": backend, "use_layerwise": True},
    }
    if backend == "memfabric":
        transfer["kv_connector_extra_config"]["memfabric_transfer_protocol"] = "sdma"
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
        str(DP_SIZE),
        "--data-parallel-size-local",
        str(DP_SIZE),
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
        str(REPLAY_MAX_MODEL_LEN),
        "--max-num-seqs",
        str(options.local_bs),
        "--max-num-batched-tokens",
        str(4 * options.local_bs),
        "--gpu-memory-utilization",
        str(options.memory_utilization),
        "--kv-cache-dtype",
        options.cache_dtype,
        "--attention-config",
        json.dumps({"indexer_kv_dtype": options.cache_dtype}),
        "--speculative-config",
        json.dumps({"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": True}),
        "--additional-config",
        json.dumps({"enable_fused_mc2": 0, "sparse_kv_offload_config": offload}),
        "--kv-transfer-config",
        json.dumps(transfer),
        "--compilation-config",
        json.dumps(
            {"cudagraph_mode": "NONE", "cudagraph_capture_sizes": []}
            if eager
            else {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4 * options.local_bs]}
        ),
        "--num-gpu-blocks-override",
        str(blocks),
    ]
    if eager:
        args.append("--enforce-eager")
    if backend == "kvio":
        args.append("--no-async-scheduling")
    return args, blocks


def check_inputs(input_path, snapshot, main_layers):
    summary = json.loads((input_path / "capture_summary.json").read_text())
    manifest = json.loads((snapshot / "manifest.json").read_text())
    tokens = json.loads((input_path / "tokenize.json").read_text())["tokens"]
    assert len(tokens) == manifest["prompt_tokens"] == 65536
    assert summary["status"] == "captured_rank_consistency_passed"
    assert hashlib.sha256((input_path / "request.json").read_bytes()).hexdigest() == summary["request_sha256"]
    expected_layers = main_layers + 1
    assert len(manifest["layers"]) == expected_layers, (len(manifest["layers"]), expected_layers)
    for layer in manifest["layers"]:
        assert (snapshot / layer["file"]).is_file(), layer["file"]
    print(f"64K snapshot/input check passed: {expected_layers} layers, 65536 tokens", flush=True)


def prepare(options):
    """Generate isolated worker hooks and record the exact launch and source."""
    run = options.output.resolve()
    model_config = json.loads((options.model / "config.json").read_text())
    main_layers = int(model_config["num_hidden_layers"])
    if main_layers <= 0:
        raise ValueError(f"Invalid num_hidden_layers in model config: {main_layers}")
    args, blocks = build_arguments(options)
    run.mkdir(parents=True, exist_ok=False)
    config = {
        "port": options.port,
        "prefetch": getattr(options, "prefetch_hidden_states", False),
        "args": args,
        "capacity": options.local_bs,
        "num_gpu_blocks": blocks,
        "model": str(options.model.resolve()),
        "main_layers": main_layers,
        "profile_ranks": getattr(options, "profile_ranks", [0]),
        "input": str(options.input.resolve()),
        "snapshot": str(options.snapshot.resolve()),
        "transfer_backend": getattr(options, "transfer_backend", "memfabric"),
        "kvio_mock": getattr(options, "kvio_mock", False),
        "enforce_eager": getattr(options, "enforce_eager", False),
    }
    (run / "config.json").write_text(json.dumps(config, indent=2))
    (run / "control.json").write_text(json.dumps({"label": "startup", "bs": options.local_bs, "profile": False}))
    boot = run / "bootstrap"
    boot.mkdir()
    bootstrap = "kvio_worker_bootstrap.py" if config["transfer_backend"] == "kvio" else "worker_bootstrap.py"
    (boot / "sitecustomize.py").write_text((BUNDLE / bootstrap).read_text())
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
    if getattr(options, "opp", None):
        packages = options.opp.split(":")
        launch.append("export ASCEND_CUSTOM_OPP_PATH=" + shlex.quote(options.opp) + ":${ASCEND_CUSTOM_OPP_PATH:-}")
        libraries = ":".join(str(Path(package) / "op_api/lib") for package in packages)
        launch.append("export LD_LIBRARY_PATH=" + shlex.quote(libraries) + ":${LD_LIBRARY_PATH:-}")
    if options.binding_dir:
        launch.append(
            "export LD_LIBRARY_PATH=" + shlex.quote(str(options.binding_dir.resolve())) + ":${LD_LIBRARY_PATH:-}"
        )
    if options.visible_devices:
        launch.append("export ASCEND_RT_VISIBLE_DEVICES=" + shlex.quote(options.visible_devices))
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
    (run / "control.json").write_text(
        json.dumps(
            {"label": label, "bs": config["capacity"], "profile": profiling, "profile_ranks": config["profile_ranks"]}
        )
    )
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
                "--dp-size",
                str(DP_SIZE),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
        )
    after = fetch(config["port"], "/metrics")
    (run / (label + "-metrics-after.txt")).write_bytes(after)
    result = json.loads((run / label / "summary.json").read_text())
    assert result["completed"] == DP_SIZE * config["capacity"] and result["every_dp_reached_local_bs"]
    result["counters"] = {name: counter(after.decode(), name) - counter(before.decode(), name) for name in COUNTERS}
    print(label, result["mean_stable_tpot_ms"], flush=True)
    return result


def parse_profiles(folder, ranks):
    """Parse captured rank directories after the inference process has exited."""

    def parse(rank):
        directory = folder / f"dp{rank}"
        assert (directory / "collection.done").is_file(), f"Rank {rank} profile did not finish"
        with (folder.parent / f"parse-dp{rank}.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from torch_npu.profiler.profiler import analyse; import sys; "
                    'analyse(sys.argv[1], max_process_number=2, export_type="text")',
                    str(directory),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=1200,
            )
        paths = list(directory.rglob("kernel_details.csv"))
        assert len(paths) == 1, paths
        return paths[0]

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(ranks))) as pool:
        return list(pool.map(parse, ranks))


def main():
    global DP_SIZE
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
    parser.add_argument("--kv-port", type=int, default=43310)
    parser.add_argument("--opp", help="Prepend matching custom operator vendor package paths (colon separated)")
    parser.add_argument("--profile-ranks", type=int, nargs="+", default=[0], help="DP ranks to profile (default: 0)")
    parser.add_argument("--no-profile", action="store_true", help="Only run warmup and the three timing rounds")
    parser.add_argument("--memory-utilization", type=float, default=0.95)
    parser.add_argument("--num-gpu-blocks", type=int)
    parser.add_argument("--local-bs", type=int, default=10)
    parser.add_argument("--dp-size", type=int, default=DP_SIZE, help="Data-parallel size (cards used)")
    parser.add_argument("--visible-devices", help="ASCEND_RT_VISIBLE_DEVICES value, e.g. 6,7")
    parser.add_argument("--prefetch-indexshare-kv", action="store_true", help="Prefetch exact IndexShare follower KV")
    parser.add_argument(
        "--prefetch-hidden-states", action="store_true", help="Predict and prefetch the next group leader KV"
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--transfer-backend", choices=["memfabric", "kvio"], default="memfabric")
    parser.add_argument("--kvio-mock", action="store_true", help="Use descriptor-driven device copies; no network I/O")
    parser.add_argument("--enforce-eager", action="store_true", help="Disable target Graph capture")
    parser.add_argument(
        "--cache-dtype",
        choices=["int8", "fp8"],
        default="int8",
        help="Packed C8 main/indexer KV dtype; both must match",
    )
    options = parser.parse_args()
    if options.dp_size <= 0:
        parser.error("dp-size must be positive")
    DP_SIZE = options.dp_size
    if len(set(options.profile_ranks)) != len(options.profile_ranks) or any(
        rank not in range(DP_SIZE) for rank in options.profile_ranks
    ):
        parser.error(f"profile-ranks must be distinct DP ranks in [0, {DP_SIZE - 1}]")
    if options.local_bs <= 0 or not 0 < options.memory_utilization <= 1:
        parser.error("local-bs must be positive and memory-utilization must be in (0, 1]")
    if options.prefetch_hidden_states and not options.prefetch_indexshare_kv:
        parser.error("prefetch-hidden-states requires prefetch-indexshare-kv")
    try:
        build_arguments(options)
    except ValueError as error:
        parser.error(str(error))
    if options.num_gpu_blocks is not None and options.num_gpu_blocks <= 0:
        parser.error("num-gpu-blocks must be positive")
    if options.env:
        assert options.env.is_file(), options.env
    if options.binding_dir:
        assert options.binding_dir.is_dir(), options.binding_dir
    if options.snapshot is None:
        options.snapshot = Path(json.loads((options.input / "capture_summary.json").read_text())["snapshot"])
    check_inputs(options.input, options.snapshot, int(json.loads((options.model / "config.json").read_text())["num_hidden_layers"]))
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
        assert len(checks) == DP_SIZE
        assert all(json.loads(path.read_text())["enable_sparse_li_c8"] for path in checks)
        prefix = f"bs{options.local_bs}"
        measure(run, config, prefix + "-r0")
        if options.enforce_eager:
            audit = {"graph_mode": "NONE", "enforce_eager": True}
        else:
            audit = json.loads((run / f"graph-bs{options.local_bs}-dp0.json").read_text())
            assert audit["graph_tokens"] == 4 * options.local_bs and "FULL" in audit["graph_mode"], audit
            if options.kvio_mock:
                assert "Replaying aclgraph" in (run / "service.log").read_text(errors="replace"), (
                    "KVIO FULL acceptance requires an actual native ACLGraph replay"
                )
                audit["native_replay_observed"] = True
        rounds = [measure(run, config, f"{prefix}-r{i}") for i in (1, 2, 3)]
        counts = {key: sum(row["counters"][key] for row in rounds) for key in COUNTERS}
        drafts, proposed, accepted = (counts[key] for key in COUNTERS)
        result = {
            "model": config["model"],
            "main_layers": config["main_layers"],
            "local_bs": options.local_bs,
            "global_bs": DP_SIZE * options.local_bs,
            "prompt_tokens": 65536,
            "output_tokens": 512,
            "stable_token_window": list(REPLAY_STABLE_WINDOW),
            "round_tpot_ms": [row["mean_stable_tpot_ms"] for row in rounds],
            "tpot_ms": statistics.mean(row["mean_stable_tpot_ms"] for row in rounds),
            "aggregate_tps": statistics.mean(row["steady_global_tps"] for row in rounds),
            "mtp_acceptance": accepted / proposed if proposed else None,
            "tokens_per_step": 1 + accepted / drafts if drafts else None,
            "graph_audit": audit,
            "prefetch": options.prefetch_hidden_states,
            "indexshare_prefetch": options.prefetch_indexshare_kv,
            "tps_definition": f"sum of per-request steady output token rates across {DP_SIZE} ranks",
            "transfer_backend": config["transfer_backend"],
            "kvio_mock": config["kvio_mock"],
            "execution_mode": "eager" if options.enforce_eager else "FULL_DECODE_ONLY",
        }
        (run / "summary.json").write_text(json.dumps(result, indent=2))
        subprocess.run(
            [
                sys.executable,
                str(BUNDLE / "check_repeatability.py"),
                str(run),
                "--dp-size",
                str(DP_SIZE),
            ],
            check=True,
        )
        if not options.no_profile:
            measure(run, config, prefix + "-profile", profiling=True)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()

    if not options.no_profile:
        paths = parse_profiles(run / (prefix + "-profile/profile"), options.profile_ranks)
        for path in paths:
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            assert any("LightningIndexerQuant" in row["Type"] for row in rows)
            decode_steps = sum("rejection_greedy_sample_triton" in row["Name"] for row in rows)
            assert decode_steps >= 10, decode_steps
        result["profiles"] = [str(path) for path in paths]
        # Keep the existing detailed single-rank report for the first selected rank.
        result["profile"] = str(paths[0])
        analysis = run / "profile-analysis.json"
        subprocess.run(
            [sys.executable, str(BUNDLE / "analyze_profile.py"), str(paths[0]), "--output", str(analysis)], check=True
        )
        complete_steps = json.loads(analysis.read_text())["complete_steps"]
        assert complete_steps >= 10, complete_steps
        result["profiled_decode_steps"] = complete_steps
        (run / "summary.json").write_text(json.dumps(result, indent=2))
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
    if options.kvio_mock:
        audits = [json.loads((run / f"kvio-mock-dp{rank}.json").read_text()) for rank in range(DP_SIZE)]
        assert all(
            row["mock"] is True and row["online_pd"] is False and row["stats"]["gather_calls"] > 0 for row in audits
        )
        assert all(row["stats"]["get_descriptors"] > 0 for row in audits)
        assert all(row["stats"]["mock_writeback_bytes"] > 0 for row in audits)
        assert all(row["memfabric_modules"] == [] for row in audits), "KVIO mock workers loaded MemFabric"
        result["kvio_mock_audits"] = audits
        result["performance_scope"] = "device-memory mock copies; not real RDMA/URMA performance"
    result["status"] = "passed"
    (run / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
