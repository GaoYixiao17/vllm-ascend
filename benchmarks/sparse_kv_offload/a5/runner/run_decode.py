# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Replay full-model 64K offload decode and collect independent rank profiles."""

import argparse
import concurrent.futures
import contextlib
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
REPO = Path(os.environ.get("VLLM_ASCEND_REPO", "/vllm-workspace/vllm-ascend"))
REPLAY_MAX_MODEL_LEN = 67584
REPLAY_BLOCK_SIZE = 128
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
    """Use the measured TP1/DP8/EP8 C8 configuration; vary only BS and budget."""
    # 64K/128 = 512 prefix blocks, plus five decode blocks and shared headroom.
    # Reserve the pool's null block as well as one max-length request.
    minimum_blocks = (REPLAY_MAX_MODEL_LEN + REPLAY_BLOCK_SIZE - 1) // REPLAY_BLOCK_SIZE + 1
    blocks = options.num_gpu_blocks or max(517 * options.local_bs + 8, minimum_blocks)
    offload = {
        "enabled": options.cache_mode == "offload",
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
    backend = getattr(options, "transfer_backend", "memfabric")
    offload["transfer_backend"] = backend
    kvio_extra_keys = {}
    if backend == "kvio":
        kvio_cfg = json.loads(options.kvio_config)
        for required in ("kvio_urma_endpoint", "kvio_urma_library", "kvio_urma_kernel"):
            if required not in kvio_cfg:
                raise ValueError(f"--kvio-config missing required field {required}")
            kvio_cfg[required] = str(Path(kvio_cfg[required]).resolve())
        for key, value in kvio_cfg.items():
            if key in ("kvio_urma_endpoint", "kvio_urma_library", "kvio_urma_kernel"):
                if not Path(value).is_file():
                    raise ValueError(f"kvio resource does not exist: {key}={value}")
        kvio_extra_keys = dict(kvio_cfg)
        offload.update(kvio_runtime="ubc", **kvio_cfg)
        options._kvio_paths = {
            key: kvio_cfg[key]
            for key in ("kvio_urma_endpoint", "kvio_urma_library", "kvio_urma_kernel")
        }
    if prediction:
        offload["prefetch_top_k"] = REPLAY_TOPK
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
        str(getattr(options, "dp_size", 8)),
        "--data-parallel-size-local",
        str(getattr(options, "dp_size", 8)),
        "--api-server-count",
        "1",
        "--enable-expert-parallel",
        "--quantization",
        "ascend",
        "--trust-remote-code",
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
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
        "fp8",
        "--attention-config",
        json.dumps({"indexer_kv_dtype": "fp8"}),
        "--speculative-config",
        json.dumps({"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": True}),
        "--additional-config",
        json.dumps({"enable_fused_mc2": 0, "sparse_kv_offload_config": offload}),
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "SfaRemoteD2HConnector",
                "kv_role": "kv_consumer",
                "kv_port": getattr(options, "kv_port", 43310),
                "engine_id": "matrix-turbo-no-prefetch-exact",
                "kv_connector_extra_config": (
                    {
                        "transfer_backend": backend,
                        "memfabric_transfer_protocol": "device_urma",
                        "use_layerwise": True,
                    }
                    if backend == "memfabric"
                    else {"transfer_backend": backend, "use_layerwise": True}
                ),
            }
        ),
        "--compilation-config",
        json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4 * options.local_bs]}),
        "--num-gpu-blocks-override",
        str(blocks),
    ]
    return args, blocks


def check_inputs(input_path, snapshot, expected_layers=79):
    summary = json.loads((input_path / "capture_summary.json").read_text())
    manifest = json.loads((snapshot / "manifest.json").read_text())
    tokens = json.loads((input_path / "tokenize.json").read_text())["tokens"]
    assert len(tokens) == manifest["prompt_tokens"] == 65536
    assert summary["status"] == "captured_rank_consistency_passed"
    assert hashlib.sha256((input_path / "request.json").read_bytes()).hexdigest() == summary["request_sha256"]
    assert len(manifest["layers"]) == expected_layers
    for layer in manifest["layers"]:
        assert (snapshot / layer["file"]).is_file(), layer["file"]
    print(
        f"64K snapshot/input check passed: {len(manifest['layers'])} layers, {manifest['prompt_tokens']} tokens",
        flush=True,
    )


def prepare(options):
    """Generate isolated worker hooks and record the exact launch and source."""
    run = options.output.resolve()
    model_config = json.loads((options.model / "config.json").read_text())
    main_layers = getattr(options, "main_layers", 78)
    if model_config["num_hidden_layers"] != main_layers:
        raise ValueError(
            f"This replay expects {main_layers} main layers, "
            f"but model has {model_config['num_hidden_layers']}"
        )
    args, blocks = build_arguments(options)
    run.mkdir(parents=True, exist_ok=False)
    config = {
        "port": options.port,
        "prefetch": getattr(options, "prefetch_hidden_states", False),
        "args": args,
        "capacity": options.local_bs,
        "cache_mode": options.cache_mode,
        "dp_size": options.dp_size,
        "num_gpu_blocks": blocks,
        "model": str(options.model.resolve()),
        "main_layers": main_layers,
        "profile_ranks": getattr(options, "profile_ranks", [0]),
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
                f"CACHE_MODE = {options.cache_mode!r}",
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
    launch += [
        "export HCCL_BUFFSIZE=512 VLLM_PORT=55710 VLLM_DP_MASTER_PORT=55810 VLLM_NO_USAGE_STATS=1",
        "cd " + shlex.quote(str(REPO)),
        "exec " + shlex.join(args),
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
    if getattr(options, "transfer_backend", "memfabric") == "kvio":
        provenance["kvio_config_raw"] = options.kvio_config
        for key, value in getattr(options, "_kvio_paths", {}).items():
            provenance[key] = value
            provenance[key + "_sha256"] = hashlib.sha256(Path(value).read_bytes()).hexdigest()
    (run / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (run / "source.diff").write_bytes(subprocess.check_output(["git", "diff", "HEAD"], cwd=REPO))
    return run, config


def restart_engine(run, config, process):
    """Kill the live engine and relaunch it so every timing round starts from
    a pristine block allocator and DSA metadata state. KVIO snapshot replay
    re-uploads on the first request of each round; block IDs then match the
    engine's fresh sequential allocation, which is what the r0 semantics rely
    on. Reuse requires resetting allocator state, hence the restart."""
    import signal as _signal
    import time as _time
    import subprocess as _subprocess

    try:
        os.killpg(process.pid, _signal.SIGTERM)
    except ProcessLookupError:
        pass
    for _ in range(30):
        if process.poll() is not None:
            break
        _time.sleep(1)
    if process.poll() is None:
        try:
            os.killpg(process.pid, _signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=30)
    # Sweep orphaned vllm processes left inside the container: a SIGTERM to the
    # API server does not reliably propagate to detached EngineCore/Worker
    # children, and the next engine cannot claim the devices while they live.
    _subprocess.run(["pkill", "-9", "-f", "vllm.entrypoints"], check=False)
    _time.sleep(8)
    _subprocess.run(["pkill", "-9", "-f", "vllm.entrypoints"], check=False)
    _time.sleep(3)
    log = (run / "service.log").open("ab")
    proc = _subprocess.Popen(
        ["bash", str(run / "launch.sh")], stdout=log, stderr=_subprocess.STDOUT, start_new_session=True
    )
    (run / "server.pid").write_text(str(proc.pid))
    # wait for health
    import urllib.request as _urlreq
    deadline = _time.monotonic() + 900
    while _time.monotonic() < deadline:
        try:
            _urlreq.urlopen(f"http://127.0.0.1:{config['port']}/health", timeout=3)
            return proc
        except OSError:
            _time.sleep(5)
    raise RuntimeError("engine restart did not become healthy")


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
                "--dp-size",
                str(config["dp_size"]),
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
    assert result["completed"] == config["dp_size"] * config["capacity"] and result["every_dp_reached_local_bs"]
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
    parser.add_argument("--restart-each-round", action="store_true", help="Restart the engine before each timing round (pristine replay state)")
    parser.add_argument("--memory-utilization", type=float, default=0.95)
    parser.add_argument("--num-gpu-blocks", type=int)
    parser.add_argument("--local-bs", type=int, default=10)
    parser.add_argument("--prefetch-indexshare-kv", action="store_true", help="Prefetch exact IndexShare follower KV")
    parser.add_argument(
        "--prefetch-hidden-states", action="store_true", help="Predict and prefetch the next group leader KV"
    )
    parser.add_argument(
        "--profile-only", action="store_true", help="Collect profiling using an existing timing summary"
    )
    parser.add_argument("--reference-summary", type=Path)
    parser.add_argument("--cache-mode", choices=("hbm", "offload"), required=True)
    parser.add_argument("--dp-size", type=int, default=8, help="Data-parallel size (default: 8)")
    parser.add_argument(
        "--main-layers", type=int, default=78, help="Expected main (non-MTP) layer count (default: 78)"
    )
    parser.add_argument(
        "--expected-layers",
        type=int,
        default=79,
        help="Expected KV snapshot entry count: main layers + MTP (default: 79)",
    )
    parser.add_argument(
        "--transfer-backend",
        choices=("memfabric", "kvio"),
        default="memfabric",
        help="KV storage transport backend (default: memfabric)",
    )
    parser.add_argument(
        "--kvio-config",
        help="kvio backend config JSON; required iff --transfer-backend kvio. "
        'Fields (SparseKVOffloadConfig names): kvio_urma_endpoint, kvio_urma_library, '
        "kvio_urma_kernel (all required paths), kvio_urma_device (default udmac0d1e2), "
        "kvio_urma_devices (JSON dict: physical NPU id -> urma device), "
        "kvio_urma_aivs (default 64), kvio_urma_window (default 16)",
    )
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args()
    if options.profile_only and (options.reference_summary is None or options.no_profile):
        parser.error("profile-only requires reference-summary and profiling enabled")
    if len(set(options.profile_ranks)) != len(options.profile_ranks) or any(
        rank not in range(options.dp_size) for rank in options.profile_ranks
    ):
        parser.error("profile-ranks must be distinct DP ranks in [0, 7]")
    if options.local_bs <= 0 or not 0 < options.memory_utilization <= 1:
        parser.error("local-bs must be positive and memory-utilization must be in (0, 1]")
    if options.prefetch_hidden_states and not options.prefetch_indexshare_kv:
        parser.error("prefetch-hidden-states requires prefetch-indexshare-kv")
    if options.num_gpu_blocks is not None and options.num_gpu_blocks <= 0:
        parser.error("num-gpu-blocks must be positive")
    if options.transfer_backend == "kvio":
        if not options.kvio_config:
            parser.error("--transfer-backend kvio requires --kvio-config")
    elif options.kvio_config:
        parser.error("--kvio-config is only valid with --transfer-backend kvio")
    if options.env:
        assert options.env.is_file(), options.env
    if options.binding_dir:
        assert options.binding_dir.is_dir(), options.binding_dir
    if options.snapshot is None:
        options.snapshot = Path(json.loads((options.input / "capture_summary.json").read_text())["snapshot"])
    check_inputs(options.input, options.snapshot, options.expected_layers)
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
                raise RuntimeError(f"Server exited ({process.returncode}); see " + str(run / "service.log"))
            if "EngineCore failed to start." in (run / "service.log").read_text(errors="replace"):
                raise RuntimeError("Engine initialization failed; see service.log")
            try:
                fetch(config["port"], "/health")
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Model startup timed out")
                time.sleep(3)
        if getattr(options, "transfer_backend", "memfabric") == "memfabric":
            checks = list(run.glob("runtime-c8-dp*.json"))
            assert len(checks) == options.dp_size
            assert all(json.loads(path.read_text())["enable_sparse_li_c8"] for path in checks)
        prefix = f"bs{options.local_bs}"
        if options.profile_only:
            result = json.loads(options.reference_summary.read_text())
            assert result["model"] == config["model"] and result["local_bs"] == options.local_bs
            result["timing_source_summary"] = str(options.reference_summary.resolve())
            measure(run, config, prefix + "-profile", profiling=True)
        else:
            measure(run, config, prefix + "-r0")
            audit = None
            graph_file = run / f"graph-bs{options.local_bs}-dp0.json"
            if graph_file.exists():
                audit = json.loads(graph_file.read_text())
                assert audit["graph_tokens"] == 4 * options.local_bs and "FULL" in audit["graph_mode"], audit
            rounds = []
            for i in (1, 2, 3):
                if getattr(options, "restart_each_round", False):
                    print(f"ROUND_{i}_RESTART", time.time(), flush=True)
                    process = restart_engine(run, config, process)
                rounds.append(measure(run, config, f"{prefix}-r{i}"))
            counts = {key: sum(row["counters"][key] for row in rounds) for key in COUNTERS}
            drafts, proposed, accepted = (counts[key] for key in COUNTERS)
            result = {
                "model": config["model"],
                "main_layers": config["main_layers"],
                "local_bs": options.local_bs,
                "global_bs": options.dp_size * options.local_bs,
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
                "tps_definition": (
                    "sum of per-request steady output token rates across "
                    f"{options.dp_size} ranks"
                ),
            }
            (run / "summary.json").write_text(json.dumps(result, indent=2))
            subprocess.run(
                [
                    sys.executable,
                    str(BUNDLE / "check_repeatability.py"),
                    str(run),
                    "--dp-size",
                    str(config["dp_size"]),
                ],
                check=True,
            )
            if not options.no_profile:
                measure(run, config, prefix + "-profile", profiling=True)
    finally:
        import traceback

        print("DRIVER_CLEANUP", time.time(), "active_exception", repr(sys.exception()), flush=True)
        traceback.print_exc()
        # An exited API process can leave workers blocked in HCCL startup.
        # The server owns this session, so always clean its process group.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        if process.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=40)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        (run / "server-exit.json").write_text(json.dumps({"returncode": process.returncode}))

    if not options.no_profile:
        paths = parse_profiles(run / (prefix + "-profile/profile"), options.profile_ranks)
        for path in paths:
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            assert any(row["Type"] in ("LightningIndexerQuant", "QuantLightningIndexer") for row in rows)
            static_count = sum(row.get("OP State") == "static" for row in rows)
            sfa_count = sum(
                any(
                    op in row["Type"].lower().replace("_", "") for op in ("sfaoffloadc8", "kvquantsparseflashattention")
                )
                for row in rows
            )
            required_sfa = result["main_layers"] * 10
            coverage = {
                "static_graph_kernels": static_count,
                "kernel_rows": len(rows),
                "sfa_offload_calls": sfa_count,
                "minimum_main_attention_calls": required_sfa,
            }
            (run / "profile-validation.json").write_text(json.dumps(coverage, indent=2))
            assert static_count > 0 and sfa_count >= required_sfa, (
                "Main graph kernels missing from profile; refuse a partial whole-model report",
                coverage,
            )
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
    result["status"] = "passed"
    (run / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
