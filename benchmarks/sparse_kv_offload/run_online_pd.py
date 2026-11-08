# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Prepare or run actual KVIO connector P/D servers through the layerwise proxy.

The socket transport is a functional mock, not RDMA. A reduced checkpoint runs
the real model but is not acceptance of the full 78-layer GLM checkpoint.
"""

import argparse
import contextlib
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORKER_MODULE = "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_worker"
PROXY = REPO / "examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py"


def devices(value):
    result = tuple(int(item) for item in value.split(","))
    if not result or len(set(result)) != len(result) or any(item < 0 for item in result):
        raise ValueError("Device lists must contain distinct nonnegative integers")
    return result


def server_arguments(options, role):
    producer = role == "prefill"
    cards = devices(options.prefill_devices if producer else options.decode_devices)
    offload = {"enabled": not producer}
    if not producer:
        offload.update(
            transfer_backend="kvio",
            kvio_mock=True,
            lookup_backend="turbo_lookup",
            async_maintain=True,
            keep_device_kv_cache=False,
            dram_size_per_dp_GB=1,
            topk_buffer_size=4096,
            prefetch_indexshare_kv=False,
            enable_prefetch_with_hidden_states=False,
        )
    args = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(options.model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(options.prefill_port if producer else options.decode_port),
        "--served-model-name",
        "kvio-online",
        "--trust-remote-code",
        "--quantization",
        "ascend",
        "--tensor-parallel-size",
        "1",
        "--data-parallel-size",
        str(len(cards)),
        "--data-parallel-size-local",
        str(len(cards)),
        "--api-server-count",
        "1",
        "--enable-expert-parallel",
        "--max-model-len",
        str(options.max_model_len),
        "--max-num-seqs",
        "1",
        "--block-size",
        "128",
        "--max-num-batched-tokens",
        str(options.prefill_batch_tokens if producer else options.mtp_tokens + 1),
        "--num-gpu-blocks-override",
        str((options.max_model_len + 127) // 128 + 8),
        "--gpu-memory-utilization",
        str(options.memory_utilization),
        "--kv-cache-dtype",
        "int8",
        "--attention-config",
        json.dumps({"indexer_kv_dtype": "int8"}),
        "--no-enable-prefix-caching",
        "--no-async-scheduling",
        "--seed",
        "1024",
        "--generation-config",
        "vllm",
        "--additional-config",
        json.dumps({"enable_fused_mc2": 0, "sparse_kv_offload_config": offload}),
        "--kv-transfer-config",
        json.dumps(
            {
                "kv_connector": "SfaRemoteD2HConnector",
                "kv_role": "kv_producer" if producer else "kv_consumer",
                "kv_port": options.prefill_kv_port if producer else options.decode_kv_port,
                "engine_id": f"kvio-online-{role}",
                "kv_connector_extra_config": {"transfer_backend": "kvio", "kvio_mock": True, "use_layerwise": True},
            }
        ),
    ]
    if options.mtp_tokens:
        args.extend(
            [
                "--speculative-config",
                json.dumps(
                    {
                        "num_speculative_tokens": options.mtp_tokens,
                        "method": "deepseek_mtp",
                        "enforce_eager": True,
                    }
                ),
            ]
        )
    if producer:
        args.append("--enable-chunked-prefill")
    if producer or options.decode_eager:
        args.append("--enforce-eager")
        graph = {"cudagraph_mode": "NONE", "cudagraph_capture_sizes": []}
    else:
        graph = {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [options.mtp_tokens + 1]}
    args.extend(["--compilation-config", json.dumps(graph)])
    return args


def load_baseline(options):
    path = getattr(options, "baseline_results", None)
    if path is None:
        if not options.decode_eager and not getattr(options, "prepare_only", False):
            raise ValueError("FULL online acceptance requires --baseline-results from a same-mode standalone run")
        return None
    baseline = json.loads(path.read_text())
    config = baseline.get("config", {})
    reference = baseline.get("reference_backend")
    configured_reference = config.get("reference_backend")
    if reference is None and configured_reference is None:
        valid_reference = config.get("sparse_offload") is False and config.get("kv_connector") is None
    elif reference == configured_reference == "memfabric_gather_resident":
        valid_reference = (
            config.get("sparse_offload") is True
            and config.get("kv_connector") == "SfaRemoteD2HConnector"
            and config.get("transfer_protocol") == "sdma"
            and config.get("prefetch_indexshare_kv") is True
            and config.get("enable_prefetch_with_hidden_states") is True
        )
    else:
        valid_reference = False
    expected = {
        "model": str(options.model.resolve()),
        "model_config_sha256": hashlib.sha256((options.model / "config.json").read_bytes()).hexdigest(),
        "mtp_tokens": options.mtp_tokens,
        "decode_eager": options.decode_eager,
        "prompt_tokens": options.prompt_tokens,
        "output_tokens": options.output_tokens,
        "rounds": options.rounds,
        "max_model_len": options.max_model_len,
        "seed": 1024,
        "kv_cache_dtype": "int8",
        "indexer_kv_dtype": "int8",
        "snapshot_restore": False,
    }
    if (
        not valid_reference
        or baseline.get("status") != "passed"
        or any(config.get(key) != value for key, value in expected.items())
    ):
        raise ValueError("Standalone baseline provenance does not match model, input/output, MTP, mode and rounds")
    if not options.decode_eager and baseline.get("native_replay_observed") is not True:
        raise ValueError("Standalone FULL baseline has no actual native replay evidence")
    rounds = baseline.get("rounds", [])
    if not isinstance(rounds, list) or len(rounds) != options.rounds:
        raise ValueError("Standalone baseline must contain every complete round")
    for number, record in enumerate(rounds):
        if record.get("round") != number:
            raise ValueError("Standalone baseline round indices must be contiguous")
        for field, length in (("prompt_token_ids", options.prompt_tokens), ("output_token_ids", options.output_tokens)):
            tokens = record.get(field)
            if (
                not isinstance(tokens, list)
                or len(tokens) != length
                or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in tokens)
            ):
                raise ValueError("Standalone baseline contains incomplete or invalid token IDs")
    return baseline


def prepare(options):
    """Validate the acceptance scope and prepare isolated P/D/proxy launches."""
    prefill_cards, decode_cards = devices(options.prefill_devices), devices(options.decode_devices)
    if set(prefill_cards) & set(decode_cards):
        raise ValueError("P and D must use disjoint device groups")
    ports = [
        getattr(options, name)
        for name in (
            "prefill_port",
            "decode_port",
            "proxy_port",
            "prefill_kv_port",
            "decode_kv_port",
            "prefill_worker_port",
            "decode_worker_port",
            "prefill_dp_port",
            "decode_dp_port",
        )
    ]
    if len(set(ports)) != len(ports) or any(not 0 < port < 65536 for port in ports):
        raise ValueError("Server, connector and distributed ports must be distinct and in 1..65535")
    if options.env and not options.env.is_file():
        raise ValueError("The runtime environment script must exist")
    if options.binding_dir and not options.binding_dir.is_dir():
        raise ValueError("The operator binding directory must exist")
    model = json.loads((options.model / "config.json").read_text())
    if "GlmMoeDsaForCausalLM" not in model.get("architectures", []):
        raise ValueError("This model runner requires a real GLM DSA checkpoint")
    if options.prompt_tokens <= model.get("index_topk", 2048):
        raise ValueError("Prompt must exceed the sparse TopK to exercise remote GET")
    if options.prompt_tokens + options.output_tokens + options.mtp_tokens >= options.max_model_len:
        raise ValueError("max-model-len must leave room for prompt, output and draft tokens")
    if options.mtp_tokens not in (0, 3):
        raise ValueError("Supported validation stages are no MTP or MTP3")
    if options.mtp_tokens and not model.get("num_nextn_predict_layers"):
        raise ValueError("MTP validation requires real draft layers in the checkpoint")
    if not 0 < options.prefill_batch_tokens <= options.max_model_len:
        raise ValueError("prefill-batch-tokens must be positive and no larger than max-model-len")
    baseline = load_baseline(options)
    run = options.output.resolve()
    run.mkdir(parents=True, exist_ok=False)
    if baseline is not None:
        (run / "baseline-input.json").write_text(json.dumps(baseline, indent=2) + "\n")
    config = {
        "model": str(options.model.resolve()),
        "main_layers": model["num_hidden_layers"],
        "full_78_layer_model": model["num_hidden_layers"] == 78,
        "transport": "socket_mock_not_rdma",
        "snapshot_restore": False,
        "mtp_tokens": options.mtp_tokens,
        "decode_eager": options.decode_eager,
        "prompt_tokens": options.prompt_tokens,
        "output_tokens": options.output_tokens,
        "rounds": options.rounds,
        "prefill_batch_tokens": options.prefill_batch_tokens,
        "prefill_devices": list(prefill_cards),
        "decode_devices": list(decode_cards),
        "baseline_source": str(options.baseline_results.resolve())
        if baseline is not None
        else "unprovided_prepare_only",
        "baseline_sha256": hashlib.sha256(options.baseline_results.read_bytes()).hexdigest()
        if baseline is not None
        else None,
        "commands": {},
    }
    for role, cards in (("prefill", prefill_cards), ("decode", decode_cards)):
        boot = run / role / "bootstrap"
        boot.mkdir(parents=True)
        (boot / "sitecustomize.py").write_text(
            f"import sys\nsys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
            "from run_online_pd import install_online_audit\n"
            f"install_online_audit({role!r}, {str(run / role)!r})\n"
        )
        args = server_arguments(options, role)
        config["commands"][role] = args
        shell = ["#!/usr/bin/env bash", "set -eo pipefail"]
        if options.env:
            shell.append("source " + shlex.quote(str(options.env.resolve())))
        shell.extend(
            [
                "export ASCEND_RT_VISIBLE_DEVICES=" + shlex.quote(",".join(map(str, cards))),
                "export VLLM_PORT="
                + str(options.prefill_worker_port if role == "prefill" else options.decode_worker_port),
                "export VLLM_DP_MASTER_PORT="
                + str(options.prefill_dp_port if role == "prefill" else options.decode_dp_port),
                "export PYTHONPATH=" + shlex.quote(str(boot) + ":" + str(REPO)) + ":${PYTHONPATH:-}",
            ]
        )
        if options.binding_dir:
            shell.append(
                "export LD_LIBRARY_PATH=" + shlex.quote(str(options.binding_dir.resolve())) + ":${LD_LIBRARY_PATH:-}"
            )
            (boot / "sitecustomize.py").write_text(
                "import vllm_ascend\n"
                + f"vllm_ascend.__path__.insert(0, {str(options.binding_dir.resolve())!r})\n"
                + (boot / "sitecustomize.py").read_text()
            )
        shell.extend(["cd " + shlex.quote(str(REPO)), "exec " + shlex.join(args), ""])
        (run / f"launch-{role}.sh").write_text("\n".join(shell))
    proxy = [
        sys.executable,
        str(PROXY),
        "--host",
        "127.0.0.1",
        "--port",
        str(options.proxy_port),
        "--prefiller-hosts",
        "127.0.0.1",
        "--prefiller-ports",
        str(options.prefill_port),
        "--decoder-hosts",
        "127.0.0.1",
        "--decoder-ports",
        str(options.decode_port),
    ]
    config["commands"]["proxy"] = proxy
    (run / "launch-proxy.sh").write_text(
        "#!/usr/bin/env bash\nset -eo pipefail\n"
        + ("source " + shlex.quote(str(options.env.resolve())) + "\n" if options.env else "")
        + "cd "
        + shlex.quote(str(REPO))
        + "\nexec "
        + shlex.join(proxy)
        + "\n"
    )
    config["model_config_sha256"] = hashlib.sha256((options.model / "config.json").read_bytes()).hexdigest()
    (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return run, config


def install_online_audit(role, directory):
    """Observe actual production workers; never replace their data path."""
    destination = Path(directory)

    def patch(module):
        name = "KVIOPDProducerWorker" if role == "prefill" else "KVIOPDConsumerWorker"
        cls = getattr(module, name)
        original = cls.get_finished

        def finished(self, *args, **kwargs):
            before = self.audit_state()
            result = original(self, *args, **kwargs)
            audit = self.audit_state()
            hashes = getattr(self, "_benchmark_component_hashes", {})
            hashes.update(before.get("component_hashes", {}))
            hashes.update(audit.get("component_hashes", {}))
            self._benchmark_component_hashes = hashes
            audit["component_hashes"] = dict(hashes)
            audit["memfabric_modules"] = sorted(
                name
                for name in tuple(sys.modules)
                if name == "memfabric_hybrid" or name.startswith("memfabric_hybrid.")
            )
            rank = self.vllm_config.parallel_config.data_parallel_rank
            manager = getattr(self, "offload_manager", None)
            backend = getattr(manager, "kvio_backend", None)
            if backend is not None:
                audit["kvio_get_stats"] = backend.stats
            (destination / f"worker-dp{rank}.json").write_text(json.dumps(audit, indent=2) + "\n")
            return result

        cls.get_finished = finished

    class Loader(importlib.abc.Loader):
        def __init__(self, base):
            self.base = base

        def create_module(self, spec):
            return self.base.create_module(spec)

        def exec_module(self, module):
            self.base.exec_module(module)
            patch(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != WORKER_MODULE:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec and spec.loader:
                spec.loader = Loader(spec.loader)
            return spec

    sys.meta_path.insert(0, Finder())
    if WORKER_MODULE in sys.modules:
        patch(sys.modules[WORKER_MODULE])


def post(url, body, timeout=600):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def run_requests(options, run):
    proxy = f"http://127.0.0.1:{options.proxy_port}"
    rounds = []
    baseline_path = run / "baseline-input.json"
    if not baseline_path.is_file():
        raise RuntimeError("Online model acceptance requires an explicit measured --baseline-results")
    baseline = json.loads(baseline_path.read_text())
    for number in range(options.rounds):
        tokens = baseline["rounds"][number]["prompt_token_ids"]
        if len(tokens) != options.prompt_tokens:
            raise RuntimeError("Tokenizer did not produce the requested prompt length")
        body = {
            "model": "kvio-online",
            "prompt": tokens,
            "max_tokens": options.output_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "return_token_ids": True,
            "stream": False,
        }
        expected = {
            "choices": [{"token_ids": baseline["rounds"][number]["output_token_ids"]}],
            "baseline_source": baseline.get("reference_backend", "same_mode_standalone"),
        }
        actual = post(proxy + "/v1/completions", body)
        (run / f"round-{number}.json").write_text(
            json.dumps({"baseline": expected, "online_pd": actual}, indent=2) + "\n"
        )
        old = expected["choices"][0]["token_ids"]
        new = actual["choices"][0]["token_ids"]
        rounds.append(
            {
                "round": number,
                "prompt_tokens": len(tokens),
                "output_tokens": len(new),
                "tokens_match": old == new,
                "first_difference": next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), None),
            }
        )
        if len(new) != options.output_tokens or len(old) != options.output_tokens or old != new:
            raise RuntimeError(f"Online P/D differs from its same-mode reference; see round-{number}.json")
    return rounds


def validate_audits(run, rounds):
    audits = {}
    hashes_by_role = {}
    for role in ("prefill", "decode"):
        records = [json.loads(path.read_text()) for path in (run / role).glob("worker-dp*.json")]
        if not records or any(record["memfabric_modules"] for record in records):
            raise RuntimeError(f"Missing {role} audit or MemFabric was loaded")
        if any(record.get("failed", 0) for record in records):
            raise RuntimeError(f"{role} reported an online P/D failure")
        if sum(record.get("complete", 0) for record in records) < rounds or not sum(
            record.get("bytes", 0) for record in records
        ):
            raise RuntimeError(f"{role} did not complete real online payload transfers")
        hashes = {}
        for record in records:
            for key, digest in record.get("component_hashes", {}).items():
                if key in hashes and hashes[key] != digest:
                    raise RuntimeError(f"Conflicting component hash for {key}")
                hashes[key] = digest
        if not hashes:
            raise RuntimeError(f"Missing {role} component hash evidence")
        audits[role], hashes_by_role[role] = records, hashes
    if hashes_by_role["prefill"] != hashes_by_role["decode"]:
        raise RuntimeError("Online component send/readback hashes differ")
    if not sum(record.get("kvio_get_stats", {}).get("get_descriptors", 0) for record in audits["decode"]):
        raise RuntimeError("Decode did not submit sparse GET descriptors")
    return audits


def validate_native_replay(run, decode_eager):
    """Require actual native replay evidence for every FULL acceptance run."""
    if decode_eager:
        return False
    log = run / "decode.log"
    observed = log.is_file() and "Replaying aclgraph" in log.read_text(errors="replace")
    if not observed:
        raise RuntimeError("FULL acceptance requires actual 'Replaying aclgraph' evidence in decode.log")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env", type=Path)
    parser.add_argument("--binding-dir", type=Path)
    parser.add_argument(
        "--baseline-results", type=Path, help="Measured matching baseline.json; required to run model acceptance"
    )
    parser.add_argument("--prefill-devices", default="0")
    parser.add_argument("--decode-devices", default="1")
    parser.add_argument("--prefill-port", type=int, default=8918)
    parser.add_argument("--decode-port", type=int, default=8919)
    parser.add_argument("--proxy-port", type=int, default=8920)
    parser.add_argument("--prefill-kv-port", type=int, default=45410)
    parser.add_argument("--decode-kv-port", type=int, default=45510)
    parser.add_argument("--prefill-worker-port", type=int, default=56310)
    parser.add_argument("--decode-worker-port", type=int, default=56510)
    parser.add_argument("--prefill-dp-port", type=int, default=56410)
    parser.add_argument("--decode-dp-port", type=int, default=56610)
    parser.add_argument("--prompt-tokens", type=int, default=4096)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--prefill-batch-tokens", type=int, default=1024)
    parser.add_argument("--mtp-tokens", type=int, default=0)
    parser.add_argument("--decode-eager", action="store_true")
    parser.add_argument("--memory-utilization", type=float, default=0.85)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args()
    if not options.prepare_only and options.baseline_results is None:
        parser.error("Actual model acceptance requires explicit --baseline-results; prepare-only may omit it")
    if not 0 < options.memory_utilization <= 1 or min(options.output_tokens, options.rounds) <= 0:
        parser.error("memory-utilization must be in (0,1], output-tokens and rounds must be positive")
    try:
        run, config = prepare(options)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"output": str(run), "main_layers": config["main_layers"], "prepare_only": options.prepare_only}))
    if options.prepare_only:
        return
    processes = []
    try:
        for role in ("prefill", "decode", "proxy"):
            with (run / f"{role}.log").open("w") as stream:
                process = subprocess.Popen(
                    ["bash", str(run / f"launch-{role}.sh")],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            processes.append(process)
            (run / f"{role}.pid").write_text(str(process.pid))
        deadline = time.monotonic() + 1800
        for port, endpoint in (
            (options.prefill_port, "/health"),
            (options.decode_port, "/health"),
            (options.proxy_port, "/healthcheck"),
        ):
            while True:
                if any(process.poll() is not None for process in processes):
                    raise RuntimeError("An online P/D process exited; inspect the role logs")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{endpoint}", timeout=2):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Online P/D startup timed out")
                    time.sleep(1)
        rounds = run_requests(options, run)
        audits = validate_audits(run, options.rounds)
        replay_observed = validate_native_replay(run, options.decode_eager)
        result = {
            "status": "passed",
            "scope": "real model with socket mock transport; not RDMA",
            "full_78_layer_model": config["full_78_layer_model"],
            "rounds": rounds,
            "worker_audits": audits,
            "native_replay_observed": replay_observed,
            "baseline_source": config["baseline_source"],
            "baseline_sha256": config["baseline_sha256"],
        }
        (run / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    except Exception as error:
        (run / "summary.json").write_text(json.dumps({"status": "failed", "error": str(error)}, indent=2) + "\n")
        raise
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    continue
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


if __name__ == "__main__":
    main()
