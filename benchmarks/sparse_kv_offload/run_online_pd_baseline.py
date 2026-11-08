# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Acquire a standalone no-offload golden in the same execution mode as D.

Run this server sequentially before online P/D. It uses the real checkpoint,
normal paged C8 caches, no KV connector, and no sparse KV offload.
"""

import argparse
import contextlib
import hashlib
import json
import os
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

from run_online_pd import (
    REPO,
    completion_body,
    metric_gauges,
    plan_provenance,
    post,
    request_plan,
    request_tokens,
    run_ordered_requests,
    server_arguments,
    validate_native_replay,
    validate_queue_evidence,
    validate_request_lengths,
)


def arguments(options):
    # Reuse the online D model/C8/MTP/seed/compilation flags, then remove its
    # connector and offload configuration. Chunked local prefill needs a larger
    # batch than the decode-only D scheduler.
    options.decode_devices = options.devices
    options.decode_port = options.port
    options.decode_kv_port = 1  # Removed below; never opened.
    args = server_arguments(options, "decode")
    index = args.index("--kv-transfer-config")
    del args[index : index + 2]
    args[args.index("--additional-config") + 1] = json.dumps(
        {"enable_fused_mc2": 0, "sparse_kv_offload_config": {"enabled": False}}
    )
    args[args.index("--max-num-batched-tokens") + 1] = str(options.prefill_batch_tokens)
    args.append("--enable-chunked-prefill")
    return args


def prepare(options):
    ports = [options.port, options.worker_port, options.dp_port]
    if len(set(ports)) != len(ports) or any(not 0 < port < 65536 for port in ports):
        raise ValueError("Server and distributed ports must be distinct and in 1..65535")
    if not 0 < options.memory_utilization <= 1:
        raise ValueError("memory-utilization must be in (0,1]")
    if min(options.rounds, options.output_tokens, options.prefill_batch_tokens) <= 0:
        raise ValueError("rounds, output-tokens and prefill-batch-tokens must be positive")
    if options.mtp_tokens not in (0, 3):
        raise ValueError("Only no-MTP and MTP3 validation stages are supported")
    if not 0 < options.prefill_batch_tokens <= options.max_model_len:
        raise ValueError("prefill-batch-tokens must be no larger than max-model-len")
    model = json.loads((options.model / "config.json").read_text())
    if "GlmMoeDsaForCausalLM" not in model.get("architectures", []):
        raise ValueError("Baseline requires the same real GLM DSA checkpoint")
    if options.mtp_tokens and not model.get("num_nextn_predict_layers"):
        raise ValueError("MTP baseline requires draft layers in the checkpoint")
    plan = validate_request_lengths(options, model)
    if plan["client_concurrency"] == 2 and len(options.devices.split(",")) != 1:
        raise ValueError("Ordered client queue scenarios require a single baseline device")
    if options.env and not options.env.is_file():
        raise ValueError("The runtime environment script must exist")
    if options.binding_dir and not options.binding_dir.is_dir():
        raise ValueError("The operator binding directory must exist")
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    bootstrap = output / "bootstrap"
    bootstrap.mkdir()
    if options.binding_dir:
        (bootstrap / "sitecustomize.py").write_text(
            "import vllm_ascend\n" + f"vllm_ascend.__path__.insert(0, {str(options.binding_dir.resolve())!r})\n"
        )
    args = arguments(options)
    lines = ["#!/usr/bin/env bash", "set -eo pipefail"]
    if options.env:
        lines.append("source " + shlex.quote(str(options.env.resolve())))
    lines.extend(
        [
            "export ASCEND_RT_VISIBLE_DEVICES=" + shlex.quote(options.devices),
            "export VLLM_PORT=" + str(options.worker_port),
            "export VLLM_DP_MASTER_PORT=" + str(options.dp_port),
            "export PYTHONPATH=" + shlex.quote(str(bootstrap) + ":" + str(REPO)) + ":${PYTHONPATH:-}",
        ]
    )
    if options.binding_dir:
        lines.append(
            "export LD_LIBRARY_PATH=" + shlex.quote(str(options.binding_dir.resolve())) + ":${LD_LIBRARY_PATH:-}"
        )
    lines.extend(["cd " + shlex.quote(str(REPO)), "exec " + shlex.join(args), ""])
    (output / "launch-baseline.sh").write_text("\n".join(lines))
    config = {
        "model": str(options.model.resolve()),
        "main_layers": model["num_hidden_layers"],
        "model_config_sha256": hashlib.sha256((options.model / "config.json").read_bytes()).hexdigest(),
        "mtp_tokens": options.mtp_tokens,
        "decode_eager": options.decode_eager,
        "prompt_tokens": None if getattr(options, "request_scenarios", None) else options.prompt_tokens,
        "output_tokens": None if getattr(options, "request_scenarios", None) else options.output_tokens,
        "rounds": len(plan["requests"]),
        "max_model_len": options.max_model_len,
        "seed": 1024,
        "kv_cache_dtype": "int8",
        "indexer_kv_dtype": "int8",
        "snapshot_restore": False,
        "sparse_offload": False,
        "kv_connector": None,
        "command": args,
        **plan_provenance(options),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return output, config


def collect(options, output, config):
    url = f"http://127.0.0.1:{options.port}"
    plan = request_plan(options)

    def invoke(number, request):
        tokens = request_tokens(request, number, url + "/tokenize", send=post)
        response = post(url + "/v1/completions", completion_body(request, tokens))
        (output / f"round-{number}.json").write_text(json.dumps(response, indent=2) + "\n")
        generated = response["choices"][0]["token_ids"]
        if len(generated) != request["output_tokens"]:
            raise RuntimeError("Baseline did not produce the exact output length")
        return {"round": number, **request, "prompt_token_ids": tokens, "output_token_ids": generated}

    rounds, evidence = run_ordered_requests(plan, invoke, lambda: metric_gauges(url + "/metrics"))
    validate_queue_evidence(plan, evidence)
    replay = validate_native_replay(output, options.decode_eager)
    result = {
        "status": "passed",
        "config": config,
        "rounds": rounds,
        "native_replay_observed": replay,
        "queue_evidence": evidence,
    }
    (output / "baseline.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env", type=Path)
    parser.add_argument("--binding-dir", type=Path)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--port", type=int, default=8930)
    parser.add_argument("--worker-port", type=int, default=56710)
    parser.add_argument("--dp-port", type=int, default=56810)
    parser.add_argument("--prompt-tokens", type=int, default=4096)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--request-scenarios", type=Path)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--mtp-tokens", type=int, default=3)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--prefill-batch-tokens", type=int, default=1024)
    parser.add_argument("--memory-utilization", type=float, default=0.85)
    parser.add_argument("--decode-eager", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args()
    output, config = prepare(options)
    print(json.dumps({"output": str(output), "prepare_only": options.prepare_only}))
    if options.prepare_only:
        return
    with (output / "decode.log").open("w") as stream:
        process = subprocess.Popen(
            ["bash", str(output / "launch-baseline.sh")],
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 1800
        while True:
            if process.poll() is not None:
                raise RuntimeError("Standalone baseline exited; inspect decode.log")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{options.port}/health", timeout=2):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Standalone baseline startup timed out")
                time.sleep(1)
        collect(options, output, config)
    finally:
        if process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


if __name__ == "__main__":
    main()
