#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Two-card real GLM MTP3 P/D validation: native URMA remote Host KV.

Only process groups created here are stopped. No synthetic KV or model output
replaces actual prefill, draft proposals, verification or sampling.
"""
import argparse
import contextlib
import json
import os
import shlex
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import run_online_pd as online


def stop(process):
    if process is not None and process.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def start(script, log):
    with log.open("w") as output:
        return subprocess.Popen(["bash", str(script)], stdout=output, stderr=subprocess.STDOUT, start_new_session=True)


def wait_health(port, path, processes):
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            raise RuntimeError("An experiment server exited; inspect role logs")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"Startup timeout on {port}")


def options(args, output):
    return SimpleNamespace(
        model=args.model,
        kvio_urma_endpoint=str(args.endpoint),
        kvio_urma_library=str(args.library),
        kvio_urma_kernel=str(args.kernel),
        output=output,
        env=Path("/usr/local/Ascend/ascend-toolkit/set_env.sh"),
        binding_dir=None,
        baseline_results=None,
        prefill_devices=args.prefill_device,
        decode_devices=args.decode_device,
        tensor_parallel_size=1,
        prefill_port=8946,
        decode_port=8947,
        proxy_port=8948,
        prefill_kv_port=45710,
        decode_kv_port=45810,
        prefill_worker_port=57710,
        prefill_dp_port=57810,
        decode_worker_port=57910,
        decode_dp_port=58010,
        prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens,
        max_model_len=4096,
        prefill_batch_tokens=256,
        mtp_tokens=3,
        require_mtp_acceptance=True,
        decode_eager=True,
        compilation_mode=0,
        memory_utilization=0.85,
        rounds=args.rounds,
        hidden_state_prefetch=False,
        indexshare_prefetch=False,
        prefetch_top_k=2048,
        request_scenarios=None,
        batch_admission_barrier=False,
        max_num_seqs=1,
        cancel_probe=False,
        prepare_only=True,
    )


def prepare(args, variant):
    opt = options(args, args.output / variant)
    run, config = online.prepare(opt)
    for role in ("prefill", "decode"):
        command = config["commands"][role]
        command[command.index("--kv-cache-dtype") + 1] = "auto"
        command[command.index("--attention-config") + 1] = json.dumps({"indexer_kv_dtype": "bf16"})
        transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
        command[command.index("--kv-transfer-config") + 1] = json.dumps(transfer)
        additional = json.loads(command[command.index("--additional-config") + 1])
        if role == "decode":
            additional["sparse_kv_offload_config"].update(
                kvio_urma_endpoint=str(args.endpoint),
                kvio_urma_library=str(args.library),
                kvio_urma_kernel=str(args.kernel),
                kvio_urma_device="udmac0d1e2",
                kvio_urma_aivs=64,
            )
        command[command.index("--additional-config") + 1] = json.dumps(additional)
        script = run / f"launch-{role}.sh"
        hccl_port = 59100 if role == "prefill" else 59300
        script.write_text(
            "\n".join(
                (
                    "exec " + shlex.join(command)
                    if line.startswith("exec ")
                    else (
                        line
                        + "\nexport PYTORCH_NPU_ALLOC_CONF=expandable_segments:False"
                        + f"\nexport HCCL_IF_BASE_PORT={hccl_port}"
                        if line == "set -eo pipefail"
                        else line
                    )
                )
                for line in script.read_text().splitlines()
            )
            + "\n"
        )
    config.update(
        transport="native_URMA",
        main_kv_dtype="bfloat16",
        indexer_kv_dtype="bf16",
        actual_mtp=True,
    )
    (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return opt, run, config


def fetch(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30) as response:
        return response.read().decode()


def audit(run, rounds):
    deadline = time.monotonic() + 30
    while True:
        try:
            data = {role: json.loads((run / role / "worker-dp0.json").read_text()) for role in ("prefill", "decode")}
            if all(
                online.resources_idle(role, value) and value.get("complete", 0) >= rounds
                for role, value in data.items()
            ):
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if time.monotonic() > deadline:
            raise RuntimeError("P/D audit did not reach an idle completed state")
        time.sleep(0.2)
    hashes = {role: value.get("completed_component_hashes", {}) for role, value in data.items()}
    assert hashes["prefill"] and hashes["prefill"] == hashes["decode"], "P/D payload hash mismatch"
    assert all(not value["memfabric_modules"] and value.get("bytes", 0) > 0 for value in data.values())
    stats = data["decode"]["kvio_get_stats"]
    assert stats["get_descriptors"] > 0
    put_key = "urma_writeback_bytes"
    assert stats.get(put_key, 0) > 0, ("No accepted full-page writeback", stats)
    return data


def requests(args, opt, run, prompt_ids):
    results = []
    for number in range(args.rounds):
        if prompt_ids is None:
            text = "The following is a repetition task. Repeat the number seven separated by spaces. " * 1000
            prompt_ids = online.post(
                f"http://127.0.0.1:{opt.prefill_port}/tokenize", {"model": "kvio-online", "prompt": text}
            )["tokens"][: args.prompt_tokens]
            assert len(prompt_ids) == args.prompt_tokens
        before = fetch(opt.decode_port, "/metrics")
        begin = time.perf_counter()
        response = online.post(
            f"http://127.0.0.1:{opt.proxy_port}/v1/completions",
            {
                "model": "kvio-online",
                "prompt": prompt_ids,
                "max_tokens": args.output_tokens,
                "temperature": 0,
                "ignore_eos": True,
                "return_token_ids": True,
                "stream": False,
            },
            timeout=1800,
        )
        elapsed = time.perf_counter() - begin
        choice = response["choices"][0]
        tokens = choice.get("token_ids")
        if tokens is None:
            raise RuntimeError("Actual generated token IDs are required")
        assert len(tokens) == args.output_tokens
        result = dict(
            round=number,
            response_id=response["id"],
            choice_index=0,
            prompt_token_ids=prompt_ids,
            output_token_ids=tokens,
            wall_seconds=elapsed,
            response=response,
        )
        (run / f"request-{number}.json").write_text(json.dumps(result, indent=2) + "\n")
        (run / f"metrics-{number}-before.prom").write_text(before)
        (run / f"metrics-{number}-after.prom").write_text(fetch(opt.decode_port, "/metrics"))
        results.append(result)
        print(
            json.dumps(
                dict(
                    event="model_request",
                    variant=run.name,
                    round=number,
                    generated_tokens=len(tokens),
                    wall_seconds=elapsed,
                )
            ),
            flush=True,
        )
    return results, prompt_ids


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((args.model / "derivation.json").read_text())
    assert metadata["layers"] == 10 and metadata["draft_layers"] == 1
    outputs = {}
    prompt_ids = None
    for variant in ("native",):
        opt, run, config = prepare(args, variant)
        processes = []
        try:
            for role in ("prefill", "decode", "proxy"):
                processes.append(start(run / f"launch-{role}.sh", run / f"{role}.log"))
            for port, path in (
                (opt.prefill_port, "/health"),
                (opt.decode_port, "/health"),
                (opt.proxy_port, "/healthcheck"),
            ):
                wait_health(port, path, processes)
            print(json.dumps(dict(event="model_servers_ready", variant=variant)), flush=True)
            rounds, prompt_ids = requests(args, opt, run, prompt_ids)
            evidence = audit(run, args.rounds)
            sampling = [json.loads(line) for line in (run / "decode/mtp-sampling-dp0.jsonl").read_text().splitlines()]
            formal = {f"{r['response_id']}-0" for r in rounds}
            sampling = [row for row in sampling if row["external_request_id"] in formal]
            drafted = sum(row["scheduled_draft_count"] for row in sampling)
            accepted = sum(row["accepted_draft_tokens"] for row in sampling)
            assert drafted > 0, "MTP was configured but no actual draft proposals were observed"
            outputs[variant] = dict(
                rounds=rounds,
                audits=evidence,
                formal_sampling=sampling,
                drafted_tokens=drafted,
                accepted_draft_tokens=accepted,
            )
            (run / "result.json").write_text(json.dumps(outputs[variant], indent=2) + "\n")
        finally:
            for process in reversed(processes):
                stop(process)
    (args.output / "summary.json").write_text(
        json.dumps(
            dict(
                status="PASS",
                scope="10_layer_GLM_W4A8_actual_MTP3_decode",
                token_parity=None,
                full_model=False,
                results=outputs,
            ),
            indent=2,
        )
        + "\n"
    )
    print("REAL_GLM_MTP3_NATIVE_DECODE_PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "output", "endpoint", "library", "kernel"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prefill-device", default="0")
    parser.add_argument("--decode-device", default="1")
    parser.add_argument("--output-tokens", type=int, default=12)
    parser.add_argument("--prompt-tokens", type=int, default=2303)
    parser.add_argument("--rounds", type=int, default=2)
    arguments = parser.parse_args()
    main(arguments)
