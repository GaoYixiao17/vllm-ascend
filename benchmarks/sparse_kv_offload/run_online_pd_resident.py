# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Fresh same-TP/MTP/batch resident golden with actual execution/acceptance gates.

The reference uses MemFabric SDMA and dual Gather resident prefetch. It is a
functional golden, not a transport performance comparator.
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

import run_online_pd as online
from online_pd_admission import admission_enabled, collect_batch_admission
from online_pd_batch import (
    attach_batch_steps,
    batch_choices,
    batch_submission,
    read_batch_steps,
    request_groups,
    validate_batch_round_mapping,
)
from online_pd_mtp import fetch_mtp_metrics, finish_mtp_acceptance


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env", type=Path)
    parser.add_argument("--binding-dir", type=Path)
    parser.add_argument("--tensor-parallel-size", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--prefill-devices")
    parser.add_argument("--decode-devices")
    for role, defaults in (("prefill", (8918, 45410, 56310, 56410)), ("decode", (8919, 45510, 56510, 56610))):
        for suffix, default in zip(("port", "kv-port", "worker-port", "dp-port"), defaults):
            parser.add_argument(f"--{role}-{suffix}", type=int, default=default)
    parser.add_argument("--proxy-port", type=int, default=8920)
    parser.add_argument("--prompt-tokens", type=int, default=4096)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--request-scenarios", type=Path)
    parser.add_argument(
        "--batch-admission-barrier",
        action="store_true",
        help="Acceptance only: hold true KV-ready children until each complete local HTTP batch is ready",
    )
    parser.add_argument("--max-num-seqs", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--mtp-tokens", type=int, choices=(0, 3), default=0)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--prefill-batch-tokens", type=int, default=1024)
    parser.add_argument("--memory-utilization", type=float, default=0.85)
    parser.add_argument("--decode-full", action="store_true")
    parser.add_argument("--compilation-mode", type=int, choices=(0,), default=0)
    parser.add_argument("--require-mtp-acceptance", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args(argv)
    if not 0 < options.memory_utilization <= 1 or min(options.output_tokens, options.rounds) <= 0:
        parser.error("memory-utilization must be in (0,1], output-tokens and rounds must be positive")
    tp = options.tensor_parallel_size
    options.prefill_devices = options.prefill_devices or ",".join(map(str, range(tp)))
    options.decode_devices = options.decode_devices or ",".join(map(str, range(tp, 2 * tp)))
    options.decode_eager = not options.decode_full
    options.require_mtp_acceptance = options.require_mtp_acceptance or options.mtp_tokens > 0
    options.baseline_results = None
    return options


def prepare(options):
    if online.request_plan(options)["client_concurrency"] != 1:
        raise ValueError("The resident MTP/batch collector requires one HTTP client")
    actual_prepare_only = options.prepare_only
    options.prepare_only = True  # References have no predecessor golden.
    try:
        output, config = online.prepare(options)
    finally:
        options.prepare_only = actual_prepare_only
    config.update(
        reference_backend="memfabric_gather_resident",
        transfer_protocol="sdma",
        transport="memfabric_sdma_reference",
        comparison_performed=False,
        sparse_offload=True,
        kv_connector="SfaRemoteD2HConnector",
        prefetch_indexshare_kv=True,
        enable_prefetch_with_hidden_states=True,
        prefetch_flags={"hidden_state": True, "indexshare": True, "prefetch_top_k": 2048},
    )
    for role in ("prefill", "decode"):
        command = config["commands"][role]
        index = command.index("--kv-transfer-config") + 1
        transfer = json.loads(command[index])
        transfer["engine_id"] = f"resident-mtp-batch-{role}"
        transfer["kv_connector_extra_config"] = {
            "transfer_backend": "memfabric",
            "memfabric_transfer_protocol": "sdma",
            "use_layerwise": True,
        }
        command[index] = json.dumps(transfer)
        index = command.index("--additional-config") + 1
        additional = json.loads(command[index])
        sparse = additional["sparse_kv_offload_config"]
        sparse.pop("kvio_mock", None)
        if role == "decode":
            sparse.update(
                transfer_backend="memfabric",
                prefetch_indexshare_kv=True,
                enable_prefetch_with_hidden_states=True,
                prefetch_top_k=2048,
            )
        command[index] = json.dumps(additional)
        script = output / f"launch-{role}.sh"
        script.write_text(
            "\n".join(
                "exec " + shlex.join(command) if line.startswith("exec ") else line
                for line in script.read_text().splitlines()
            )
            + "\n"
        )
        bootstrap = output / role / "bootstrap/sitecustomize.py"
        text = (
            ("import vllm_ascend\n" + f"vllm_ascend.__path__.insert(0, {str(options.binding_dir.resolve())!r})\n")
            if options.binding_dir
            else ""
        )
        text += "import sys\n" + f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
        if role == "decode" and admission_enabled(options):
            text += "from online_pd_admission import install_batch_admission\n"
            text += f"install_batch_admission({str(output / role)!r}, {options.max_num_seqs})\n"
        if role == "decode" and options.max_num_seqs > 1:
            text += "from online_pd_batch import install_device_batch_audit\n"
            text += f"install_device_batch_audit({str(output / role)!r})\n"
        if role == "decode" and options.require_mtp_acceptance:
            text += "from online_pd_mtp import install_mtp_sampling_audit\n"
            text += f"install_mtp_sampling_audit({str(output / role)!r})\n"
        if options.tensor_parallel_size > 1:
            text += "from online_pd_topology import install_tp_execution_audit\n"
            text += (
                f"install_tp_execution_audit({str(output / role)!r}, "
                f"native_replay={role == 'decode' and not options.decode_eager!r})\n"
            )
        bootstrap.write_text(text)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return output, config


def collect(options, output, launch_config):
    plan, topology = online.request_plan(options), online.parallel_topology(options)
    before = (
        fetch_mtp_metrics(options.decode_port, output / "mtp-metrics-before.prom")
        if options.require_mtp_acceptance
        else None
    )
    rounds, submissions = [], []
    for group in request_groups(plan):
        prompts = [
            online.request_tokens(request, number, f"http://127.0.0.1:{options.prefill_port}/tokenize")
            for number, request in group
        ]
        prompt = prompts if plan["max_num_seqs"] > 1 else prompts[0]
        response = online.post(
            f"http://127.0.0.1:{options.proxy_port}/v1/completions", online.completion_body(group[0][1], prompt)
        )
        choices = batch_choices(response, len(group))
        (output / f"group-{group[0][1]['group']}.json").write_text(json.dumps(response, indent=2) + "\n")
        for (number, request), tokens, choice in zip(group, prompts, choices):
            generated = choice.get("token_ids")
            if (
                not isinstance(generated, list)
                or len(generated) != request["output_tokens"]
                or any(type(token) is not int or token < 0 for token in generated)
            ):
                raise RuntimeError("Resident reference requires complete actual output token IDs for every child")
            rounds.append(
                {
                    "round": number,
                    **request,
                    "prompt_token_ids": tokens,
                    "output_token_ids": generated,
                    "response_id": response["id"],
                    "choice_index": choice["index"],
                }
            )
        submissions.append(batch_submission(group, response))
    batch = (
        attach_batch_steps(
            plan,
            submissions,
            read_batch_steps(output / "decode"),
            topology=topology,
            run=output,
            decode_eager=options.decode_eager,
        )
        if plan["max_num_seqs"] > 1
        else []
    )
    if plan["max_num_seqs"] > 1:
        validate_batch_round_mapping(plan, batch, rounds)
    execution = (
        online.collect_tp_execution_evidence(output, topology, rounds) if options.tensor_parallel_size > 1 else None
    )
    native = (
        online.collect_tp_native_replay_evidence(output, topology, rounds)
        if options.tensor_parallel_size > 1 and not options.decode_eager
        else None
    )
    acceptance = (
        finish_mtp_acceptance(options, output, rounds, before, topology=topology)
        if options.require_mtp_acceptance
        else None
    )
    config = {
        **launch_config,
        "model_config_sha256": hashlib.sha256((options.model / "config.json").read_bytes()).hexdigest(),
        "max_model_len": options.max_model_len,
        "seed": 1024,
        "kv_cache_dtype": "int8",
        "indexer_kv_dtype": "int8",
    }
    result = {
        "status": "passed",
        "reference_backend": "memfabric_gather_resident",
        "config": config,
        "rounds": rounds,
        "native_replay_observed": online.validate_native_replay(output, options.decode_eager),
        "tp_execution_evidence": execution,
        "tp_native_replay_evidence": native,
        "device_batch_evidence": batch,
        "mtp_acceptance_evidence": acceptance,
        "queue_evidence": [],
        "batch_admission_evidence": collect_batch_admission(options, output, rounds, topology=topology, plan=plan),
        "comparison_performed": False,
    }
    for name, value in (
        ("baseline.json", result),
        ("summary.json", result),
        ("device-batch-evidence.json", batch),
        ("queue-evidence.json", []),
    ):
        (output / name).write_text(json.dumps(value, indent=2) + "\n")
    return result


def main():
    options = parse_arguments()
    output, config = prepare(options)
    print(
        json.dumps({"output": str(output), "prepare_only": options.prepare_only, "source": str(online.REPO)}),
        flush=True,
    )
    if options.prepare_only:
        return
    processes = []
    try:
        for role in ("prefill", "decode", "proxy"):
            with (output / f"{role}.log").open("w") as log:
                process = subprocess.Popen(
                    ["bash", str(output / f"launch-{role}.sh")],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            processes.append(process)
            (output / f"{role}.pid").write_text(str(process.pid))
        deadline = time.monotonic() + 1800
        for port, endpoint in (
            (options.prefill_port, "/health"),
            (options.decode_port, "/health"),
            (options.proxy_port, "/healthcheck"),
        ):
            while True:
                if any(process.poll() is not None for process in processes):
                    raise RuntimeError("A resident reference process exited; inspect role logs")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{endpoint}", timeout=2):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Resident reference startup timed out")
                    time.sleep(1)
        collect(options, output, config)
    except Exception as error:
        (output / "summary.json").write_text(json.dumps({"status": "failed", "error": str(error)}, indent=2) + "\n")
        raise
    finally:
        for process in reversed(processes):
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
