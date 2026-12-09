# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Prepare or run actual KVIO connector P/D servers through the layerwise proxy.

Initial P/D ingress uses bounded TCP; cold KV reads/writes use native URMA. A reduced checkpoint runs
the real model but is not acceptance of the full 78-layer GLM checkpoint.
"""

import argparse
import concurrent.futures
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

from online_pd_admission import (
    admission_enabled,
    collect_batch_admission,
    validate_admission_evidence,
    validate_admission_scope,
)
from online_pd_batch import (
    attach_batch_steps,
    batch_choices,
    batch_submission,
    read_batch_steps,
    request_groups,
    validate_batch_round_mapping,
    validate_device_batch_evidence,
)
from online_pd_batch_prefetch import collect_batch_prefetch_execution
from online_pd_cancel_probe import run_cancel_probe
from online_pd_mtp import fetch_mtp_metrics, finish_mtp_acceptance, validate_mtp_acceptance
from online_pd_prefetch import collect_prefetch_execution, snapshot_prefetch
from online_pd_topology import (
    collect_tp_execution_evidence,
    collect_tp_native_replay_evidence,
    validate_shared_store_identity,
    validate_tp_execution_evidence,
    validate_tp_native_replay_evidence,
    validate_worker_ranks,
)

REPO = Path(__file__).resolve().parents[2]
WORKER_MODULE = "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_worker"
PROXY = REPO / "examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py"
SUPPORTED_TENSOR_PARALLEL_SIZES = (1, 2, 4, 8)


def devices(value):
    result = tuple(int(item) for item in value.split(","))
    if not result or len(set(result)) != len(result) or any(item < 0 for item in result):
        raise ValueError("Device lists must contain distinct nonnegative integers")
    return result


def parallel_topology(options):
    tp = getattr(options, "tensor_parallel_size", 1)
    if type(tp) is not int or tp not in SUPPORTED_TENSOR_PARALLEL_SIZES:
        raise ValueError("tensor-parallel-size must be 1, 2, 4 or 8")
    counts = {
        role: len(devices(getattr(options, f"{role}_devices", getattr(options, "devices", "0"))))
        for role in ("prefill", "decode")
    }
    if any(count % tp for count in counts.values()):
        raise ValueError("Each role's device count must be divisible by tensor-parallel-size")
    return {
        "tensor_parallel_size": tp,
        "prefill_data_parallel_size": counts["prefill"] // tp,
        "decode_data_parallel_size": counts["decode"] // tp,
        "prefill_expert_parallel_size": counts["prefill"],
        "decode_expert_parallel_size": counts["decode"],
        "enable_expert_parallel": True,
    }


def request_plan(options):
    """Normalize ordered clients or explicit children of an HTTP prompt batch."""
    path = getattr(options, "request_scenarios", None)
    source = json.loads(path.read_text()) if path else {}
    if not isinstance(source, dict) or set(source) - {"requests", "client_concurrency", "max_num_seqs"}:
        raise ValueError("Request scenarios must contain requests, client_concurrency and max_num_seqs only")
    concurrency = source.get("client_concurrency", 1)
    maximum = getattr(options, "max_num_seqs", 1)
    configured_maximum = source.get("max_num_seqs", maximum)
    if type(maximum) is not int or maximum not in (1, 2, 4) or configured_maximum != maximum:
        raise ValueError("max_num_seqs must be 1, 2 or 4 and match the scenario")
    if type(configured_maximum) is not int:
        raise ValueError("Scenario max_num_seqs must be an integer")
    if type(concurrency) is not int or concurrency not in (1, 2):
        raise ValueError("client_concurrency must be 1 or 2")
    if maximum > 1 and (path is None or concurrency != 1):
        raise ValueError("Device batch scenarios require explicit groups and one HTTP client")
    entries = (
        source.get("requests")
        if path
        else [
            {
                "request_id": f"round-{number}",
                "prompt_tokens": options.prompt_tokens,
                "output_tokens": options.output_tokens,
                "group": number,
            }
            for number in range(options.rounds)
        ]
    )
    if not isinstance(entries, list) or not entries:
        raise ValueError("Request scenarios require a nonempty requests list")
    requests, identifiers, previous_group = [], set(), -1
    for number, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) - {
            "request_id",
            "prompt_tokens",
            "output_tokens",
            "prompt_token_ids",
            "group",
        }:
            raise ValueError(
                "Each request must explicitly describe its id, input/output lengths and optional token IDs/group"
            )
        identifier = entry.get("request_id", f"request-{number}")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("Scenario request IDs must be nonempty and unique")
        identifiers.add(identifier)
        tokens = entry.get("prompt_token_ids")
        prompt = entry.get("prompt_tokens", len(tokens) if isinstance(tokens, list) else None)
        output, group = entry.get("output_tokens", options.output_tokens), entry.get("group", number // concurrency)
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (prompt, output)):
            raise ValueError("Scenario prompt/output token lengths must be positive integers")
        if (
            isinstance(group, bool)
            or not isinstance(group, int)
            or group < 0
            or group not in (previous_group, previous_group + 1)
        ):
            raise ValueError("Scenario groups must be contiguous and ordered from zero")
        previous_group = group
        record = {"request_id": identifier, "prompt_tokens": prompt, "output_tokens": output, "group": group}
        if tokens is not None:
            if (
                not isinstance(tokens, list)
                or len(tokens) != prompt
                or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in tokens)
            ):
                raise ValueError("Explicit scenario prompt token IDs must exactly match prompt_tokens")
            record["prompt_token_ids"] = tokens
        requests.append(record)
    if concurrency == 2 and not any(a["group"] == b["group"] for a, b in zip(requests, requests[1:])):
        raise ValueError("Two-client scenarios require at least one group containing multiple requests")
    plan = {
        "schema_version": 1,
        "max_num_seqs": 1,
        "client_concurrency": concurrency,
        "admission_policy": "ordered_running_then_waiting" if concurrency == 2 else "sequential",
        "execution_scope": "client_queue_only_device_max_num_seqs_1",
        "requests": requests,
    }
    if maximum > 1:
        groups = request_groups(plan)
        if any(len(group) > maximum for group in groups) or not any(len(group) == maximum for group in groups):
            raise ValueError("Device batches must fit max_num_seqs and include a full-capacity group")
        if any(len({request["output_tokens"] for _, request in group}) != 1 for group in groups):
            raise ValueError("Children in one HTTP prompt batch require identical output token limits")
        plan.update(
            max_num_seqs=maximum,
            admission_policy="single_http_prompt_batch",
            execution_scope="local_same_step_device_batch",
        )
    return plan


def plan_provenance(options):
    plan = request_plan(options)
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "request_scenarios": plan,
        "request_scenarios_sha256": digest,
        "compilation_mode": decoder_compilation_mode(options),
    }


def decoder_compilation_mode(options):
    mode = getattr(options, "compilation_mode", 3)
    if type(mode) is not int or mode not in (0, 3):
        raise ValueError("compilation-mode must be 0 (native ACLGraph only) or 3 (vLLM compilation)")
    return mode


def validate_request_lengths(options, model):
    plan = request_plan(options)
    for request in plan["requests"]:
        if request["prompt_tokens"] <= model.get("index_topk", 2048):
            raise ValueError("Every prompt must exceed sparse TopK to exercise remote GET")
        if request["prompt_tokens"] + request["output_tokens"] + options.mtp_tokens >= options.max_model_len:
            raise ValueError("max-model-len must leave room for every prompt, output and draft tokens")
    return plan


def metric_gauges(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        lines = response.read().decode().splitlines()
    return {
        name: sum(
            float(line.rsplit(" ", 1)[1])
            for line in lines
            if line.startswith(f"vllm:num_requests_{name}{{") or line.startswith(f"vllm:num_requests_{name} ")
        )
        for name in ("running", "waiting")
    }


def run_ordered_requests(plan, invoke, read_metrics=None, *, admission_timeout=30):
    """Bound client overlap while proving the first request reached D first.

    With device max_num_seqs=1, observe running before submitting its successor,
    then require waiting while the first future remains incomplete. This
    verifies queueing; it does not test simultaneous device batch execution.
    """
    records, evidence = [None] * len(plan["requests"]), []
    if plan["client_concurrency"] == 1:
        for number, request in enumerate(plan["requests"]):
            records[number] = invoke(number, request)
        return records, evidence
    if read_metrics is None:
        raise ValueError("Concurrent client scenarios require actual Decode metrics")

    def observe(name, pending):
        deadline = time.monotonic() + admission_timeout
        while time.monotonic() < deadline:
            if pending.done():
                pending.result()
                raise RuntimeError("Request finished before actual client queue overlap could be proved")
            gauges = read_metrics()
            if gauges.get(name, 0) >= 1 and (name != "running" or gauges.get("waiting", 0) == 0):
                return gauges
            time.sleep(0.05)
        raise TimeoutError(f"Decode did not report requests {name}; ordered client overlap is unverified")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        pending, group = [], None
        for number, request in enumerate(plan["requests"]):
            if request["group"] != group:
                for index, future in pending:
                    records[index] = future.result()
                pending, group = [], request["group"]
                deadline = time.monotonic() + admission_timeout
                while True:
                    idle = read_metrics()
                    if idle.get("running", 0) == idle.get("waiting", 0) == 0:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Decode did not become idle before the next ordered group")
                    time.sleep(0.05)
            if pending:
                gauges = observe("running", pending[0][1])
            future = pool.submit(invoke, number, request)
            if pending:
                queued = observe("waiting", pending[0][1])
                evidence.append(
                    {
                        "first": pending[0][0],
                        "queued": number,
                        "group": group,
                        "running_before_submit": gauges,
                        "queue_observed": queued,
                    }
                )
            pending.append((number, future))
            if len(pending) == 2:
                index, first = pending.pop(0)
                records[index] = first.result()
        for index, future in pending:
            records[index] = future.result()
    return records, evidence


def validate_queue_evidence(plan, evidence):
    expected = [
        (number - 1, number, request["group"])
        for number, request in enumerate(plan["requests"])
        if number and request["group"] == plan["requests"][number - 1]["group"]
    ]
    if plan["client_concurrency"] == 1:
        expected = []
    if not isinstance(evidence, list) or len(evidence) != len(expected):
        raise ValueError("Every concurrent scenario pair requires actual running/waiting queue evidence")
    for record, (first, queued, group) in zip(evidence, expected):
        if any(record.get(key) != value for key, value in (("first", first), ("queued", queued), ("group", group))):
            raise ValueError("Queue evidence does not match the exact scenario admission order")
        running, waiting = record.get("running_before_submit", {}), record.get("queue_observed", {})
        if running.get("running", 0) < 1 or running.get("waiting", 0) != 0 or waiting.get("waiting", 0) < 1:
            raise ValueError("Queue evidence must prove running before submission and waiting after it")


def request_tokens(request, number, tokenize_url, *, send=None):
    if "prompt_token_ids" in request:
        return request["prompt_token_ids"]
    text = f"Context for request {number}: the answer is seven. " * request["prompt_tokens"]
    tokens = (post if send is None else send)(tokenize_url, {"model": "kvio-online", "prompt": text})["tokens"][
        : request["prompt_tokens"]
    ]
    if len(tokens) != request["prompt_tokens"]:
        raise RuntimeError("Tokenizer did not produce the exact scenario prompt length")
    return tokens


def completion_body(request, tokens):
    return {
        "model": "kvio-online",
        "prompt": tokens,
        "max_tokens": request["output_tokens"],
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": False,
    }


def server_arguments(options, role):
    producer = role == "prefill"
    cards = devices(options.prefill_devices if producer else options.decode_devices)
    tp = getattr(options, "tensor_parallel_size", 1)
    if type(tp) is not int or tp not in SUPPORTED_TENSOR_PARALLEL_SIZES or len(cards) % tp:
        raise ValueError("Device count must divide into TP groups of size 1, 2, 4 or 8")
    offload = {"enabled": not producer}
    if not producer:
        offload.update(
            transfer_backend="kvio",
            kvio_urma_endpoint=str(getattr(options, "kvio_urma_endpoint", "")),
            kvio_urma_library=str(getattr(options, "kvio_urma_library", "")),
            kvio_urma_kernel=str(getattr(options, "kvio_urma_kernel", "")),
            lookup_backend="turbo_lookup",
            async_maintain=True,
            keep_device_kv_cache=False,
            dram_size_per_dp_GB=1,
            topk_buffer_size=4096,
            prefetch_indexshare_kv=getattr(options, "indexshare_prefetch", False),
            enable_prefetch_with_hidden_states=getattr(options, "hidden_state_prefetch", False),
            prefetch_top_k=getattr(options, "prefetch_top_k", 2048),
        )
        if getattr(options, "kvio_urma_device", ""):
            offload["kvio_urma_device"] = options.kvio_urma_device
    args = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(options.model.resolve()),
        "--host",
        getattr(options, "api_host", "127.0.0.1"),
        "--port",
        str(options.prefill_port if producer else options.decode_port),
        "--served-model-name",
        "kvio-online",
        "--trust-remote-code",
        "--quantization",
        "ascend",
        "--tensor-parallel-size",
        str(tp),
        "--data-parallel-size",
        str(len(cards) // tp),
        "--data-parallel-size-local",
        str(len(cards) // tp),
        "--api-server-count",
        "1",
        "--enable-expert-parallel",
        "--max-model-len",
        str(options.max_model_len),
        "--max-num-seqs",
        str(getattr(options, "max_num_seqs", 1)),
        "--block-size",
        "128",
        "--max-num-batched-tokens",
        str(
            options.prefill_batch_tokens if producer else getattr(options, "max_num_seqs", 1) * (options.mtp_tokens + 1)
        ),
        "--num-gpu-blocks-override",
        str(getattr(options, "max_num_seqs", 1) * ((options.max_model_len + 127) // 128) + 8),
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
                "kv_connector_extra_config": {"transfer_backend": "kvio", "use_layerwise": True},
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
        graph = {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [
                size * (options.mtp_tokens + 1) for size in range(1, getattr(options, "max_num_seqs", 1) + 1)
            ],
        }
    if not producer:
        graph["mode"] = decoder_compilation_mode(options)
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
    admission = config.get("acceptance_batch_admission", False)
    if type(admission) is not bool or admission is not admission_enabled(options):
        raise ValueError("Baseline acceptance_batch_admission mode does not match the target")
    reference_mode = config.get("compilation_mode", 3)
    if type(reference_mode) is not int or reference_mode != decoder_compilation_mode(options):
        raise ValueError("Standalone baseline compilation_mode does not match the decoder compilation mode")
    plan = request_plan(options)
    explicit = getattr(options, "request_scenarios", None) is not None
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
        "prompt_tokens": None if explicit else options.prompt_tokens,
        "output_tokens": None if explicit else options.output_tokens,
        "rounds": len(plan["requests"]),
        "max_model_len": options.max_model_len,
        "seed": 1024,
        "kv_cache_dtype": "int8",
        "indexer_kv_dtype": "int8",
        "snapshot_restore": False,
    }
    if explicit or "request_scenarios" in config:
        expected.update(plan_provenance(options))
        # Historical baselines predate this field and used vLLM mode 3.
        # The explicit comparison above prevents mode 0 accepting them.
        expected.pop("compilation_mode")
    topology = parallel_topology(options)
    if topology["tensor_parallel_size"] > 1 or "parallel_topology" in config:
        expected["parallel_topology"] = topology
    if topology["tensor_parallel_size"] > 1 and reference != "memfabric_gather_resident":
        raise ValueError("TP acceptance requires a measured same-TP/DP/EP resident reference")
    if (
        not valid_reference
        or baseline.get("status") != "passed"
        or any(config.get(key) != value for key, value in expected.items())
    ):
        raise ValueError("Standalone baseline provenance does not match model, input/output, MTP, mode and rounds")
    if not options.decode_eager and baseline.get("native_replay_observed") is not True:
        raise ValueError("Standalone FULL baseline has no actual native replay evidence")
    rounds = baseline.get("rounds", [])
    if not isinstance(rounds, list) or len(rounds) != len(plan["requests"]):
        raise ValueError("Standalone baseline must contain every complete round")
    for number, record in enumerate(rounds):
        request = plan["requests"][number]
        if record.get("round") != number:
            raise ValueError("Standalone baseline round indices must be contiguous")
        if (explicit or "request_scenarios" in config) and any(
            record.get(key) != request[key] for key in ("request_id", "group", "prompt_tokens", "output_tokens")
        ):
            raise ValueError("Baseline request identity, order and lengths must match the scenario")
        for field, length in (
            ("prompt_token_ids", request["prompt_tokens"]),
            ("output_token_ids", request["output_tokens"]),
        ):
            tokens = record.get(field)
            if (
                not isinstance(tokens, list)
                or len(tokens) != length
                or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in tokens)
            ):
                raise ValueError("Standalone baseline contains incomplete or invalid token IDs")
        if "prompt_token_ids" in request and record["prompt_token_ids"] != request["prompt_token_ids"]:
            raise ValueError("Baseline prompt token IDs differ from the explicit request scenario")
    if plan["client_concurrency"] == 2:
        validate_queue_evidence(plan, baseline.get("queue_evidence", []))
    if plan["max_num_seqs"] > 1:
        if reference != "memfabric_gather_resident":
            raise ValueError("Device batch acceptance requires a measured same-batch resident reference")
        validate_device_batch_evidence(
            plan, baseline.get("device_batch_evidence", []), topology=topology, decode_eager=options.decode_eager
        )

    if plan["max_num_seqs"] > 1 and (
        topology["tensor_parallel_size"] > 1 or getattr(options, "require_mtp_acceptance", False)
    ):
        validate_batch_round_mapping(plan, baseline.get("device_batch_evidence", []), rounds)
    if getattr(options, "require_mtp_acceptance", False):
        validate_mtp_acceptance(baseline.get("mtp_acceptance_evidence"), rounds, topology=topology)
    if topology["tensor_parallel_size"] > 1:
        validate_tp_execution_evidence(baseline.get("tp_execution_evidence"), topology, rounds)
        if not options.decode_eager:
            validate_tp_native_replay_evidence(baseline.get("tp_native_replay_evidence"), topology, rounds)
    if admission_enabled(options):
        validate_admission_scope(options, plan, topology)
        validate_admission_evidence(baseline.get("batch_admission_evidence"), rounds, topology, plan["max_num_seqs"])
    return baseline


def prepare(options):
    """Validate the acceptance scope and prepare isolated P/D/proxy launches."""
    decoder_compilation_mode(options)
    prefill_cards, decode_cards = devices(options.prefill_devices), devices(options.decode_devices)
    if getattr(options, "prefill_host", "127.0.0.1") in ("127.0.0.1", "localhost", "0.0.0.0", "::1") and (
        set(prefill_cards) & set(decode_cards)
    ):
        raise ValueError("P and D must use disjoint device groups")
    topology = parallel_topology(options)
    if topology["tensor_parallel_size"] > 1 and (
        len(prefill_cards) != topology["tensor_parallel_size"] or len(decode_cards) != topology["tensor_parallel_size"]
    ):
        raise ValueError("TP acceptance requires exactly one TP group per role")
    ports = [
        getattr(options, name)
        for name in (
            "prefill_port",
            "decode_port",
            "proxy_port",
            "prefill_worker_port",
            "decode_worker_port",
            "prefill_dp_port",
            "decode_dp_port",
        )
    ]
    for role in ("prefill", "decode"):
        base = getattr(options, f"{role}_kv_port")
        rank_count = topology["tensor_parallel_size"] * topology[f"{role}_data_parallel_size"]
        ports.extend(base + rank for rank in range(rank_count))
    if len(set(ports)) != len(ports) or any(not 0 < port < 65536 for port in ports):
        raise ValueError("Server, all per-rank connector and distributed ports must be distinct and in 1..65535")
    if options.env and not options.env.is_file():
        raise ValueError("The runtime environment script must exist")
    if options.binding_dir and not options.binding_dir.is_dir():
        raise ValueError("The operator binding directory must exist")
    if not 1 <= getattr(options, "prefetch_top_k", 2048) <= 2048:
        raise ValueError("prefetch-top-k must be in [1, 2048]")
    model = json.loads((options.model / "config.json").read_text())
    if "GlmMoeDsaForCausalLM" not in model.get("architectures", []):
        raise ValueError("This model runner requires a real GLM DSA checkpoint")
    plan = validate_request_lengths(options, model)
    validate_admission_scope(options, plan, topology)
    if plan["client_concurrency"] == 2 and (len(prefill_cards) != 1 or len(decode_cards) != 1):
        raise ValueError("Ordered client queue scenarios currently require one device per role")
    if plan["max_num_seqs"] > 1 and any(topology[f"{role}_data_parallel_size"] != 1 for role in ("prefill", "decode")):
        raise ValueError("Device batch acceptance requires exactly one local TP group per role")
    if options.mtp_tokens not in (0, 3):
        raise ValueError("Supported validation stages are no MTP or MTP3")
    if (
        topology["tensor_parallel_size"] > 1
        and options.mtp_tokens
        and not getattr(options, "require_mtp_acceptance", False)
    ):
        raise ValueError("Multi-TP MTP3 acceptance requires --require-mtp-acceptance")
    if getattr(options, "require_mtp_acceptance", False) and not options.mtp_tokens:
        raise ValueError("require-mtp-acceptance requires actual MTP tokens")
    if options.mtp_tokens and not model.get("num_nextn_predict_layers"):
        raise ValueError("MTP validation requires real draft layers in the checkpoint")
    if not 0 < options.prefill_batch_tokens <= options.max_model_len:
        raise ValueError("prefill-batch-tokens must be positive and no larger than max-model-len")
    if options.prefill_batch_tokens < plan["max_num_seqs"]:
        raise ValueError("prefill-batch-tokens must accommodate every sequence")
    baseline = load_baseline(options)
    run = options.output.resolve()
    run.mkdir(parents=True, exist_ok=False)
    if baseline is not None:
        (run / "baseline-input.json").write_text(json.dumps(baseline, indent=2) + "\n")
    config = {
        "model": str(options.model.resolve()),
        "main_layers": model["num_hidden_layers"],
        "full_78_layer_model": model["num_hidden_layers"] == 78,
        "transport": "native_URMA_with_TCP_ingress",
        "snapshot_restore": False,
        "acceptance_batch_admission": admission_enabled(options),
        "mtp_tokens": options.mtp_tokens,
        "decode_eager": options.decode_eager,
        "compilation_mode": decoder_compilation_mode(options),
        "prompt_tokens": None if getattr(options, "request_scenarios", None) else options.prompt_tokens,
        "output_tokens": None if getattr(options, "request_scenarios", None) else options.output_tokens,
        "rounds": len(plan["requests"]),
        "prefill_batch_tokens": options.prefill_batch_tokens,
        "prefill_devices": list(prefill_cards),
        "decode_devices": list(decode_cards),
        "parallel_topology": topology,
        "baseline_source": (
            str(options.baseline_results.resolve()) if baseline is not None else "unprovided_prepare_only"
        ),
        "baseline_sha256": (
            hashlib.sha256(options.baseline_results.read_bytes()).hexdigest() if baseline is not None else None
        ),
        "commands": {},
        "cancel_probe": getattr(options, "cancel_probe", False),
        "require_mtp_acceptance": getattr(options, "require_mtp_acceptance", False),
        "prefetch_flags": {
            "hidden_state": getattr(options, "hidden_state_prefetch", False),
            "indexshare": getattr(options, "indexshare_prefetch", False),
            "prefetch_top_k": getattr(options, "prefetch_top_k", 2048),
        },
        **plan_provenance(options),
    }
    prefetch_requested = bool(
        getattr(options, "hidden_state_prefetch", False) or getattr(options, "indexshare_prefetch", False)
    )
    for role, cards in (("prefill", prefill_cards), ("decode", decode_cards)):
        boot = run / role / "bootstrap"
        boot.mkdir(parents=True)
        (boot / "sitecustomize.py").write_text(
            f"import sys\nsys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
            "from run_online_pd import install_online_audit\n"
            f"install_online_audit({role!r}, {str(run / role)!r})\n"
        )
        if role == "decode" and admission_enabled(options):
            with (boot / "sitecustomize.py").open("a") as stream:
                stream.write(
                    "from online_pd_admission import install_batch_admission\n"
                    f"install_batch_admission({str(run / role)!r}, {plan['max_num_seqs']})\n"
                )
        if role == "decode" and plan["max_num_seqs"] > 1:
            with (boot / "sitecustomize.py").open("a") as stream:
                stream.write(
                    "from online_pd_batch import install_device_batch_audit\n"
                    f"install_device_batch_audit({str(run / role)!r})\n"
                )
        if role == "decode" and getattr(options, "require_mtp_acceptance", False):
            with (boot / "sitecustomize.py").open("a") as stream:
                stream.write(
                    "from online_pd_mtp import install_mtp_sampling_audit\n"
                    f"install_mtp_sampling_audit({str(run / role)!r})\n"
                )
        if (
            role == "decode"
            and topology["tensor_parallel_size"] > 1
            and (getattr(options, "hidden_state_prefetch", False) or getattr(options, "indexshare_prefetch", False))
        ):
            with (boot / "sitecustomize.py").open("a") as stream:
                stream.write("from online_pd_prefetch import install_prefetch_audit\ninstall_prefetch_audit()\n")
        if topology["tensor_parallel_size"] > 1:
            with (boot / "sitecustomize.py").open("a") as stream:
                stream.write(
                    "from online_pd_topology import install_tp_execution_audit\n"
                    f"install_tp_execution_audit({str(run / role)!r}, "
                    f"native_replay={role == 'decode' and not options.decode_eager!r}, "
                    f"prefetch={role == 'decode' and prefetch_requested!r})\n"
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
        getattr(options, "prefill_host", "127.0.0.1"),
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
            completed = getattr(self, "_benchmark_completed_component_hashes", {})
            for record in (before, audit):
                for receipt in record.get("receipts", {}).values():
                    if receipt.get("status") == "complete":
                        completed.update(receipt.get("component_hashes", {}))
            self._benchmark_completed_component_hashes = completed
            audit["completed_component_hashes"] = dict(completed)
            audit["memfabric_modules"] = sorted(
                name
                for name in tuple(sys.modules)
                if name == "memfabric_hybrid" or name.startswith("memfabric_hybrid.")
            )
            parallel = self.vllm_config.parallel_config
            rank = parallel.data_parallel_rank
            tp_size = getattr(parallel, "tensor_parallel_size", 1)
            tp_rank = audit.get("tp_rank", getattr(self, "tp_rank", 0 if tp_size == 1 else None))
            if type(tp_rank) is not int or not 0 <= tp_rank < tp_size:
                raise RuntimeError("TP audit requires the actual worker tensor-parallel rank")
            audit.update(
                data_parallel_rank=rank,
                tensor_parallel_rank=tp_rank,
                tensor_parallel_size=tp_size,
                data_parallel_size=getattr(parallel, "data_parallel_size", 1),
            )
            manager = getattr(self, "offload_manager", None)
            backend = getattr(manager, "native_storage", None)
            if manager is not None and hasattr(manager, "_benchmark_prefetch_launches"):
                audit["prefetch_audit"] = snapshot_prefetch(manager)
            if backend is not None:
                audit["kvio_get_stats"] = backend.stats
                identity = getattr(backend, "audit_identity", None)
                if identity is not None:
                    audit["storage_identity"] = dict(identity)
                store = getattr(backend, "shared_store", None)
                if store is not None:
                    audit["shared_store_identity"] = dict(store.audit_identity)
            filename = f"worker-dp{rank}.json" if tp_size == 1 else f"worker-dp{rank}-tp{tp_rank}.json"
            (destination / filename).write_text(json.dumps(audit, indent=2) + "\n")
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


def run_batch_requests(options, run, baseline, plan):
    """Keep exact golden child order and require actual local decode batching."""
    records, submissions = [None] * len(plan["requests"]), []
    for group in request_groups(plan):
        references = [baseline["rounds"][number] for number, _ in group]
        body = completion_body(group[0][1], [record["prompt_token_ids"] for record in references])
        response = post(f"http://127.0.0.1:{options.proxy_port}/v1/completions", body)
        choices = batch_choices(response, len(group))
        (run / f"batch-group-{group[0][1]['group']}.json").write_text(json.dumps(response, indent=2) + "\n")
        for (number, request), reference, choice in zip(group, references, choices):
            generated = choice.get("token_ids")
            (run / f"round-{number}.json").write_text(
                json.dumps({"request": request, "baseline": reference, "online_pd": choice}, indent=2) + "\n"
            )
            if generated != reference["output_token_ids"] or len(generated) != request["output_tokens"]:
                raise RuntimeError(
                    f"Online batch child differs from its exact resident reference; see round-{number}.json"
                )
            records[number] = {
                "round": number,
                "request_id": request["request_id"],
                "group": request["group"],
                "prompt_tokens": len(reference["prompt_token_ids"]),
                "output_tokens": len(generated),
                "tokens_match": True,
                "first_difference": None,
            }
            if getattr(options, "require_mtp_acceptance", False) or getattr(options, "tensor_parallel_size", 1) > 1:
                records[number].update(response_id=response.get("id"), choice_index=choice["index"])
        submissions.append(batch_submission(group, response))
    evidence = attach_batch_steps(
        plan,
        submissions,
        read_batch_steps(run / "decode"),
        topology=parallel_topology(options),
        run=run,
        decode_eager=options.decode_eager,
    )
    (run / "device-batch-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    (run / "queue-evidence.json").write_text("[]\n")
    return records


def run_requests(options, run):
    proxy = f"http://127.0.0.1:{options.proxy_port}"
    baseline_path = run / "baseline-input.json"
    if not baseline_path.is_file():
        raise RuntimeError("Online model acceptance requires an explicit measured --baseline-results")
    baseline = json.loads(baseline_path.read_text())
    plan = request_plan(options)
    if plan["max_num_seqs"] > 1:
        return run_batch_requests(options, run, baseline, plan)

    def invoke(number, request):
        reference = baseline["rounds"][number]
        tokens = reference["prompt_token_ids"]
        expected = {
            "choices": [{"token_ids": reference["output_token_ids"]}],
            "baseline_source": baseline.get("reference_backend", "same_mode_standalone"),
        }
        actual = post(proxy + "/v1/completions", completion_body(request, tokens))
        (run / f"round-{number}.json").write_text(
            json.dumps({"request": request, "baseline": expected, "online_pd": actual}, indent=2) + "\n"
        )
        old, new = reference["output_token_ids"], actual["choices"][0]["token_ids"]
        if len(new) != request["output_tokens"] or len(old) != request["output_tokens"] or old != new:
            raise RuntimeError(f"Online P/D differs from its same-mode reference; see round-{number}.json")
        record = {
            "round": number,
            "request_id": request["request_id"],
            "group": request["group"],
            "prompt_tokens": len(tokens),
            "output_tokens": len(new),
            "tokens_match": True,
            "first_difference": None,
        }
        if getattr(options, "require_mtp_acceptance", False) or getattr(options, "tensor_parallel_size", 1) > 1:
            record.update(response_id=actual.get("id"), choice_index=actual["choices"][0].get("index"))
        return record

    rounds, evidence = run_ordered_requests(
        plan, invoke, lambda: metric_gauges(f"http://127.0.0.1:{options.decode_port}/metrics")
    )
    validate_queue_evidence(plan, evidence)
    (run / "queue-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return rounds


def resources_idle(role, record):
    fields = (
        ("active_requests", "owned_blocks")
        if role == "decode"
        else ("active_requests", "sessions", "progress_entries", "cancelled_requests")
    )
    return all(record.get(field) == 0 for field in fields)


def wait_for_clean_audits(run, timeout=30, *, topology=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            records = {
                role: [json.loads(path.read_text()) for path in (run / role).glob("worker-dp*.json")]
                for role in ("prefill", "decode")
            }
            ranks_complete = True
            if topology is not None:
                try:
                    for role, entries in records.items():
                        validate_worker_ranks(entries, topology, role)
                except RuntimeError:
                    ranks_complete = False
            if ranks_complete and all(
                entries and all(resources_idle(role, record) for record in entries) for role, entries in records.items()
            ):
                return
        except (FileNotFoundError, json.JSONDecodeError):
            pass  # The worker may be replacing its audit at this boundary.
        time.sleep(0.05)
    raise TimeoutError("Online workers did not release request ownership, sessions and progress after HTTP completion")


def validate_audits(run, rounds, *, topology=None, indexer_dtype="int8"):
    audits = {}
    hashes_by_role = {}
    for role in ("prefill", "decode"):
        records = [json.loads(path.read_text()) for path in (run / role).glob("worker-dp*.json")]
        if not records or any(record["memfabric_modules"] for record in records):
            raise RuntimeError(f"Missing {role} audit or MemFabric was loaded")
        if topology is not None:
            validate_worker_ranks(records, topology, role)
        tp_enabled = topology is not None and topology["tensor_parallel_size"] > 1
        if tp_enabled and role == "decode":
            validate_shared_store_identity(records, topology)
        if any(record.get("failed", 0) for record in records):
            raise RuntimeError(f"{role} reported an online P/D failure")
        if any(not resources_idle(role, record) for record in records):
            raise RuntimeError(f"{role} retained active requests or allocation resources")
        if sum(record.get("complete", 0) for record in records) < rounds or not sum(
            record.get("bytes", 0) for record in records
        ):
            raise RuntimeError(f"{role} did not complete real online payload transfers")
        hashes = {}
        for record in records:
            if tp_enabled and (record.get("complete", 0) < rounds or record.get("bytes", 0) <= 0):
                raise RuntimeError(f"Every {role} TP rank must finish its actual component transfers")
            if "completed_component_hashes" in record:
                completed = record["completed_component_hashes"]
            elif "receipts" in record:
                completed = {
                    key: digest
                    for receipt in record["receipts"].values()
                    if receipt.get("status") == "complete"
                    for key, digest in receipt.get("component_hashes", {}).items()
                }
            else:
                completed = record.get("component_hashes", {})
            if tp_enabled:
                components = {key.rsplit("/", 1)[-1] for key in completed}
                required = {"indexer"} if indexer_dtype in ("bf16", "bfloat16") else {"indexer", "scale"}
                if not required.issubset(components):
                    raise RuntimeError(f"Every {role} TP rank requires its own indexer and required scale hashes")
                if record["tensor_parallel_rank"] == 0:
                    if "k" not in components:
                        raise RuntimeError(f"{role} TP owner requires the shared main KV hash")
                elif components & {"k", "v"}:
                    raise RuntimeError(f"{role} non-owner must not claim shared main KV transfers")
                if role == "decode" and record.get("kvio_get_stats", {}).get("get_descriptors", 0) <= 0:
                    raise RuntimeError("Every Decode TP rank must submit its own sparse GET descriptors")
            for key, digest in completed.items():
                if tp_enabled:
                    key = f"dp{record['data_parallel_rank']}/tp{record['tensor_parallel_rank']}/{key}"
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
    validate_put_evidence(audits, topology=topology)
    return audits


def validate_put_evidence(audits, *, topology=None):
    """Require the descriptor PUT path; legacy direct-copy totals cannot qualify."""
    totals = {name: 0 for name in ("put_calls", "put_descriptors", "put_bytes")}
    for record in audits["decode"]:
        stats = record.get("kvio_get_stats", {})
        if topology is not None and topology["tensor_parallel_size"] > 1:
            values = [stats.get(name) for name in totals]
            if any(type(value) is not int for value in values):
                raise RuntimeError("Every TP rank must report its actual PUT counters")
            owner = record["tensor_parallel_rank"] == 0
            if (owner and any(value <= 0 for value in values)) or (not owner and any(value != 0 for value in values)):
                raise RuntimeError("Shared main PUT must be positive only on the TP owner")
        for name in totals:
            totals[name] += stats.get(name, 0)
        for legacy, current in (("urma_writeback_planes", "put_descriptors"), ("urma_writeback_bytes", "put_bytes")):
            if legacy in stats and stats[legacy] != stats.get(current):
                raise RuntimeError("Legacy writeback totals disagree with descriptor PUT counters")
    if any(value <= 0 for value in totals.values()):
        raise RuntimeError("Decode did not commit actual PUT descriptors and bytes")
    return {
        **totals,
        "scope": "actual descriptor PUT submissions; legacy writeback aliases are not independent evidence",
    }


def validate_native_replay(run, decode_eager):
    """Require actual native replay evidence for every FULL acceptance run."""
    if decode_eager:
        return False
    log = run / "decode.log"
    observed = log.is_file() and "Replaying aclgraph" in log.read_text(errors="replace")
    if not observed:
        raise RuntimeError("FULL acceptance requires actual 'Replaying aclgraph' evidence in decode.log")
    return True


def validate_prefetch_evidence(options, audits, *, run=None, rounds=None):
    """Require actual device descriptor work from each selected prefetch.

    Counters are updated by Gather during eager execution and graph replay.
    Device cases cover prediction reuse and fallback; flags or zero-descriptor
    warmup calls are insufficient evidence of an active transfer pipeline.
    """
    enabled = {
        "hidden_state": getattr(options, "hidden_state_prefetch", False),
        "indexshare": getattr(options, "indexshare_prefetch", False),
    }
    counts = {
        f"{purpose}_{field}": sum(
            record.get("kvio_get_stats", {}).get(f"{purpose}_{field}", 0) for record in audits["decode"]
        )
        for purpose in ("demand", "hidden_state", "indexshare")
        for field in ("gather_calls", "get_descriptors")
    }
    for purpose, active in enabled.items():
        if active and (counts[f"{purpose}_gather_calls"] <= 0 or counts[f"{purpose}_get_descriptors"] <= 0):
            raise RuntimeError(f"Enabled {purpose} prefetch has no actual device descriptor evidence")
        if not active and counts[f"{purpose}_get_descriptors"]:
            raise RuntimeError(f"Disabled {purpose} prefetch unexpectedly submitted descriptors")
    if any(enabled.values()) and counts["demand_get_descriptors"] <= 0:
        raise RuntimeError("Prefetch acceptance requires actual demand Gather/fallback descriptor evidence")
    rank_evidence = None
    if getattr(options, "tensor_parallel_size", 1) > 1 and any(enabled.values()):
        if run is None or rounds is None:
            raise RuntimeError("TP prefetch acceptance requires exact formal request and replay evidence")
        if getattr(options, "max_num_seqs", 1) > 1:
            rank_evidence = collect_batch_prefetch_execution(
                options, audits, parallel_topology(options), run, rounds, request_plan(options)
            )
        else:
            rank_evidence = collect_prefetch_execution(options, audits, parallel_topology(options), run, rounds)
    return {
        "enabled": enabled,
        "prefetch_top_k": getattr(options, "prefetch_top_k", 2048),
        "rank_evidence": rank_evidence,
        "device_counters": counts,
        "scope": "actual descriptor submissions; device tests and exact model tokens check prediction reuse/fallback",
    }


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
    parser.add_argument("--tensor-parallel-size", type=int, choices=SUPPORTED_TENSOR_PARALLEL_SIZES, default=1)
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
    parser.add_argument(
        "--require-mtp-acceptance",
        action="store_true",
        help="Require real positive formal draft acceptance and metrics",
    )
    parser.add_argument("--decode-eager", action="store_true")
    parser.add_argument(
        "--compilation-mode",
        type=int,
        choices=(0, 3),
        default=3,
        help="Decoder compilation: 0 uses native ACLGraph only; 3 enables vLLM compilation (default)",
    )
    parser.add_argument("--memory-utilization", type=float, default=0.85)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--hidden-state-prefetch", action="store_true", help="Predict and prefetch the next leader KV")
    parser.add_argument("--indexshare-prefetch", action="store_true", help="Prefetch IndexShare follower KV")
    parser.add_argument("--prefetch-top-k", type=int, default=2048)
    parser.add_argument(
        "--request-scenarios", type=Path, help="Ordered explicit request lengths/tokens and client queue groups"
    )
    parser.add_argument(
        "--batch-admission-barrier",
        action="store_true",
        help="Acceptance only: hold true KV-ready children until each complete local HTTP batch is ready",
    )
    parser.add_argument("--max-num-seqs", type=int, choices=(1, 2, 4), default=1, help="Local device sequence capacity")
    parser.add_argument(
        "--cancel-probe",
        action="store_true",
        help="After formal requests, cancel an in-flight HTTP load and verify recovery",
    )
    parser.add_argument("--prepare-only", action="store_true")
    for field in ("endpoint", "library", "kernel"):
        parser.add_argument("--kvio-urma-" + field, default="")
    parser.add_argument(
        "--kvio-urma-device",
        default="",
        help="URMA device for the NPU side of the fabric (empty keeps the config default)",
    )
    options = parser.parse_args()
    if not options.prepare_only and not all(
        (options.kvio_urma_endpoint, options.kvio_urma_library, options.kvio_urma_kernel)
    ):
        parser.error("Native KVIO requires --kvio-urma-endpoint, --kvio-urma-library and --kvio-urma-kernel")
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
        mtp_before = (
            fetch_mtp_metrics(options.decode_port, run / "mtp-metrics-before.prom")
            if options.require_mtp_acceptance
            else None
        )
        rounds = run_requests(options, run)
        tp_execution = (
            collect_tp_execution_evidence(run, config["parallel_topology"], rounds)
            if config["parallel_topology"]["tensor_parallel_size"] > 1
            else None
        )
        tp_native_replay = (
            collect_tp_native_replay_evidence(run, config["parallel_topology"], rounds)
            if config["parallel_topology"]["tensor_parallel_size"] > 1 and not options.decode_eager
            else None
        )
        mtp_acceptance = (
            finish_mtp_acceptance(options, run, rounds, mtp_before, topology=config["parallel_topology"])
            if options.require_mtp_acceptance
            else None
        )
        cancel_probe = run_cancel_probe(options, run, send=post) if options.cancel_probe else None
        wait_for_clean_audits(run, topology=config["parallel_topology"])
        audits = validate_audits(run, config["rounds"], topology=config["parallel_topology"])
        prefetch = validate_prefetch_evidence(options, audits, run=run, rounds=rounds)
        replay_observed = validate_native_replay(run, options.decode_eager)
        result = {
            "status": "passed",
            "scope": "real model with native URMA cold KV and bounded TCP P/D ingress",
            "acceptance_batch_admission": config["acceptance_batch_admission"],
            "batch_admission_evidence": collect_batch_admission(
                options, run, rounds, topology=config["parallel_topology"], plan=request_plan(options)
            ),
            "full_78_layer_model": config["full_78_layer_model"],
            "rounds": rounds,
            "worker_audits": audits,
            "native_replay_observed": replay_observed,
            "compilation_mode": config["compilation_mode"],
            "baseline_source": config["baseline_source"],
            "baseline_sha256": config["baseline_sha256"],
            "request_scenarios": config["request_scenarios"],
            "request_scenarios_sha256": config["request_scenarios_sha256"],
            "queue_evidence": json.loads((run / "queue-evidence.json").read_text()),
            "device_batch_evidence": (
                json.loads((run / "device-batch-evidence.json").read_text())
                if config["request_scenarios"]["max_num_seqs"] > 1
                else []
            ),
            "cancel_probe": cancel_probe,
            "prefetch_flags": config["prefetch_flags"],
            "prefetch_evidence": prefetch,
            "put_evidence": validate_put_evidence(audits, topology=config["parallel_topology"]),
            "mtp_acceptance_evidence": mtp_acceptance,
            "require_mtp_acceptance": config["require_mtp_acceptance"],
            "parallel_topology": config["parallel_topology"],
            "tp_execution_evidence": tp_execution,
            "tp_native_replay_evidence": tp_native_replay,
            "shared_store_evidence": (
                validate_shared_store_identity(audits["decode"], config["parallel_topology"])
                if config["parallel_topology"]["tensor_parallel_size"] > 1
                else None
            ),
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
