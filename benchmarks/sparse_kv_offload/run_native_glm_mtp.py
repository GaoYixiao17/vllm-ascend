#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real GLM MTP3 online P/D validation with native URMA remote Host KV.

Only process groups created here are stopped. No synthetic KV or model output
replaces actual prefill, draft proposals, verification or sampling.

The default model is the ten-layer derivation. Full 78-layer validation requires
--full-model, TP8, a remote --prefill-host and either --external-prefill-audit-dir
or --external-prefill-audit-url.
Deploy the generated launch-prefill.sh and its bootstrap on the Prefill host at
the same absolute paths, with matching model/code/runtime paths. Start and stop
that role externally; this controller owns only its local Decode/proxy groups.
Directory mode requires a shared directory visible on both hosts before launch.
URL mode serves the generated Prefill audit output directory read-only over HTTP.
Missing or unfinished external audits prevent acceptance from being published.
"""

import argparse
import ast
import contextlib
import hashlib
import json
import os
import shlex
import signal
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import run_online_pd as online


def install_legacy_manager(path):
    """Use exact pre-refactor submission methods with the same fixed kernels."""
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import sparse_kv_offload_manager as module

    tree = ast.parse(Path(path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SparseKVOffloadManager")
    names = {
        "gather_kv",
        "gather_kv_async",
        "_submit_kvio_gather",
        "writeback_completed_blocks",
        "_writeback_kvio_tail",
        "_writeback_kvio_tp_tail",
        "_check_kvio_tp_step",
    }
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    # Adapt the historical field name without altering baseline submission logic.
    for method in nodes:
        for node in ast.walk(method):
            if isinstance(node, ast.Attribute) and node.attr == "kvio_backend":
                node.attr = "native_storage"
    namespace = dict(vars(module))
    namespace["_KVIO_TP_GROUP_ERROR"] = -55
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes]
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(path), "exec"), namespace)
    for name in names:
        setattr(module.SparseKVOffloadManager, name, namespace[name])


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


def wait_health(port, path, processes, logs=(), *, host="127.0.0.1"):
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            raise RuntimeError("An experiment server exited; inspect role logs")
        for log in logs:
            if log.exists():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 65536))
                    tail = stream.read().decode(errors="replace")
                if any(
                    marker in tail
                    for marker in ("WorkerProc hit an exception.", "EngineCore encountered a fatal error.")
                ):
                    raise RuntimeError(f"Model worker failed; inspect {log}")
        try:
            with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=2):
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
        tensor_parallel_size=args.tensor_parallel_size,
        prefill_host=args.prefill_host,
        api_host="0.0.0.0" if args.prefill_host != "127.0.0.1" else "127.0.0.1",
        prefill_port=args.port_base,
        decode_port=args.port_base + 1,
        proxy_port=args.port_base + 2,
        prefill_kv_port=45710 + (args.port_base - 8946) * 100,
        decode_kv_port=45810 + (args.port_base - 8946) * 100,
        prefill_worker_port=57710 + (args.port_base - 8946) * 100,
        prefill_dp_port=57810 + (args.port_base - 8946) * 100,
        decode_worker_port=57910 + (args.port_base - 8946) * 100,
        decode_dp_port=58010 + (args.port_base - 8946) * 100,
        prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens,
        max_model_len=4096,
        prefill_batch_tokens=256,
        mtp_tokens=3,
        require_mtp_acceptance=True,
        decode_eager=getattr(args, "decode_eager", False),
        compilation_mode=getattr(args, "compilation_mode", 3),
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
                kvio_urma_fused_gather=getattr(args, "fused_gather", False),
                kvio_urma_devices={int(k): v for k, v in json.loads(args.urma_devices).items()},
            )
        if variant == "hbm_reference" and role == "decode":
            index = command.index("--kv-transfer-config")
            del command[index : index + 2]
            additional["sparse_kv_offload_config"] = {"enabled": False}
            command[command.index("--max-num-batched-tokens") + 1] = "256"
        command[command.index("--additional-config") + 1] = json.dumps(additional)
        script = run / f"launch-{role}.sh"
        hccl_port = args.hccl_base + (0 if role == "prefill" else 200)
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
    if variant == "legacy_manager":
        bootstrap = run / "decode/bootstrap/sitecustomize.py"
        with bootstrap.open("a") as stream:
            stream.write(
                "\nfrom run_native_glm_mtp import install_legacy_manager\n"
                + f"install_legacy_manager({str(args.compare_manager)!r})\n"
            )
    external_audits = getattr(args, "external_prefill_audit_dir", None)
    if external_audits is not None:
        bootstrap = run / "prefill/bootstrap/sitecustomize.py"
        bootstrap.write_text(bootstrap.read_text().replace(repr(str(run / "prefill")), repr(str(external_audits))))
    if variant == "hbm_reference":
        opt.prefill_port = opt.proxy_port = opt.decode_port
    config.update(
        manager_variant=variant,
        transport="standalone_HBM" if variant == "hbm_reference" else "native_URMA",
        main_kv_dtype="bfloat16",
        indexer_kv_dtype="bf16",
        actual_mtp=True,
        external_prefill=external_audits is not None or bool(getattr(args, "external_prefill_audit_url", None)),
        external_prefill_audit_dir=str(external_audits) if external_audits is not None else None,
        external_prefill_audit_url=getattr(args, "external_prefill_audit_url", None),
        prefill_audit_output_dir=str(external_audits or (run / "prefill")),
    )
    (run / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return opt, run, config


def fetch(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30) as response:
        return response.read().decode()


def audit(run, rounds, tp=1):
    if tp > 1:
        topology = dict(tensor_parallel_size=tp, prefill_data_parallel_size=1, decode_data_parallel_size=1)
        online.wait_for_clean_audits(run, topology=topology)
        return online.validate_audits(run, rounds, topology=topology, indexer_dtype="bf16")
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
                f"http://{args.prefill_host}:{opt.prefill_port}/tokenize", {"model": "kvio-online", "prompt": text}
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


def load_hbm_golden(args):
    golden = json.loads(args.hbm_golden.read_text())
    config = json.loads((args.hbm_golden.parent / "config.json").read_text())
    command = config["commands"]["decode"]
    additional = json.loads(command[command.index("--additional-config") + 1])
    assert config["manager_variant"] == "hbm_reference" and "--kv-transfer-config" not in command
    assert additional["sparse_kv_offload_config"]["enabled"] is False
    assert config["model_config_sha256"] == hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
    assert config["parallel_topology"]["tensor_parallel_size"] == args.tensor_parallel_size
    assert config["mtp_tokens"] == 3 and config["main_kv_dtype"] == "bfloat16" and config["indexer_kv_dtype"] == "bf16"
    assert len(golden["rounds"]) == args.rounds
    assert all(
        len(row["output_token_ids"]) == args.output_tokens and len(row["prompt_token_ids"]) == args.prompt_tokens
        for row in golden["rounds"]
    )
    return golden


def validate_model_scope(args):
    external = getattr(args, "external_prefill_audit_dir", None)
    audit_url = getattr(args, "external_prefill_audit_url", None)
    if external is not None and audit_url:
        raise ValueError("External Prefill audit directory and URL are mutually exclusive")
    if audit_url:
        parsed = urllib.parse.urlsplit(audit_url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("External Prefill audit URL must be an HTTP(S) origin without credentials or a path")
    if external is not None:
        if not external.is_absolute() or not external.is_dir():
            raise ValueError("External Prefill requires an existing absolute shared audit directory")
    if external is not None or audit_url:
        if args.prefill_host in ("127.0.0.1", "localhost", "0.0.0.0", "::1"):
            raise ValueError("External Prefill requires a remote --prefill-host")
        if args.hbm_reference or args.compare_manager:
            raise ValueError("External Prefill supports only native remote KV validation")
    if getattr(args, "full_model", False):
        if (external is None and not audit_url) or args.tensor_parallel_size != 8:
            raise ValueError("Full-model validation requires external Prefill with TP8 on each host")
        config = json.loads((args.model / "config.json").read_text())
        if config.get("num_hidden_layers") != 78 or config.get("num_nextn_predict_layers") != 1:
            raise ValueError("Full-model validation requires the actual 78-layer GLM checkpoint with one MTP layer")
        return
    model_scope_error = (
        "This tool supports only the reduced 10-layer GLM model with one MTP draft layer "
        "and online P/D validation by default. Full-model validation requires --full-model "
        "with external TP8 Prefill and a shared audit directory or read-only audit URL; "
        "provide the reduced model's derivation.json with layers=10 and draft_layers=1."
    )
    try:
        metadata = json.loads((args.model / "derivation.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError) as error:
        raise ValueError(model_scope_error) from error
    if not isinstance(metadata, dict) or metadata.get("layers") != 10 or metadata.get("draft_layers") != 1:
        raise ValueError(model_scope_error)


def collect_external_prefill_audits(args, run):
    """Snapshot completed external audits before any acceptance result."""
    source = getattr(args, "external_prefill_audit_dir", None)
    audit_url = getattr(args, "external_prefill_audit_url", None)
    if source is None and not audit_url:
        return
    records = []
    for rank in range(args.tensor_parallel_size):
        name = "worker-dp0.json" if args.tensor_parallel_size == 1 else f"worker-dp0-tp{rank}.json"
        path = source / name if source is not None else None
        try:
            if audit_url:
                url = audit_url.rstrip("/") + "/" + name
                with urllib.request.urlopen(url, timeout=5) as response:
                    if response.geturl() != url:
                        raise ValueError("Redirected audit URL is not permitted")
                    payload = response.read(4 * 1024 * 1024 + 1)
                if len(payload) > 4 * 1024 * 1024:
                    raise ValueError("External audit exceeds the size limit")
                record = json.loads(payload)
            else:
                record = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise RuntimeError("External Prefill audit pending; no acceptance result can be published") from error
        if not isinstance(record, dict):
            raise RuntimeError("External Prefill audit is invalid; acceptance remains pending")
        if not online.resources_idle("prefill", record) or record.get("complete", 0) < args.rounds:
            raise RuntimeError("External Prefill audit is not complete and idle; acceptance remains pending")
        if audit_url:
            try:
                destination = json.loads((run / "decode" / name).read_text())
            except (OSError, ValueError) as error:
                raise RuntimeError("Decode audit pending; external Prefill acceptance remains pending") from error
            hashes = record.get("completed_component_hashes")
            if (
                not hashes
                or hashes != destination.get("completed_component_hashes")
                or record.get("tensor_parallel_rank") != rank
                or record.get("tensor_parallel_size") != args.tensor_parallel_size
            ):
                raise RuntimeError("External Prefill request/hash or rank mismatch; acceptance remains pending")
        records.append((name, path, record))
    for name, path, record in records:
        target = run / "prefill" / name
        if path is None or path.resolve() != target.resolve():
            temporary = target.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(record, indent=2) + "\n")
            temporary.replace(target)
    if source is None:
        return
    for path in source.glob("tp-forwards-dp*.jsonl"):
        target = run / "prefill" / path.name
        if path.resolve() != target.resolve():
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            target.write_text("".join(json.dumps(row) + "\n" for row in rows))


def main(args):
    validate_model_scope(args)
    args.output.mkdir(parents=True, exist_ok=False)
    outputs = {}
    golden = load_hbm_golden(args) if args.hbm_golden else None
    prompt_ids = golden["rounds"][0]["prompt_token_ids"] if golden else None
    if args.compare_manager and args.hbm_reference:
        raise ValueError("Manager performance and HBM reference are separate comparisons")
    variants = (
        ("legacy_manager", "storage_backend")
        if args.compare_manager
        else (("hbm_reference", "native") if args.hbm_reference else ("native",))
    )
    for variant in variants:
        opt, run, config = prepare(args, variant)
        processes = []
        try:
            roles = (
                ("decode",)
                if variant == "hbm_reference"
                else (
                    ("decode", "proxy")
                    if getattr(args, "external_prefill_audit_dir", None)
                    or getattr(args, "external_prefill_audit_url", None)
                    else ("prefill", "decode", "proxy")
                )
            )
            for role in roles:
                processes.append(start(run / f"launch-{role}.sh", run / f"{role}.log"))
            health = (
                ((opt.decode_port, "/health"),)
                if variant == "hbm_reference"
                else ((opt.prefill_port, "/health"), (opt.decode_port, "/health"), (opt.proxy_port, "/healthcheck"))
            )
            for port, path in health:
                host = args.prefill_host if port == opt.prefill_port and variant != "hbm_reference" else "127.0.0.1"
                wait_health(port, path, processes, [run / f"{role}.log" for role in roles], host=host)
            print(json.dumps(dict(event="model_servers_ready", variant=variant)), flush=True)
            rounds, prompt_ids = requests(args, opt, run, prompt_ids)
            native_graph_replay = online.validate_native_replay(run, opt.decode_eager)
            collect_external_prefill_audits(args, run)
            evidence = (
                {"scope": "standalone_HBM"}
                if variant == "hbm_reference"
                else audit(run, args.rounds, args.tensor_parallel_size)
            )
            sampling = [
                json.loads(line)
                for line in (
                    run
                    / (
                        "decode/mtp-sampling-dp0.jsonl"
                        if args.tensor_parallel_size == 1
                        else "decode/mtp-sampling-dp0-tp0.jsonl"
                    )
                )
                .read_text()
                .splitlines()
            ]
            formal = {f"{r['response_id']}-0" for r in rounds}
            sampling = [row for row in sampling if row["external_request_id"] in formal]
            drafted = sum(row["scheduled_draft_count"] for row in sampling)
            accepted = sum(row["accepted_draft_tokens"] for row in sampling)
            assert drafted > 0, "MTP was configured but no actual draft proposals were observed"
            if getattr(args, "full_model", False):
                fields = ("external_request_id", "scheduled_draft_ids", "sampled_token_ids", "accepted_draft_tokens")
                canonical = [[row.get(field) for field in fields] for row in sampling]
                for rank in range(args.tensor_parallel_size):
                    rows = [
                        json.loads(line)
                        for line in (run / f"decode/mtp-sampling-dp0-tp{rank}.jsonl").read_text().splitlines()
                    ]
                    rows = [row for row in rows if row["external_request_id"] in formal]
                    if (
                        not rows
                        or any(row.get("tensor_parallel_rank") != rank for row in rows)
                        or sum(row["scheduled_draft_count"] for row in rows) <= 0
                        or [[row.get(field) for field in fields] for row in rows] != canonical
                    ):
                        raise RuntimeError(f"Full-model MTP sampling disagrees or is missing on TP rank {rank}")
            outputs[variant] = dict(
                rounds=rounds,
                audits=evidence,
                formal_sampling=sampling,
                drafted_tokens=drafted,
                accepted_draft_tokens=accepted,
                native_graph_replay=native_graph_replay,
            )
            (run / "result.json").write_text(json.dumps(outputs[variant], indent=2) + "\n")
        finally:
            for process in reversed(processes):
                stop(process)
    hbm_parity = None
    if args.hbm_reference or golden:
        hbm = (outputs["hbm_reference"] if args.hbm_reference else golden)["rounds"]
        remote = outputs["native"]["rounds"]
        hbm_parity = all(a["output_token_ids"] == b["output_token_ids"] for a, b in zip(hbm, remote))
        assert len(hbm) == len(remote) and hbm_parity, "Native remote KV differs from standalone HBM tokens"
    comparison = None
    if args.compare_manager:
        old, new = (outputs[name]["rounds"] for name in variants)
        assert len(old) == len(new) and len(old) >= 3
        assert all(a["output_token_ids"] == b["output_token_ids"] for a, b in zip(old, new)), (
            "Model token parity failed"
        )
        # Exclude the first request's compilation and cold caches in each variant.
        old_time = statistics.median(row["wall_seconds"] for row in old[1:])
        new_time = statistics.median(row["wall_seconds"] for row in new[1:])
        comparison = dict(
            token_parity=True,
            scope="warm_P_D_request_wall_time",
            legacy_median_seconds=old_time,
            pool_median_seconds=new_time,
            ratio=new_time / old_time,
            threshold=1.05,
        )
        (args.output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        assert new_time <= old_time * 1.05, ("Reduced model performance gate failed", comparison)
    (args.output / "summary.json").write_text(
        json.dumps(
            dict(
                status="PASS",
                scope=f"{78 if getattr(args, 'full_model', False) else 10}_layer_GLM_W4A8_actual_MTP3_decode",
                token_parity=True if comparison else hbm_parity,
                comparison=comparison,
                full_model=getattr(args, "full_model", False),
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
    parser.add_argument("--port-base", type=int, default=8946)
    parser.add_argument("--hccl-base", type=int, default=59100)
    parser.add_argument("--tensor-parallel-size", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--prefill-host", default="127.0.0.1")
    parser.add_argument(
        "--full-model", action="store_true", help="Validate the actual 78-layer model using two TP8 hosts"
    )
    parser.add_argument(
        "--external-prefill-audit-url",
        help="Read-only HTTP(S) origin serving this run's Prefill worker audits; mutually exclusive with audit-dir",
    )
    parser.add_argument(
        "--external-prefill-audit-dir",
        type=Path,
        help="Existing absolute audit directory shared with external Prefill; the generated launch writes here",
    )
    parser.add_argument("--urma-devices", default="{}")
    parser.add_argument("--hbm-golden", type=Path)
    parser.add_argument("--hbm-reference", action="store_true")
    parser.add_argument("--decode-eager", action="store_true", help="Use the same Decode path without graph capture")
    parser.add_argument("--compilation-mode", type=int, choices=(0, 1, 2, 3), default=3)
    parser.add_argument("--fused-gather", action="store_true", help="Use experimental two-launch URMA Gather")
    parser.add_argument("--compare-manager", type=Path)
    parser.add_argument("--prefill-device", default="0")
    parser.add_argument("--decode-device", default="1")
    parser.add_argument("--output-tokens", type=int, default=12)
    parser.add_argument("--prompt-tokens", type=int, default=2303)
    parser.add_argument("--rounds", type=int, default=2)
    arguments = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda number, frame: sys.exit(128 + number))
    main(arguments)
