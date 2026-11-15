# SPDX-License-Identifier: Apache-2.0
"""Native model launches must contain real endpoint/artifact configuration."""

import contextlib
import importlib.util
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("metadata", [None, {"layers": 78, "draft_layers": 1}, {"layers": 10, "draft_layers": 0}])
def test_native_controller_rejects_unsupported_model_before_launch(monkeypatch, tmp_path, metadata):
    scripts = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("native_glm_controller", scripts / "run_native_glm_mtp.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    model = tmp_path / "model"
    model.mkdir()
    if metadata is not None:
        (model / "derivation.json").write_text(json.dumps(metadata))
    args = SimpleNamespace(model=model, output=tmp_path / "run")
    monkeypatch.setattr(runner, "prepare", lambda *args: pytest.fail("Unsupported model must not be prepared"))
    with pytest.raises(ValueError, match="Full-model validation requires --full-model"):
        runner.main(args)
    assert not args.output.exists()


@pytest.mark.parametrize("layers", [10, 78])
def test_full_model_controller_requires_actual_layers_and_shared_external_prefill(monkeypatch, tmp_path, layers):
    scripts = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("native_glm_controller", scripts / "run_native_glm_mtp.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(dict(num_hidden_layers=layers, num_nextn_predict_layers=1)))
    args = SimpleNamespace(
        model=model,
        full_model=True,
        tensor_parallel_size=8,
        external_prefill_audit_dir=tmp_path,
        prefill_host="192.0.2.10",
        hbm_reference=False,
        compare_manager=None,
    )
    if layers == 78:
        runner.validate_model_scope(args)
    else:
        with pytest.raises(ValueError, match="actual 78-layer"):
            runner.validate_model_scope(args)
    args.external_prefill_audit_dir = None
    with pytest.raises(ValueError, match="external Prefill with TP8"):
        runner.validate_model_scope(args)
    if layers == 78:
        args.external_prefill_audit_url = "http://192.0.2.10:8999"
        runner.validate_model_scope(args)
        args.external_prefill_audit_dir = tmp_path
        with pytest.raises(ValueError, match="mutually exclusive"):
            runner.validate_model_scope(args)


def test_external_prefill_audit_must_be_available_and_complete(monkeypatch, tmp_path):
    scripts = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("native_glm_controller", scripts / "run_native_glm_mtp.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    source = tmp_path / "shared"
    source.mkdir()
    run = tmp_path / "run"
    (run / "prefill").mkdir(parents=True)
    args = SimpleNamespace(external_prefill_audit_dir=source, tensor_parallel_size=1, rounds=2)
    with pytest.raises(RuntimeError, match="audit pending"):
        runner.collect_external_prefill_audits(args, run)
    path = source / "worker-dp0.json"
    path.write_text(json.dumps(dict(complete=1)))
    with pytest.raises(RuntimeError, match="not complete and idle"):
        runner.collect_external_prefill_audits(args, run)
    path.write_text(
        json.dumps(dict(complete=2, active_requests=0, sessions=0, progress_entries=0, cancelled_requests=0))
    )
    runner.collect_external_prefill_audits(args, run)
    assert json.loads((run / "prefill" / path.name).read_text())["complete"] == 2


@pytest.mark.parametrize(
    "url", ["file:///tmp", "http://host/../", "http://user:pass@host", "http://host?q=x", "http://host#x"]
)
def test_external_prefill_audit_url_requires_an_origin(monkeypatch, url):
    scripts = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("native_glm_controller", scripts / "run_native_glm_mtp.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    with pytest.raises(ValueError, match="HTTP.S. origin"):
        runner.validate_model_scope(SimpleNamespace(external_prefill_audit_url=url))


@pytest.mark.parametrize("outcome", ["success", "http_error", "hash_mismatch"])
def test_external_prefill_http_audits_require_all_matching_ranks(monkeypatch, tmp_path, outcome):
    scripts = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("native_glm_controller", scripts / "run_native_glm_mtp.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    run = tmp_path / "run"
    (run / "prefill").mkdir(parents=True)
    (run / "decode").mkdir()
    args = SimpleNamespace(
        external_prefill_audit_url="http://192.0.2.10:8999",
        tensor_parallel_size=8,
        rounds=2,
    )
    urls = []

    def fetch(url, timeout):
        assert timeout == 5
        rank = len(urls)
        assert url == f"http://192.0.2.10:8999/worker-dp0-tp{rank}.json"
        urls.append(url)
        if outcome == "http_error" and rank == 7:
            raise OSError("Unavailable audit")
        record = dict(
            complete=2,
            active_requests=0,
            sessions=0,
            progress_entries=0,
            cancelled_requests=0,
            tensor_parallel_rank=rank,
            tensor_parallel_size=8,
            completed_component_hashes={"current-request/generation/0/indexer": "verified-hash"},
        )
        destination = dict(record)
        if outcome == "hash_mismatch" and rank == 7:
            destination["completed_component_hashes"] = {"old-request/generation/0/indexer": "verified-hash"}
        (run / "decode" / f"worker-dp0-tp{rank}.json").write_text(json.dumps(destination))
        return contextlib.nullcontext(
            SimpleNamespace(
                geturl=lambda: url,
                read=lambda maximum: json.dumps(record).encode(),
            )
        )

    monkeypatch.setattr(runner.urllib.request, "urlopen", fetch)
    if outcome == "success":
        runner.collect_external_prefill_audits(args, run)
        assert len(list((run / "prefill").glob("worker-*.json"))) == 8
        assert not list((run / "prefill").glob("*.tmp"))
    else:
        with pytest.raises(RuntimeError, match="pending"):
            runner.collect_external_prefill_audits(args, run)
        assert not list((run / "prefill").glob("worker-*.json"))
    assert len(urls) == 8


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("decode_eager", [False, True])
def test_native_controller_prepares_only_real_urma(monkeypatch, tmp_path, tp, fused, decode_eager):
    scripts = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("native_glm_controller", scripts / "run_native_glm_mtp.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runtime = tmp_path / "set_env.sh"
    runtime.write_text("#!/bin/sh\n")
    original_options = runner.options

    def options(arguments, output):
        result = original_options(arguments, output)
        result.env = runtime
        return result

    monkeypatch.setattr(runner, "options", options)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            dict(
                architectures=["GlmMoeDsaForCausalLM"],
                num_hidden_layers=10,
                num_nextn_predict_layers=1,
                index_topk=2048,
            )
        )
    )
    args = SimpleNamespace(
        model=model,
        output=tmp_path / "run",
        endpoint=tmp_path / "endpoint.yaml",
        library=tmp_path / "libkvio_urma.so",
        kernel=tmp_path / "kernel.o",
        prefill_device=",".join(map(str, range(tp))),
        decode_device=",".join(map(str, range(tp) if tp == 8 else range(tp, 2 * tp))),
        tensor_parallel_size=tp,
        fused_gather=fused,
        decode_eager=decode_eager,
        prefill_host="192.0.2.10" if tp == 8 else "127.0.0.1",
        urma_devices="{}",
        port_base=8946,
        hccl_base=59100,
        prompt_tokens=2303,
        output_tokens=12,
        rounds=2,
        external_prefill_audit_dir=tmp_path / "shared-prefill-audits" if tp == 8 else None,
    )
    _, run, config = runner.prepare(args, "native")
    for role in ["prefill", "decode"]:
        lines = (run / f"launch-{role}.sh").read_text().splitlines()
        command = shlex.split(next(s for s in lines if s.startswith("exec ")))[1:]
        transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
        assert transfer["kv_connector_extra_config"]["transfer_backend"] == "kvio"
        assert "kvio_mock" not in transfer["kv_connector_extra_config"]
        if role == "decode":
            assert ("--enforce-eager" in command) is decode_eager
            graph = json.loads(command[command.index("--compilation-config") + 1])
            assert graph["cudagraph_mode"] == ("NONE" if decode_eager else "FULL_DECODE_ONLY")
            assert graph["cudagraph_capture_sizes"] == ([] if decode_eager else [4])
            assert graph["mode"] == 3
            additional = json.loads(command[command.index("--additional-config") + 1])["sparse_kv_offload_config"]
            assert additional["kvio_urma_fused_gather"] is fused
            assert "kvio_mock" not in additional
            assert additional["kvio_urma_endpoint"] == str(args.endpoint)
            assert additional["kvio_urma_library"] == str(args.library)
            assert additional["kvio_urma_kernel"] == str(args.kernel)
    assert config["transport"] == "native_URMA"
    if tp == 8:
        assert config["external_prefill"] is True
        bootstrap = (run / "prefill/bootstrap/sitecustomize.py").read_text()
        assert repr(str(args.external_prefill_audit_dir)) in bootstrap
        assert repr(str(run / "prefill")) not in bootstrap
