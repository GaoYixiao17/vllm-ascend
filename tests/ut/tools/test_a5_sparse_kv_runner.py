# SPDX-License-Identifier: Apache-2.0
"""A5 runner CLI and generated worker configuration regressions."""

import importlib.util
import json
import runpy
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

RUNNER = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload/a5/runner"


def load(name, monkeypatch):
    monkeypatch.syspath_prepend(str(RUNNER))
    spec = importlib.util.spec_from_file_location(f"a5_test_{name}", RUNNER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("dp_size", [None, 1, 2, 8])
def test_client_routes_and_counts_every_rank(tmp_path, monkeypatch, dp_size):
    client = load("client", monkeypatch)
    ranks = 8 if dp_size is None else dp_size
    (tmp_path / "request.json").write_text("{}")
    args = [
        "client",
        "--port",
        "8440",
        "--input",
        str(tmp_path),
        "--output-root",
        str(tmp_path),
        "--local-bs",
        "1",
        "--run",
        "bs1-r0",
    ]
    if dp_size is not None:
        args += ["--dp-size", str(dp_size)]
    monkeypatch.setattr(sys, "argv", args)
    metrics_read = threading.Event()
    routed = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            metrics_read.set()
            return "\n".join(f'vllm:num_requests_running{{engine="{r}"}} 1' for r in range(ranks)).encode()

    def open_request(request, **kwargs):
        if request.data is not None:
            routed.append(int(request.get_header("X-data-parallel-rank")))
        return Response()

    def stream(response, folder, index):
        assert metrics_read.wait(5)
        chunks = [{"received": float(i), "chunk": {"choices": [{"token_ids": [1]}]}} for i in range(512)]
        (folder / f"item_{index:03d}.chunks.jsonl").write_text("\n".join(json.dumps(c) for c in chunks))
        return {"usage": {"prompt_tokens": 65536, "completion_tokens": 512}, "choices": [{"token_ids": [1] * 512}]}

    monkeypatch.setattr(client.urllib.request, "urlopen", open_request)
    monkeypatch.setattr(client, "read_stream", stream)
    client.main()
    summary = json.loads((tmp_path / "bs1-r0/summary.json").read_text())
    assert sorted(routed) == list(range(ranks))
    assert summary["completed"] == summary["global_bs"] == summary["dp_size"] == ranks
    assert summary["every_dp_reached_local_bs"]


@pytest.mark.parametrize("dp_size", [None, 1, 2, 8])
@pytest.mark.parametrize("failure", [None, "missing", "wrong-rank", "tokens"])
def test_repeatability_rank_coverage(tmp_path, monkeypatch, dp_size, failure):
    checker = load("check_repeatability", monkeypatch)
    ranks = 8 if dp_size is None else dp_size
    for round_id in range(1, 4):
        for rank in range(ranks):
            if failure == "missing" and rank == ranks - 1:
                continue
            folder = tmp_path / f"bs1-r{round_id}" / f"item{rank:04d}"
            folder.mkdir(parents=True)
            row = {
                "rank": rank + 1 if failure == "wrong-rank" else rank,
                "response": {"choices": [{"token_ids": [rank, round_id if failure == "tokens" else 7]}]},
            }
            (folder / "result.json").write_text(json.dumps(row))
    args = ["check_repeatability", str(tmp_path)]
    if dp_size is not None:
        args += ["--dp-size", str(dp_size)]
    monkeypatch.setattr(sys, "argv", args)
    if failure:
        with pytest.raises(SystemExit if failure == "tokens" else AssertionError):
            checker.main()
    else:
        checker.main()
        assert json.loads((tmp_path / "repeatability.json").read_text())["all_rounds_match"]


@pytest.mark.parametrize("script", ["client", "check_repeatability", "run_decode"])
@pytest.mark.parametrize("dp_size", [0, -1])
def test_reject_nonpositive_dp_size(tmp_path, monkeypatch, script, dp_size):
    module = load(script, monkeypatch)
    args = [script, "--dp-size", str(dp_size)]
    if script == "client":
        args += [
            "--port",
            "8440",
            "--input",
            str(tmp_path),
            "--output-root",
            str(tmp_path),
            "--local-bs",
            "1",
            "--run",
            "run",
        ]
    elif script == "run_decode":
        args += ["--input", str(tmp_path), "--output", str(tmp_path / "out"), "--cache-mode", "offload"]
    else:
        args += [str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2


@pytest.mark.parametrize("backend", ["memfabric", "kvio"])
def test_prepare_and_bootstrap_select_same_backend(tmp_path, monkeypatch, backend):
    runner = load("run_decode", monkeypatch)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"num_hidden_layers": 6}')
    resource = tmp_path / "resource"
    resource.touch()
    options = SimpleNamespace(
        model=model,
        main_layers=6,
        output=tmp_path / "out",
        input=tmp_path,
        snapshot=tmp_path,
        binding_dir=None,
        env=None,
        port=8440,
        local_bs=1,
        num_gpu_blocks=None,
        memory_utilization=0.8,
        cache_mode="offload",
        transfer_backend=backend,
        dp_size=2,
        kvio_config=json.dumps(
            {key: str(resource) for key in ("kvio_urma_endpoint", "kvio_urma_library", "kvio_urma_kernel")}
        ),
    )
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **kw: "head" if kw.get("text") else b"")
    run, config = runner.prepare(options)
    paths = ModuleType("benchmark_paths")
    paths.__dict__.update(runpy.run_path(str(run / "bootstrap/benchmark_paths.py")))
    assert config["transfer_backend"] == paths.TRANSFER_BACKEND == backend
    assert config["args"][config["args"].index("--data-parallel-size") + 1] == "2"
    monkeypatch.setitem(sys.modules, "benchmark_paths", paths)
    for name in ("graph_audit", "head_weight_compare", "staged_kv_restore", "a5_offload_compat"):
        module = ModuleType(name)
        module.install, module.patch = Mock(), Mock()
        monkeypatch.setitem(sys.modules, name, module)
    package = ModuleType("vllm_ascend")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    runpy.run_path(str(run / "bootstrap/sitecustomize.py"))
    for name in ("graph_audit", "head_weight_compare"):
        assert sys.modules[name].install.call_count == (1 if backend == "memfabric" else 0)
