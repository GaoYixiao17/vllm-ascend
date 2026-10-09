# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import hashlib
import importlib.util
import json
import runpy
import shlex
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "benchmarks" / "sparse_kv_offload"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def controller():
    return load_script("run_decode")


@pytest.fixture
def options(tmp_path):
    model = tmp_path / "model ' with space"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"num_hidden_layers": 78}))
    return SimpleNamespace(
        model=model,
        output=tmp_path / "output ' with space",
        input=tmp_path / "input",
        snapshot=tmp_path / "snapshot",
        binding_dir=None,
        env=None,
        port=8440,
        local_bs=10,
        num_gpu_blocks=None,
        memory_utilization=0.95,
    )


@pytest.mark.parametrize("bs", [1, 2, 3, 4, 8, 10, 12])
def test_arguments(controller, options, bs):
    options.local_bs = bs
    args, blocks = controller.build_arguments(options)
    assert blocks == 517 * bs + 8
    assert args[args.index("--max-num-seqs") + 1] == str(bs)
    assert args[args.index("--max-num-batched-tokens") + 1] == str(4 * bs)
    graph = json.loads(args[args.index("--compilation-config") + 1])
    assert graph["cudagraph_capture_sizes"] == [4 * bs]
    assert graph["cudagraph_mode"] == "FULL_DECODE_ONLY"
    offload = json.loads(args[args.index("--additional-config") + 1])["sparse_kv_offload_config"]
    assert offload["lookup_backend"] == "turbo_lookup"
    assert not offload["keep_device_kv_cache"]
    options.num_gpu_blocks = 6000
    assert controller.build_arguments(options)[1] == 6000


def test_prepare(controller, options, monkeypatch):
    options.env = options.model / "runtime-env.sh"
    options.env.write_text("# external environment\n")
    options.binding_dir = options.model / "binding"
    options.binding_dir.mkdir()
    (options.binding_dir / "extension.so").write_bytes(b"test extension")
    monkeypatch.setattr(
        controller.subprocess,
        "check_output",
        lambda args, **kwargs: "test-head\n" if kwargs.get("text") else b"test-head\n",
    )
    run, config = controller.prepare(options)
    assert config["capacity"] == 10
    assert config["num_gpu_blocks"] == 5178
    paths = runpy.run_path(str(run / "bootstrap/benchmark_paths.py"))
    assert paths["RUN"] == run
    assert paths["INPUT"] == options.input.resolve()
    assert paths["SNAPSHOT"] == options.snapshot.resolve()
    assert paths["BINDING_DIR"] == options.binding_dir.resolve()
    launch = (run / "launch.sh").read_text().splitlines()
    assert shlex.split(next(line for line in launch if line.startswith("source ")))[1] == str(options.env)
    command = shlex.split(next(line for line in launch if line.startswith("exec ")))
    assert command[:3] == ["exec", "numactl", "--interleave=all"]
    assert command[3:] == config["args"]
    assert (run / "bootstrap/sitecustomize.py").read_bytes() == (SCRIPTS / "worker_bootstrap.py").read_bytes()
    provenance = json.loads((run / "provenance.json").read_text())
    assert provenance["repo_head"] == "test-head"
    assert provenance["binding_sha256"]["extension.so"] == hashlib.sha256(b"test extension").hexdigest()
    with pytest.raises(FileExistsError):
        controller.prepare(options)


def test_reject_reduced_model(controller, options):
    (options.model / "config.json").write_text(json.dumps({"num_hidden_layers": 8}))
    with pytest.raises(ValueError, match="78-layer"):
        controller.prepare(options)
    assert not options.output.exists()


@pytest.fixture
def snapshot(tmp_path):
    inputs, snapshot = tmp_path / "input", tmp_path / "snapshot"
    inputs.mkdir()
    snapshot.mkdir()
    request = b'{"messages": []}'
    (inputs / "request.json").write_bytes(request)
    (inputs / "tokenize.json").write_text(json.dumps({"tokens": [1] * 65536}))
    summary = {"status": "captured_rank_consistency_passed", "request_sha256": hashlib.sha256(request).hexdigest()}
    (inputs / "capture_summary.json").write_text(json.dumps(summary))
    manifest = {"prompt_tokens": 65536, "layers": [{"file": f"{i}.pt"} for i in range(79)]}
    for layer in manifest["layers"]:
        (snapshot / layer["file"]).touch()
    (snapshot / "manifest.json").write_text(json.dumps(manifest))
    return inputs, snapshot


def test_inputs(controller, snapshot):
    controller.check_inputs(*snapshot)


@pytest.mark.parametrize("failure", ["status", "tokens", "sha256", "layers", "payload"])
def test_input_failures(controller, snapshot, failure):
    inputs, folder = snapshot
    if failure == "sha256":
        (inputs / "request.json").write_text("modified")
    elif failure == "payload":
        (folder / "0.pt").unlink()
    else:
        path = inputs / ("capture_summary.json" if failure == "status" else "tokenize.json")
        if failure == "layers":
            path = folder / "manifest.json"
        value = json.loads(path.read_text())
        if failure == "status":
            value["status"] = "incomplete"
        elif failure == "tokens":
            value["tokens"].pop()
        else:
            value["layers"].pop()
        path.write_text(json.dumps(value))
    with pytest.raises(AssertionError):
        controller.check_inputs(inputs, folder)


def test_metric_counter(controller):
    raw = '# comment\nx{engine="0"} 4\nx{engine="1"} 8\nx_extra{engine="0"} 100\n'
    assert controller.counter(raw, "x") == 12
    assert controller.counter(raw, "absent") == 0


def test_stable_tpot(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    client = load_script("client")
    # Four tokens can arrive together in one accepted MTP step.
    assert client.stable_tpot([(i * 0.1, 4) for i in range(128)]) == pytest.approx(25)
    with pytest.raises(ValueError, match="Not enough"):
        client.stable_tpot([(0, 512)])


def sse_event(value):
    return [b"data: " + json.dumps(value).encode() + b"\n", b"\n"]


def test_stream_success(tmp_path):
    chunk = {
        "prompt_token_ids": [10, 11],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2},
        "choices": [{"index": 0, "delta": {"content": "ok"}, "token_ids": [12, 13], "finish_reason": "length"}],
    }
    stream = sse_event(chunk) + [b"data: [DONE]\n", b"\n"]
    result = load_script("stream_response").read_stream(stream, tmp_path, 0)
    assert result["choices"][0]["token_ids"] == [12, 13]


@pytest.mark.parametrize(
    "stream,error,match",
    [
        ([b"data: {bad json\n", b"\n"], ValueError, "invalid SSE JSON"),
        (sse_event({"error": "server failure"}), RuntimeError, "SSE error"),
        ([], ValueError, "without"),
        ([b"data: [DONE]\n", b"\n"], ValueError, "finish_reason"),
    ],
)
def test_stream_failure(tmp_path, stream, error, match):
    with pytest.raises(error, match=match):
        load_script("stream_response").read_stream(stream, tmp_path, 0)
    assert json.loads((tmp_path / "item_000.stream_audit.json").read_text())["failure"]


def test_generated_worker_control_path(tmp_path, monkeypatch):
    paths = ModuleType("benchmark_paths")
    paths.RUN, paths.BINDING_DIR = tmp_path, None
    monkeypatch.setitem(sys.modules, "benchmark_paths", paths)
    for name in ("graph_audit", "head_weight_compare", "staged_kv_restore"):
        module = ModuleType(name)
        module.install, module.patch = Mock(), Mock()
        monkeypatch.setitem(sys.modules, name, module)
    package = ModuleType("vllm_ascend")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    config = ModuleType("vllm_ascend.ascend_config")
    config.get_ascend_config = lambda: SimpleNamespace(enable_sparse_li_c8=True, enable_sparse_sfa_c8=True)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ascend_config", config)
    (tmp_path / "control.json").write_text(json.dumps({"bs": 10}))
    worker = SimpleNamespace(__name__="test.worker")
    worker.SFAPDRD2HConsumerWorker = type(
        "Worker",
        (),
        {
            "register_kv_caches": lambda self, caches: None,
            "start_load_kv": lambda self, metadata: "started",
            "get_finished": lambda self, ids: (set(), {"ready"}),
        },
    )
    bootstrap = runpy.run_path(str(SCRIPTS / "worker_bootstrap.py"))
    bootstrap["patch"](worker)
    instance = worker.SFAPDRD2HConsumerWorker()
    instance._main_names = []
    instance.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=0))
    instance.register_kv_caches({})
    assert instance._benchmark_local_bs == 10
    assert (tmp_path / "runtime-c8-dp0.json").exists()
    (tmp_path / "control.json").write_text(json.dumps({"bs": 12}))
    assert instance.start_load_kv(SimpleNamespace(requests=[SimpleNamespace(req_id="new")])) == "started"
    assert instance._benchmark_local_bs == 12
    instance._staged_ready = {"new"}
    assert instance.get_finished() == (set(), set())


def test_profile_interval_union():
    analysis = load_script("analyze_profile")
    assert analysis.merge([(0, 3), (2, 5), (7, 8)]) == [[0, 5], [7, 8]]
    assert analysis.length([(0, 3), (2, 5), (7, 8)]) == 6
