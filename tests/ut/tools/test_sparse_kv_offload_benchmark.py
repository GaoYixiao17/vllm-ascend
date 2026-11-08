# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import hashlib
import importlib.util
import json
import os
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
    assert blocks == max(529, 517 * bs + 8)
    max_model_len = int(args[args.index("--max-model-len") + 1])
    assert (blocks - 1) * 128 >= max_model_len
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


@pytest.mark.parametrize("indexshare,prediction", [(False, False), (True, False), (True, True)])
def test_prefetch_arguments(controller, options, indexshare, prediction):
    options.prefetch_indexshare_kv = indexshare
    options.prefetch_hidden_states = prediction
    args, _ = controller.build_arguments(options)
    offload = json.loads(args[args.index("--additional-config") + 1])["sparse_kv_offload_config"]
    assert offload.get("prefetch_indexshare_kv", False) == indexshare
    assert offload.get("enable_prefetch_with_hidden_states", False) == prediction
    if prediction:
        assert offload["prefetch_top_k"] == 2048


@pytest.mark.parametrize("eager", [False, True])
def test_kvio_arguments_select_mock_fixture_without_memfabric(controller, options, eager):
    options.transfer_backend = "kvio"
    options.kvio_mock = True
    options.enforce_eager = eager
    args, _ = controller.build_arguments(options)
    offload = json.loads(args[args.index("--additional-config") + 1])["sparse_kv_offload_config"]
    assert offload["transfer_backend"] == "kvio" and offload["kvio_mock"]
    connector = json.loads(args[args.index("--kv-transfer-config") + 1])
    assert connector["kv_connector"] == "KVIOMockSnapshotConnector"
    assert connector["kv_connector_extra_config"]["transfer_backend"] == "kvio"
    assert "memfabric" not in json.dumps(connector).lower()
    assert ("--enforce-eager" in args) == eager
    assert "--no-async-scheduling" in args
    graph = json.loads(args[args.index("--compilation-config") + 1])
    assert graph == (
        {"cudagraph_mode": "NONE", "cudagraph_capture_sizes": []}
        if eager
        else {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4 * options.local_bs]}
    )


def test_kvio_arguments_require_explicit_mock_mode(controller, options):
    options.transfer_backend = "kvio"
    options.kvio_mock = False
    with pytest.raises(ValueError, match="--kvio-mock"):
        controller.build_arguments(options)


def test_kvio_arguments_reject_prefetch(controller, options):
    options.transfer_backend = "kvio"
    options.kvio_mock = True
    options.enforce_eager = True
    options.prefetch_indexshare_kv = True
    with pytest.raises(ValueError, match="prefetch"):
        controller.build_arguments(options)


def test_memfabric_arguments_reject_kvio_mock_flag(controller, options):
    options.kvio_mock = True
    with pytest.raises(ValueError, match="transfer-backend"):
        controller.build_arguments(options)


@pytest.mark.parametrize("eager", [False, True])
def test_kvio_prepare_uses_independent_bootstrap(controller, options, monkeypatch, eager):
    options.transfer_backend = "kvio"
    options.kvio_mock = True
    options.enforce_eager = eager
    monkeypatch.setattr(
        controller.subprocess, "check_output", lambda *args, **kwargs: "test-head\n" if kwargs.get("text") else b""
    )
    run, config = controller.prepare(options)
    assert config["transfer_backend"] == "kvio" and config["kvio_mock"]
    assert config["enforce_eager"] == eager
    assert (run / "bootstrap/sitecustomize.py").read_bytes() == (SCRIPTS / "kvio_worker_bootstrap.py").read_bytes()


def test_kvio_bootstrap_installs_native_graph_audit_without_mutating_restore(monkeypatch):
    graph, head = SimpleNamespace(install=Mock()), SimpleNamespace(install=Mock())
    restore = SimpleNamespace(install=Mock(), patch=Mock())
    original_patch = restore.patch
    for name, module in (("graph_audit", graph), ("head_weight_compare", head), ("staged_kv_restore", restore)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "benchmark_paths", SimpleNamespace(BINDING_DIR=None))
    runpy.run_path(str(SCRIPTS / "kvio_worker_bootstrap.py"))
    graph.install.assert_called_once_with()
    head.install.assert_called_once_with()
    assert restore.patch is original_patch
    targets = restore.install.call_args.kwargs["targets"]
    assert "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker" not in targets


@pytest.fixture
def kvio_snapshot_module(monkeypatch, tmp_path):
    import builtins

    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if "memfabric" in name or name.endswith("sfa_pd_rd2h.worker"):
            raise AssertionError(f"KVIO fixture imported {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setitem(sys.modules, "benchmark_paths", SimpleNamespace(RUN=tmp_path))
    monkeypatch.setitem(sys.modules, "staged_kv_restore", SimpleNamespace(patch_worker=Mock()))
    return load_script("kvio_snapshot_connector")


def test_kvio_connector_imports_without_memfabric(kvio_snapshot_module):
    assert not kvio_snapshot_module.KVIOMockSnapshotConnector.__abstractmethods__


def test_kvio_snapshot_fixture_uploads_allocated_blocks(kvio_snapshot_module, tmp_path):
    import torch

    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_backend import KVIOBackend

    name = "model.layers.0.self_attn"
    local = torch.zeros((16, 8), dtype=torch.int8)
    empty = torch.empty((0, 0), dtype=torch.int8)
    host = torch.zeros((4, 4, 8), dtype=torch.int8)
    backend = KVIOBackend([name], [local], [empty], [host], [empty], max_rows=1)
    payload = torch.arange(64, dtype=torch.int8).reshape(2, 4, 8)
    worker = kvio_snapshot_module.KVIOMockSnapshotWorker.__new__(kvio_snapshot_module.KVIOMockSnapshotWorker)
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=0))
    worker.offload_manager = SimpleNamespace(kvio_backend=backend)
    worker._staged_manifest = {
        "prompt_tokens": 8,
        "layers": [{"layer": name, "components": {"k": {"external_block_size": 4, "scale": 1}}}],
    }
    worker._staged_payload = [{"k": payload}]
    worker._staged_restored = set()
    worker.restore_remote_snapshot(SimpleNamespace(main_block_ids=[3, 1]))
    remote, _ = backend.remote_caches(name)
    torch.testing.assert_close(remote[3], payload[0], rtol=0, atol=0)
    torch.testing.assert_close(remote[1], payload[1], rtol=0, atol=0)
    assert not remote[0].any()
    audit = json.loads((tmp_path / "kvio-mock-dp0.json").read_text())
    assert audit["mock"] and not audit["online_pd"]
    assert audit["counter_sources"]["gather_calls"] == "device"
    assert audit["counter_sources"]["mock_writeback_bytes"] == "host_tail_commit_audit"
    assert audit["memfabric_modules"] == sorted(
        name for name in sys.modules if name == "memfabric_hybrid" or name.startswith("memfabric_hybrid.")
    )


def test_kvio_snapshot_audit_records_loaded_memfabric_modules(kvio_snapshot_module, tmp_path, monkeypatch):
    worker = kvio_snapshot_module.KVIOMockSnapshotWorker.__new__(kvio_snapshot_module.KVIOMockSnapshotWorker)
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=0))
    worker.offload_manager = SimpleNamespace(
        kvio_backend=SimpleNamespace(remote_pool_bytes=16, stats={}, check_step=Mock())
    )
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", ModuleType("memfabric_hybrid"))
    monkeypatch.setitem(sys.modules, "memfabric_hybrid.transfer", ModuleType("memfabric_hybrid.transfer"))
    worker.write_audit()
    audit = json.loads((tmp_path / "kvio-mock-dp0.json").read_text())
    assert "memfabric_hybrid" in audit["memfabric_modules"]
    assert "memfabric_hybrid.transfer" in audit["memfabric_modules"]


def test_kvio_snapshot_audit_rejects_failed_context(kvio_snapshot_module, tmp_path):
    worker = kvio_snapshot_module.KVIOMockSnapshotWorker.__new__(kvio_snapshot_module.KVIOMockSnapshotWorker)
    worker.offload_manager = SimpleNamespace(
        kvio_backend=SimpleNamespace(check_step=Mock(side_effect=RuntimeError("failed")))
    )
    with pytest.raises(RuntimeError, match="failed"):
        worker.write_audit()
    assert not (tmp_path / "kvio-mock-dp0.json").exists()


@pytest.mark.parametrize("already_imported", [False, True])
def test_restore_custom_import_hook_preserves_default_targets(monkeypatch, tmp_path, already_imported):
    import importlib

    paths = ModuleType("benchmark_paths")
    paths.INPUT = paths.RUN = paths.SNAPSHOT = tmp_path
    monkeypatch.setitem(sys.modules, "benchmark_paths", paths)
    restore = load_script("staged_kv_restore")
    original_targets = restore.TARGETS
    target = "kvio_snapshot_hook_test_target"
    (tmp_path / f"{target}.py").write_text("value = 7\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.delitem(sys.modules, target, raising=False)
    if already_imported:
        importlib.import_module(target)

    def patch_target(module):
        module.value += 1

    try:
        restore.install(targets=(target,), patch_module=patch_target)
        assert importlib.import_module(target).value == 8
        assert restore.TARGETS is original_targets
    finally:
        sys.modules.pop(target, None)


def test_reject_hidden_prediction_without_follower_prefetch(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_decode.py", "--input", str(tmp_path), "--output", str(tmp_path / "out"), "--prefetch-hidden-states"],
    )
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPTS / "run_decode.py"), run_name="__main__")
    assert error.value.code == 2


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


def test_full_batch_timing_clips_early_and_late_events(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    client = load_script("client")
    # Different arrival/acceptance rates need not yield identical token windows.
    events = [[(i * 0.1 + offset, 4) for i in range(128)] for offset in (0, 3, 6)]
    completed = [({"first_token_time": rows[0][0], "last_token_time": rows[-1][0]}, rows) for rows in events]
    bounds = client.measure_full_batch(completed)
    assert bounds == pytest.approx((6, 12.7))
    for row, _ in completed:
        window = row["stable_window"]
        assert bounds[0] <= window["begin"] < window["end"] <= bounds[1]
        assert window["tokens"] >= client.MIN_STABLE_TOKENS
        assert row["stable_tpot_ms"] == pytest.approx(25)
    assert completed[0][0]["stable_window"]["begin"] == pytest.approx(6)
    assert completed[-1][0]["stable_window"]["end"] == pytest.approx(12.7)


@pytest.mark.parametrize("bounds", [(0, 1), (8, 7), (11, 12.7)])
def test_full_batch_timing_rejects_insufficient_samples(monkeypatch, bounds):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    client = load_script("client")
    with pytest.raises(ValueError, match="Not enough|less than half"):
        client.stable_tpot([(i * 0.1, 4) for i in range(128)], bounds)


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
    (tmp_path / "control.json").write_text(json.dumps({"bs": 10, "label": "startup"}))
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
    instance.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=0, data_parallel_size=2))
    instance.register_kv_caches({})
    assert instance._benchmark_local_bs == 10
    assert (tmp_path / "runtime-c8-dp0.json").exists()
    (tmp_path / "control.json").write_text(json.dumps({"bs": 12, "label": "bs12-r1"}))
    assert instance.start_load_kv(SimpleNamespace(requests=[SimpleNamespace(req_id="new")])) == "started"
    assert instance._benchmark_local_bs == 12
    instance._staged_ready = {"new"}
    assert instance.get_finished() == (set(), set())
    ready = tmp_path / "ready" / "bs12-r1"
    assert not ready.exists()
    instance._staged_ready = {str(i) for i in range(12)}
    assert instance.get_finished() == (set(), set())
    assert (ready / "dp0").is_file()
    (ready / "dp1").touch()
    assert instance.get_finished() == (set(), {"ready"})

    # A previous round's markers cannot release a new round.
    (tmp_path / "control.json").write_text(json.dumps({"bs": 12, "label": "bs12-r2"}))
    instance.start_load_kv(SimpleNamespace(requests=[SimpleNamespace(req_id="next")]))
    assert instance.get_finished() == (set(), set())
    assert (tmp_path / "ready" / "bs12-r2" / "dp0").is_file()

    # Functional cancellation/reentry tests do not populate every DP.
    (tmp_path / "control.json").write_text(json.dumps({"bs": 1, "label": "functional"}))
    instance.start_load_kv(SimpleNamespace(requests=[SimpleNamespace(req_id="functional")]))
    instance._staged_ready = {"functional"}
    assert instance.get_finished() == (set(), {"ready"})
    assert not (tmp_path / "ready" / "functional").exists()

    # The decode hot path does not poll the filesystem once ready is drained.
    instance._staged_ready = set()
    del instance._benchmark_round
    assert instance.get_finished() == (set(), {"ready"})


def test_profile_interval_union():
    analysis = load_script("analyze_profile")
    assert analysis.merge([(0, 3), (2, 5), (7, 8)]) == [[0, 5], [7, 8]]
    assert analysis.length([(0, 3), (2, 5), (7, 8)]) == 6


@pytest.mark.parametrize("matches", [True, False])
def test_repeatability_enforces_token_multisets(tmp_path, monkeypatch, matches):
    for round_number in (1, 2, 3):
        for rank in range(16):
            for ordinal in range(2):
                # Scheduler rows may exchange client ordinals between rounds.
                local = 1 - ordinal if round_number == 2 else ordinal
                token_ids = [rank, local, 1]
                if not matches and round_number == 3 and rank == ordinal == 0:
                    token_ids[-1] = 2
                folder = tmp_path / f"bs2-r{round_number}" / f"item{rank * 2 + ordinal:04d}"
                folder.mkdir(parents=True)
                (folder / "result.json").write_text(
                    json.dumps({"rank": rank, "response": {"choices": [{"token_ids": token_ids}]}})
                )
    monkeypatch.setattr(sys, "argv", ["check_repeatability", str(tmp_path)])
    checker = load_script("check_repeatability")
    if matches:
        checker.main()
    else:
        with pytest.raises(SystemExit, match="Decode outputs differ"):
            checker.main()
    result = json.loads((tmp_path / "repeatability.json").read_text())
    assert result["all_rounds_match"] is matches


@pytest.mark.parametrize("rank", [0, 1])
def test_host_pool_initialization_preserves_model_file_cache(tmp_path, monkeypatch, rank):
    paths = ModuleType("benchmark_paths")
    paths.INPUT = paths.RUN = paths.SNAPSHOT = tmp_path
    monkeypatch.setitem(sys.modules, "benchmark_paths", paths)
    group = SimpleNamespace(rank_in_group=rank, cpu_group=object())
    distributed = ModuleType("vllm.distributed")
    distributed.get_dp_group = lambda: group
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    barrier = Mock()
    torch_module = ModuleType("torch")
    torch_module.distributed = SimpleNamespace(barrier=barrier)
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    advise = Mock(side_effect=AssertionError("model file cache must be preserved"))
    monkeypatch.setattr(os, "posix_fadvise", advise)
    (tmp_path / "model.safetensors").write_bytes(b"cached model")
    original = Mock(return_value=None)
    manager = type("Manager", (), {"__init__": original})
    restore = load_script("staged_kv_restore")
    restore.patch(SimpleNamespace(__name__="test.sparse_kv_offload_manager", SparseKVOffloadManager=manager))
    config = SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path)))
    instance = manager(config)
    original.assert_called_once_with(instance, config)
    barrier.assert_called_once_with(group=group.cpu_group)
    advise.assert_not_called()
    assert (tmp_path / "host_pool_init.lock").exists()
    assert not list(tmp_path.glob("model_cache_release.*"))


@pytest.mark.parametrize("ranks", [[-1], [16], [0, 0]])
def test_reject_invalid_profile_ranks(monkeypatch, tmp_path, ranks):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_decode.py",
            "--input",
            str(tmp_path),
            "--output",
            str(tmp_path / "out"),
            "--profile-ranks",
            *map(str, ranks),
        ],
    )
    with pytest.raises(SystemExit) as error:
        load_script("run_decode").main()
    assert error.value.code == 2


def test_prepare_profile_ranks_and_opp(controller, options, monkeypatch):
    options.profile_ranks = list(range(16))
    options.kv_port = 44040
    options.opp = "/path/with space/vendor:/path/second/vendor"
    monkeypatch.setattr(controller.subprocess, "check_output", lambda args, **kw: "head" if kw.get("text") else b"")
    run, config = controller.prepare(options)
    assert config["profile_ranks"] == list(range(16))
    transfer = json.loads(config["args"][config["args"].index("--kv-transfer-config") + 1])
    assert transfer["kv_port"] == 44040
    launch = (run / "launch.sh").read_text()
    assert shlex.quote(options.opp) in launch
    assert shlex.quote("/path/with space/vendor/op_api/lib:/path/second/vendor/op_api/lib") in launch


def test_parse_requested_rank_profiles(controller, tmp_path, monkeypatch):
    for rank in [0, 3]:
        directory = tmp_path / f"dp{rank}"
        directory.mkdir()
        (directory / "collection.done").touch()
        (directory / "kernel_details.csv").write_text("Type,Duration(us)\n")
    calls = []
    monkeypatch.setattr(controller.subprocess, "run", lambda args, **kw: calls.append(args))
    files = controller.parse_profiles(tmp_path, [0, 3])
    assert files == [tmp_path / "dp0/kernel_details.csv", tmp_path / "dp3/kernel_details.csv"]
    assert {args[-1] for args in calls} == {str(tmp_path / "dp0"), str(tmp_path / "dp3")}
    with pytest.raises(AssertionError, match="Rank 1"):
        controller.parse_profiles(tmp_path, [1])


@pytest.mark.parametrize("rank,selected", [(0, [0]), (1, [0]), (1, [0, 1])])
def test_profile_rank_selection(tmp_path, monkeypatch, rank, selected):
    paths = ModuleType("benchmark_paths")
    paths.RUN = tmp_path
    monkeypatch.setitem(sys.modules, "benchmark_paths", paths)
    (tmp_path / "control.json").write_text(
        json.dumps({"label": "bs3-profile", "bs": 3, "profile": True, "profile_ranks": selected})
    )
    worker = SimpleNamespace(
        __name__="test.worker", NPUWorker=type("Worker", (), {"execute_model": Mock(return_value="done")})
    )
    hook = load_script("profile_hook")
    hook.patch(worker)
    instance = worker.NPUWorker()
    instance.parallel_config = SimpleNamespace(data_parallel_rank=rank)
    scheduled = SimpleNamespace(
        scheduled_new_reqs=True, total_num_scheduled_tokens=12, num_scheduled_tokens={str(i): 4 for i in range(3)}
    )
    assert instance.execute_model(scheduled) == "done"
    assert getattr(instance, "_benchmark_profile_step", 0) == int(rank in selected)


@pytest.mark.parametrize("profile", [True, False])
@pytest.mark.parametrize("kvio", [True, False])
@pytest.mark.parametrize("eager", [True, False])
@pytest.mark.parametrize("native_replay", [True, False])
def test_controller_lifecycle(controller, tmp_path, monkeypatch, profile, kvio, eager, native_replay):
    """Check shutdown and acceptance for each execution and profiling mode."""
    run = tmp_path / "run"
    run.mkdir()
    for rank in range(16):
        (run / f"runtime-c8-dp{rank}.json").write_text(json.dumps({"enable_sparse_li_c8": True}))
    (run / "graph-bs3-dp0.json").write_text(
        json.dumps({"actual_requests": 3, "actual_tokens": 12, "graph_tokens": 12, "graph_mode": "FULL"})
    )
    config = dict(
        port=8440,
        capacity=3,
        main_layers=78,
        model="model",
        input="input",
        profile_ranks=[0, 3],
        transfer_backend="kvio" if kvio else "memfabric",
        kvio_mock=kvio,
    )
    if kvio:
        for rank in range(16):
            (run / f"kvio-mock-dp{rank}.json").write_text(
                json.dumps(
                    {
                        "mock": True,
                        "online_pd": False,
                        "memfabric_modules": [],
                        "stats": {"gather_calls": 1, "get_descriptors": 2, "mock_writeback_bytes": 128},
                    }
                )
            )
    monkeypatch.setattr(controller, "check_inputs", Mock())
    monkeypatch.setattr(controller, "prepare", lambda options: (run, config))
    monkeypatch.setattr(controller, "fetch", lambda *args: b"healthy")
    process = Mock(pid=123)
    process.poll.return_value = None
    process.wait.side_effect = lambda **kwargs: setattr(process.poll, "return_value", 0)
    monkeypatch.setattr(controller.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(controller.os, "killpg", Mock())
    labels = []

    def measure(run, config, label, profiling=False):
        labels.append((label, profiling))
        if not eager and native_replay:
            (run / "service.log").write_text("Replaying aclgraph\n")
        return dict(
            mean_stable_tpot_ms=21.0, steady_global_tps=2200.0, counters=dict(zip(controller.COUNTERS, [10, 30, 24]))
        )

    monkeypatch.setattr(controller, "measure", measure)
    raw = run / "kernel_details.csv"
    raw.write_text(
        "Name,Type\n" + "rejection_greedy_sample_triton,Rejection\n" * 10 + "indexer,LightningIndexerQuant\n"
    )
    parsed = []

    def parse(folder, ranks):
        assert process.poll() == 0, "Profiler parsing must follow service shutdown"
        parsed.append(ranks)
        return [raw]

    monkeypatch.setattr(controller, "parse_profiles", parse)

    def tool(args, **kwargs):
        if args[1].endswith("analyze_profile.py"):
            Path(args[-1]).write_text(json.dumps({"complete_steps": 10}))

    monkeypatch.setattr(controller.subprocess, "run", tool)
    argv = [
        "run_decode.py",
        "--input",
        str(tmp_path),
        "--snapshot",
        str(tmp_path),
        "--output",
        str(run),
        "--local-bs",
        "3",
        "--profile-ranks",
        "0",
        "3",
    ]
    if not profile:
        argv.append("--no-profile")
    if kvio:
        argv.extend(["--transfer-backend", "kvio", "--kvio-mock"])
    if eager:
        argv.append("--enforce-eager")
    monkeypatch.setattr(sys, "argv", argv)
    if kvio and not eager and not native_replay:
        with pytest.raises(AssertionError, match="actual native ACLGraph replay"):
            controller.main()
        assert process.poll() == 0
        assert not (run / "summary.json").exists()
        return
    controller.main()
    result = json.loads((run / "summary.json").read_text())
    assert result["status"] == "passed"
    assert result["stable_token_window"] == [80, 464]
    assert result["tpot_ms"] == 21.0
    assert result["mtp_acceptance"] == 0.8
    assert result["tokens_per_step"] == pytest.approx(3.4)
    assert result["execution_mode"] == ("eager" if eager else "FULL_DECODE_ONLY")
    assert len(labels) == 4 + int(profile)
    assert parsed == ([[0, 3]] if profile else [])
    if kvio:
        assert len(result["kvio_mock_audits"]) == 16
        assert "not real RDMA" in result["performance_scope"]
        if eager:
            assert result["graph_audit"]["enforce_eager"]
        else:
            assert result["graph_audit"]["native_replay_observed"]
