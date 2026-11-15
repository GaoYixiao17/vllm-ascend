# SPDX-License-Identifier: Apache-2.0
"""CPU checks for launch ABI, native kernel logic and backend dispatch."""

import ast
import ctypes
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import regex as re
import torch

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload"


def gather_call_type():
    path = PACKAGE / "kvio_urma.py"
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "_GatherCall")
    ns = dict(ctypes=ctypes)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns["_GatherCall"]


def test_python_and_native_scalar_launch_layout_match():
    declaration = (ROOT / "csrc/kvio_urma/gather.hpp").read_text().split("struct GatherCall {", 1)[1].split("};", 1)[0]
    names = [name.strip() for group in re.findall(r"uint64_t\s+([^;]+);", declaration) for name in group.split(",")]
    call = gather_call_type()
    assert [name for name, _ in call._fields_] == names
    assert ctypes.sizeof(call) == 19 * 8
    assert all(getattr(call, name).offset == index * 8 for index, name in enumerate(names))


@pytest.mark.parametrize("source", ["gather_test.cpp", "gather_kernel_test.cpp", "endpoint_test.cpp"])
def test_native_gather_with_cpu_address_and_queue_oracles(tmp_path, source):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("A C++17 compiler is required for native CPU contracts")
    shim = Path(__file__).with_name("native_urma_emulation")
    path = shim / source if source == "gather_kernel_test.cpp" else ROOT / "csrc/kvio_urma" / source
    executable = tmp_path / "gather_test"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
            "-I",
            str(shim),
            str(path),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    subprocess.run([str(executable)], check=True, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("fused", [False, True])
def test_backend_fused_dispatch_skips_bind_and_separate_finalize(fused):
    path = PACKAGE / "native_storage.py"
    cls = next(
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "NativeUrmaStorage"
    )
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "gather")
    node.decorator_list = []
    ns = dict(
        torch=torch,
        _COMPACT_PLAN_CONTROL=2080,
        _PLAN_HEADER_WORDS=16,
        _GATHER_CORES=32,
        _GATHER_PURPOSES=("demand", "hidden_state", "indexshare"),
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    calls = []
    ready = torch.empty((1, 1, 2096), dtype=torch.int16)
    membership = torch.ones_like(ready)
    counters = torch.zeros(2, dtype=torch.int64)
    table = torch.ones((1, 4), dtype=torch.int32)

    def fused_call(*args, **kwargs):
        assert args[8] is ready
        assert kwargs["physical_table"] is table and kwargs["counters"] is counters
        calls.append("logical_gather")

    primitive = SimpleNamespace(
        direct=True,
        logical_gather_enabled=fused,
        gather_logical=fused_call,
        plan=lambda *args, **kwargs: calls.append("bind"),
        transfer=lambda: calls.append("transfer_and_finish"),
    )
    owner = SimpleNamespace(
        _require_open=lambda: None,
        consumer_plan=ready,
        device=ready.device,
        device_counters=counters,
        primitive=primitive,
        _finalize_gather=lambda *args: calls.append("finalize"),
        _layers={
            "layer": SimpleNamespace(
                key_metadata=torch.tensor([0, 32]), value_metadata=torch.tensor([0, 32]), key_mr_id=0, value_mr_id=1
            )
        },
    )
    plan = SimpleNamespace(
        topk=torch.zeros((1, 2048), dtype=torch.int32),
        control_offset=2080,
        block_table=table,
        common_inputs=SimpleNamespace(
            stable_prefix_lens=torch.tensor([2048], dtype=torch.int32), full_kv_block_table=table
        ),
    )
    key = torch.empty((1, 4096, 1, 4), dtype=torch.uint8)
    assert ns["gather"](owner, "layer", plan, membership, key, key, 128, consumer_plan=ready) is ready
    assert calls == (["logical_gather"] if fused else ["bind", "transfer_and_finish", "finalize"])


@pytest.mark.parametrize("submit_error", [False, True])
def test_logical_submit_keeps_device_pointers_and_poisoned_failure(monkeypatch, submit_error):
    path = PACKAGE / "kvio_urma.py"
    cls = next(
        n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "KVIOPrimitiveURMA"
    )
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "gather_logical")
    ns = dict(
        torch=torch,
        ctypes=ctypes,
        _GatherCall=gather_call_type(),
        __package__="vllm_ascend.distributed.kv_transfer.sparse_kv_offload",
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    ready = torch.empty((1, 1, 2096), dtype=torch.int16)
    logical = SimpleNamespace(
        slots=torch.zeros(2048, dtype=torch.int64),
        sources=torch.ones(2048, dtype=torch.int64),
        io_nums=torch.tensor([17, 0], dtype=torch.int64),
        error_code=torch.zeros(1, dtype=torch.int32),
        ready=torch.zeros_like(ready),
    )
    module = SimpleNamespace(prepare_logical_plan=lambda *args: logical)
    monkeypatch.setitem(sys.modules, ns["__package__"] + ".storage_plan", module)
    stream = SimpleNamespace(npu_stream=123)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    retained = []
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda tensor, actual: retained.append((tensor.data_ptr(), actual))
    )
    observed = []
    failure = RuntimeError("native enqueue failed")

    def submit(function, handle, actual_stream, pointer):
        assert function == "native_gather" and handle == "context" and actual_stream == 123
        call = pointer._obj
        observed.append(call)
        assert call.slots == logical.slots.data_ptr() and call.sources == logical.sources.data_ptr()
        assert call.logical_io == logical.io_nums.data_ptr() and call.logical_error == logical.error_code.data_ptr()
        assert call.ready_template == logical.ready.data_ptr() and call.ready == ready.data_ptr()
        assert (call.key_mr, call.value_mr, call.key_base, call.value_base) == (3, 7, 2**40, 2**41)
        assert (call.key_bytes, call.value_bytes, call.logical_capacity, call.ready_words, call.table_words) == (
            4,
            2,
            2048,
            2096,
            32,
        )
        if submit_error:
            raise failure

    owner = SimpleNamespace(
        _require_open=lambda: None,
        logical_gather_enabled=True,
        _failure=None,
        device=torch.device("cpu"),
        _validate_plan=lambda *args: (2**40, 2**41, 32, 4, 2),
        _call=submit,
        _library=SimpleNamespace(kvio_urma_gather="native_gather"),
        _handle="context",
        workspace=SimpleNamespace(error_code=torch.zeros(1, dtype=torch.int32)),
    )
    table = torch.ones((1, 32), dtype=torch.int32)
    key = torch.empty((1, 4096, 1, 4), dtype=torch.uint8)
    arguments = (
        torch.zeros((1, 2048), dtype=torch.int32),
        torch.ones_like(ready),
        torch.tensor([2048], dtype=torch.int32),
        table,
        key,
        key,
        None,
        None,
        ready,
        128,
        2080,
        32,
    )
    keywords = dict(
        key_mr_id=3,
        value_mr_id=7,
        miss_ranks=None,
        logical_cache={},
        physical_table=table,
        counters=torch.zeros(2, dtype=torch.int64),
    )
    if submit_error:
        with pytest.raises(RuntimeError, match="native enqueue failed"):
            ns["gather_logical"](owner, *arguments, **keywords)
        assert owner._failure is failure and owner.workspace.error_code.item() == -55
        with pytest.raises(RuntimeError, match="poisoned"):
            ns["gather_logical"](owner, *arguments, **keywords)
    else:
        ns["gather_logical"](owner, *arguments, **keywords)
        assert owner._failure is None
    assert len(observed) == 1 and len(retained) == 8
    assert all(actual is stream for _, actual in retained)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("initialize", [False, True])
def test_device_fixture_keeps_mapping_feature_flag_and_owner_upload(monkeypatch, native, initialize):
    path = ROOT / "benchmarks/npu_urma_minimal/validate_native_optimizations.py"
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "Fixture")
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"]
    original_to = torch.Tensor.to

    def to_cpu(tensor, *args, **kwargs):
        args = tuple("cpu" if isinstance(arg, str) and arg == "npu" else arg for arg in args)
        if kwargs.get("device") == "npu":
            kwargs["device"] = "cpu"
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to_cpu)

    class TorchCPU:
        def __getattr__(self, name):
            attribute = getattr(torch, name)
            if name not in ("empty", "empty_like", "arange", "tensor", "zeros", "ones", "full"):
                return attribute

            def allocate(*args, **kwargs):
                if kwargs.get("device") == "npu":
                    kwargs["device"] = "cpu"
                return attribute(*args, **kwargs)

            return allocate

    created, uploads = [], []

    def backend(*args, native_config):
        created.append(native_config)
        return SimpleNamespace(upload_snapshot=lambda *args: uploads.append(args), check_step=lambda: None)

    ns = dict(
        torch=TorchCPU(), SimpleNamespace=SimpleNamespace, NativeUrmaStorage=backend, TOPK=2048, PAGE=128, KB=576, VB=64
    )
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), ns)
    args = SimpleNamespace(
        rows=1,
        endpoint="remote.yaml",
        library="lib.so",
        kernel="kernel.o",
        aivs=2,
        window=16,
        device_map={4: "udmac0d0e2"},
        fused_gather=True,
        initialize_remote=initialize,
    )
    fixture = ns["Fixture"](args, native=native)
    assert len(uploads) == (2 if native and initialize else 0)
    assert len(created) == int(native)
    if native:
        assert created[0].kvio_urma_devices == args.device_map
        assert created[0].kvio_urma_fused_gather
    else:
        assert fixture.backend is None
