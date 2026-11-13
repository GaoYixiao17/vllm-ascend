# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Check actual Triton CPU binding without loading a device or compiling IR."""

import ast
import importlib.util
import inspect
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/kvio_plan.py"
SCALARS = ("HOST_K", "HOST_V", "KEY_MR", "VALUE_MR")


class TensorArgument:
    def __init__(self, shape, dtype="uint8"):
        self.shape, self.dtype = shape, dtype

    def data_ptr(self):
        return 4096

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return 1


def actual_binder_globals():
    # Read only the installed binder's pure Python helpers. The UT conftest may
    # mock triton.runtime, and importing its driver would defeat this CPU test.
    spec = importlib.util.find_spec("triton")
    if spec is None or spec.origin is None:
        pytest.skip("Triton installation is unavailable")
    source = Path(spec.origin).parent / "runtime/jit.py"
    tree = ast.parse(source.read_text())
    names = {"compute_spec_key", "mangle_type", "create_function_from_signature"}
    selected = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "type_canonicalisation_dict" for target in node.targets
            )
        )
    ]
    if {node.name for node in selected if isinstance(node, ast.FunctionDef)} != names:
        pytest.skip("Installed Triton uses a different binder API")
    namespace = {"inspect": inspect, "dtype2str": {}}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


class PlannerBinding:
    def __init__(self, function, options, namespace):
        self.signature = inspect.signature(function)
        self.calls = []
        params = [
            SimpleNamespace(
                name=name,
                is_constexpr=parameter.annotation == "constexpr",
                annotation_type="i64" if parameter.annotation == "int64" else "",
                is_const=False,
                do_not_specialize=name in options.get("do_not_specialize", []),
                do_not_specialize_on_alignment=False,
            )
            for name, parameter in self.signature.parameters.items()
        ]
        backend = SimpleNamespace(compute_spec_key=namespace["compute_spec_key"])
        self.bind = namespace["create_function_from_signature"](self.signature, params, backend)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            bound, signature, constants, runtime, extra = self.bind(*args, **kwargs)
            key = "".join(signature) + str((constants, extra))
            self.calls.append((key, bound, signature, constants, runtime))

        return launch


@pytest.fixture
def planner():
    namespace = actual_binder_globals()

    def jit(function=None, **options):
        def decorate(function):
            return PlannerBinding(function, options, namespace)

        return decorate if function is None else decorate(function)

    tree = ast.parse(SOURCE.read_text())
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("_plan", "plan"):
            if node.name == "_plan":
                node.body = [ast.Pass()]  # Only bind the real signature; never execute kernel code.
            selected.append(node)
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exports = {"triton": SimpleNamespace(jit=jit), "tl": SimpleNamespace(constexpr="constexpr", int64="int64")}
    exec(compile(module, str(SOURCE), "exec"), exports)
    return exports


def launch(planner, values, rows=8):
    workspace = SimpleNamespace(
        **{
            name: TensorArgument((32,))
            for name in ("mr_ids", "block_ids", "mr_offsets", "block_lengths", "hash_table", "error_code", "io_nums")
        }
    )
    host_k, host_v, key_mr, value_mr = values
    planner["plan"](
        workspace,
        TensorArgument((rows, 2048), "int32"),
        TensorArgument((rows, 1, 2096), "int16"),
        TensorArgument((rows,), "int32"),
        TensorArgument((rows, 36), "int32"),
        TensorArgument((32768, 656)),
        TensorArgument((rows, 1, 2096), "int16"),
        128,
        2080,
        key_mr,
        value_mr,
        host_k,
        host_v,
        80,
        656,
        0,
    )
    return planner["_plan"].calls[-1]


def test_offsets_and_mr_ids_use_one_actual_binding_key(planner):
    values = (
        (0, 0, 0, 1),
        (1, 17, 1, 0),
        (16, 32, 16, 17),
        (2**31 + 7, 2**40 + 17, 78, 77),
        (2**62, 2**62 + 128, 0, 1),
    )
    calls = [launch(planner, row) for row in values]
    assert len({call[0] for call in calls}) == 1
    runtime_names = [
        name for name, parameter in planner["_plan"].signature.parameters.items() if parameter.annotation != "constexpr"
    ]
    for expected, (_, bound, signature, _, runtime) in zip(values, calls):
        for name, value in zip(SCALARS, expected):
            assert bound[name] == runtime[runtime_names.index(name)] == value
            assert signature[runtime_names.index(name)] == "i64"


def test_geometry_still_generates_distinct_specializations(planner):
    calls = [launch(planner, (17, 32, 0, 1), rows=rows) for rows in (1, 2, 4, 8)]
    assert len({call[0] for call in calls}) == 4


def test_direct_layer_binding_keeps_large_addresses_and_mr_ids_in_one_actual_jit_key():
    namespace = actual_binder_globals()
    source = SOURCE.with_name("kvio_logical_plan.py")
    node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_bind")
    node.body = [ast.Pass()]

    def jit(function=None, **options):
        def decorate(function):
            return PlannerBinding(function, options, namespace)

        return decorate if function is None else decorate(function)

    exports = dict(triton=SimpleNamespace(jit=jit), tl=SimpleNamespace(constexpr="constexpr", int64="int64"))
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(source), "exec"), exports)
    binder = exports["_bind"]
    for km, vm, kr, vr in [(0, 1, 0, 0), (2, 3, 16, 32), (9, 11, 2**31 + 7, 2**40 + 17), (0, 1, 2**62, 2**62 + 128)]:
        binder[(9,)](
            *(TensorArgument((16,)) for _ in range(13)),
            WORDS=2096,
            KB=576,
            VB=64,
            KM=km,
            VM=vm,
            KR=kr,
            VR=vr,
            LOGICAL=2048,
            CAPACITY=4096,
            BLOCK=256,
        )
    assert len({call[0] for call in binder.calls}) == 1
    runtime_names = [n for n, p in binder.signature.parameters.items() if p.annotation != "constexpr"]
    for call in binder.calls:
        types = dict(zip(runtime_names, call[2]))
        assert all(types[name] == "i64" for name in ("KM", "VM", "KR", "VR"))
