# SPDX-License-Identifier: Apache-2.0
"""UB-G wire bootstrap ordering contract, without NPU hardware.

The server can look the transport point up toward a client only after that
client's local jetty exists (the driver creates the TP when the jetty/QP is
created), so phase 1 (aiv_init_wire) must complete before the OOB announce —
the config.kvio_urma_bootstrap callback — and phase 2 (aiv_attach) must
import from the DESC answer the callback returns. This locks that order and
the endpoint-file exemption at the AST level, the same approach the
fused-gather contract test uses for NPU-only code paths.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]


def init_node():
    source = (ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/kvio_urma.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KVIOPrimitiveURMA")
    return next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")


def calls_in_source_order(node):
    """Call targets (attribute or plain names) in source order."""
    found = []

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, call):
            func = call.func
            if isinstance(func, ast.Attribute):
                found.append(func.attr)
            elif isinstance(func, ast.Name):
                found.append(func.id)
            self.generic_visit(call)

    Visitor().visit(node)
    return found


def find_call(node, name):
    for call in [n for n in ast.walk(node) if isinstance(n, ast.Call)]:
        func = call.func
        if isinstance(func, ast.Attribute) and func.attr == name:
            return call
    raise AssertionError(f"no {name} call found")


def test_bootstrap_phases_wrap_the_oob_exchange():
    node = init_node()
    order = calls_in_source_order(node)
    for name in ("aiv_init_wire", "bootstrap", "aiv_attach"):
        assert name in order, f"missing {name} call"
    assert order.index("aiv_init_wire") < order.index("bootstrap") < order.index("aiv_attach")
    # The announced EID is read back from the created jetty: the callback's
    # argument is the local_eid call itself, so the server's TP lookup keys
    # on the EID the driver actually used for this jetty's QPs.
    announce = next(
        call
        for call in [n for n in ast.walk(node) if isinstance(n, ast.Call)]
        if isinstance(call.func, ast.Name) and call.func.id == "bootstrap"
    )
    assert len(announce.args) == 1 and isinstance(announce.args[0], ast.Call)
    assert announce.args[0].func.attr == "local_eid"


def test_attach_consumes_the_desc_answer_with_the_configured_kernel():
    node = init_node()
    attach = find_call(node, "aiv_attach")
    assert len(attach.args) == 3
    assert isinstance(attach.args[1], ast.Name) and attach.args[1].id == "desc_line"
    kernel = attach.args[2]
    assert isinstance(kernel, ast.Attribute) and kernel.attr == "kvio_urma_kernel"
    # desc_line is assigned from the bootstrap callback's return value.
    assignments = [n for n in ast.walk(node) if isinstance(n, ast.Assign)]
    sources = [
        n.value
        for n in assignments
        if len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "desc_line"
    ]
    assert len(sources) == 1 and isinstance(sources[0], ast.Call)
    assert isinstance(sources[0].func, ast.Name) and sources[0].func.id == "bootstrap"


def test_wire_mode_is_exempt_from_the_endpoint_file():
    node = init_node()
    # The unconditional file requirements are only the library and kernel;
    # the endpoint file is gated on the legacy (file-copy) mode.
    for statement in ast.walk(node):
        if not isinstance(statement, ast.For):
            continue
        fields = [e.value for e in statement.iter.elts if isinstance(e, ast.Constant)]
        assert fields == ["kvio_urma_library", "kvio_urma_kernel"]
    guarded = [
        statement
        for statement in ast.walk(node)
        if isinstance(statement, ast.If)
        and "bootstrap is None" in ast.unparse(statement.test)
        and any(
            isinstance(n, ast.Attribute) and n.attr == "kvio_urma_endpoint"
            for n in ast.walk(statement)
        )
    ]
    assert guarded, "kvio_urma_endpoint must only be required when bootstrap is None"


def test_bootstrap_callback_is_validated_before_any_io():
    node = init_node()
    validation = [
        statement
        for statement in ast.walk(node)
        if isinstance(statement, (ast.If, ast.Raise))
        and "callable(bootstrap)" in ast.unparse(statement)
    ]
    assert validation, "kvio_urma_bootstrap must be validated as callable before use"
    raises = [n for n in ast.walk(node) if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call)]
    assert any(
        isinstance(e.exc.func, ast.Name) and e.exc.func.id == "ValueError" for e in raises
    ), "non-callable bootstrap must raise ValueError"


@pytest.mark.parametrize("branch", ["aiv_init", "aiv_init_wire"])
def test_both_transport_branches_share_the_same_geometry_arguments(branch):
    call = find_call(init_node(), branch)
    keywords = {k.arg: k.value for k in call.keywords}
    assert set(keywords) == {"max_io", "remote_bytes", "fused_gather", "urma_device"}
    assert len(call.args) == 4  # context, regions, workspace, config
