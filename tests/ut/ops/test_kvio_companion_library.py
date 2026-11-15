# SPDX-License-Identifier: Apache-2.0
"""Exercise production Python dispatch without importing a device runtime."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("failure", [None, "submit", "wait"])
def test_transfer_dispatches_both_companion_ops_and_poisoned_failure(monkeypatch, failure):
    path = ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/kvio_urma.py"
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "transfer")
    ns = dict(torch=torch, GET_OPCODE=0x46, PUT_OPCODE=0x45)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), ns)
    calls = []
    context, regions, workspace = object(), [torch.zeros(16, dtype=torch.uint8)], [torch.zeros(1)]

    def submit(ctx, local, ws, opcode):
        assert ctx is context and local == regions and ws is workspace and opcode == 0x46
        calls.append("submit")
        if failure == "submit":
            raise RuntimeError("submit failed")

    def wait(ctx, local, ws):
        assert ctx is context and local == regions and ws is workspace
        calls.append("wait")
        if failure == "wait":
            raise RuntimeError("wait failed")

    monkeypatch.setattr(torch.ops, "kvio_ubc", SimpleNamespace(npu_get_put_batch=submit, npu_send_wait=wait))
    owner = SimpleNamespace(
        _require_open=lambda: None,
        _failure=None,
        _context=context,
        local_regions=regions,
        _workspace_tensors=workspace,
        workspace=SimpleNamespace(error_code=torch.zeros(1, dtype=torch.int32)),
    )
    if failure:
        with pytest.raises(RuntimeError, match="failed"):
            ns["transfer"](owner)
        assert owner.workspace.error_code.item() == -55
        with pytest.raises(RuntimeError, match="poisoned"):
            ns["transfer"](owner)
    else:
        assert ns["transfer"](owner) is owner.workspace.error_code
    assert calls == (["submit"] if failure == "submit" else ["submit", "wait"])


def test_invalid_opcode_never_enters_companion_library():
    path = ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/kvio_urma.py"
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "transfer")
    ns = dict(torch=torch, GET_OPCODE=0x46, PUT_OPCODE=0x45)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), ns)
    with pytest.raises(ValueError, match="semantic operation"):
        ns["transfer"](SimpleNamespace(_require_open=lambda: None), 99)
