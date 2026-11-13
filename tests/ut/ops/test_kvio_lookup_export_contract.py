# SPDX-License-Identifier: Apache-2.0
"""CPU integration of the actual Lookup-plan adapter and its optional ABI."""

import ast
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("tokens", [1, 4])
@pytest.mark.parametrize("kvio", [False, True])
@pytest.mark.parametrize("phase", [0, 1, 2])
def test_only_normal_kvio_exports_one_group_shared_miss_plan(tokens, kvio, phase):
    source = ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/dsa_plan_backend.py"
    tree = ast.parse(source.read_text())
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ["DsaAttentionInputs", "DsaPlan"]]
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DsaPlanBackend")
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "_build_npu_lookup_plan")
    rows = 4
    cols = 32
    size = rows * (2048 + 6) + tokens * (2048 + 7 + cols)
    if phase == 2:
        size = (size + 7) // 8 * 8 + tokens * 1048
    ranks = torch.full((tokens, 2048), -999, dtype=torch.int32)
    output = [
        torch.zeros(rows, 2048, dtype=torch.int32),
        torch.zeros(tokens, 2096, dtype=torch.int16),
        torch.zeros(size, dtype=torch.int32),
    ]
    calls = []

    def lookup(*args, **kwargs):
        calls.append((args, kwargs))
        return output + [ranks] if kwargs.get("emit_misses") else output

    # The adapter only submits an operator; there is no device or CPU payload transport here.
    proxy = SimpleNamespace(
        Tensor=torch.Tensor,
        int8=torch.int8,
        float8_e4m3fn=torch.float8_e4m3fn,
        int64=torch.int64,
        int16=torch.int16,
        ops=SimpleNamespace(_C_ascend=SimpleNamespace(dsa_lookup_prepare_plan=lookup)),
    )
    namespace = dict(
        torch=proxy,
        NamedTuple=NamedTuple,
        dataclass=dataclass,
        field=field,
        DsaLookupState=object,
        DSA_LOOKUP_NORMAL=0,
        DSA_LOOKUP_RECONCILE=2,
        DSA_TOPK=2048,
        DSA_COMPACT_PLAN_CONTROL_OFFSET=2080,
        get_forward_context=lambda: SimpleNamespace(capturing=False),
        is_mtp_layer=lambda *_: False,
        cdiv=lambda x, y: (x + y - 1) // y,
    )
    exec(compile(ast.Module(body=classes + [method], type_ignores=[]), str(source), "exec"), namespace)
    state = SimpleNamespace(index=object(), reverse=object(), free_slots=object(), free_head=object())
    waited = []
    backend = SimpleNamespace(
        kvio_miss_export=kvio,
        npu_layer_groups={"leader": ("leader", "follower")},
        npu_request_pools={"r": 0},
        max_num_topk_rows=4,
        npu_width=4,
        npu_pool_capacity=1,
        npu_states={"leader": state},
        npu_cache_stride=16768,
        model_config=SimpleNamespace(hf_text_config=object()),
        npu_fused_block_status=torch.empty(4),
        topk_buffers_k=[torch.empty(1, dtype=torch.bfloat16)],
        npu_block_table=torch.empty(tokens, 32),
        _wait_for_state=lambda s: waited.append(s),
    )
    plan = namespace["_build_npu_lookup_plan"](
        backend,
        "leader",
        torch.zeros(tokens, 2048, dtype=torch.int32),
        torch.tensor([tokens], dtype=torch.int32),
        torch.tensor([1]),
        torch.tensor([65536 + tokens]),
        torch.zeros(1, cols, dtype=torch.int32),
        phase,
    )
    assert waited == [state]
    assert calls[0][1] == ({"emit_misses": True} if kvio and phase == 0 else {})
    assert plan.miss_ranks is (ranks if kvio and phase == 0 else None)
    assert plan.group == ("leader", "follower")
    assert plan.topk.shape == (tokens, 2048)
