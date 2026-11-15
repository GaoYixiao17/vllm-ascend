# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for checkpoint-owned MTP embeddings and target fallback."""

import ast
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]


def method(path, cls_name, method_name):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)


@pytest.mark.parametrize("embedding_loaded", [False, True])
@pytest.mark.parametrize("embedding_offered", [False, True])
def test_ownership_uses_successful_loader_result_not_module_or_offered_key(embedding_loaded, embedding_offered):
    path = ROOT / "vllm_ascend/models/deepseek_mtp.py"
    loaded = {"model.embed_tokens.weight"} if embedding_loaded else set()
    head_checks = []

    class Loader:
        def load_weights(self, weights):
            list(weights)
            return loaded

    class Mapper:
        def __init__(self, **kwargs):
            pass

        def apply(self, weights):
            return weights

    node = method(path, "AscendDeepSeekMTP", "load_weights")
    cls = ast.ClassDef(
        name="Draft",
        bases=[ast.Name(id="Loader", ctx=ast.Load())],
        keywords=[],
        body=[node],
        decorator_list=[],
    )
    namespace = dict(Loader=Loader, WeightsMapper=Mapper, Iterable=Iterable, torch=torch)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), namespace)
    draft = namespace["Draft"]()
    draft.quant_config = None
    draft.config = SimpleNamespace(num_hidden_layers=78)
    draft.model = SimpleNamespace(embed_tokens=nn.Embedding(4, 2))
    draft._maybe_set_own_lm_head = head_checks.append
    offered = [("model.layers.78.embed_tokens.weight", torch.ones(4, 2))] if embedding_offered else []
    assert draft.load_weights(iter(offered)) is loaded
    assert draft.has_own_embed_tokens is embedding_loaded
    assert head_checks == [loaded]


@pytest.mark.parametrize("ownership", [True, False, None])
@pytest.mark.parametrize("compress", [False, True])
def test_loaded_embedding_retained_missing_or_legacy_embedding_uses_target_fallback(ownership, compress):
    path = ROOT / "vllm_ascend/spec_decode/llm_base_proposer.py"
    node = method(path, "AscendSpecDecodeBaseProposer", "_maybe_share_embeddings")
    namespace = dict(
        nn=nn,
        torch=torch,
        get_pp_group=lambda: SimpleNamespace(world_size=1),
        logger=SimpleNamespace(info=lambda *args: None),
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    own_embedding, target_embedding = nn.Embedding(4, 2), nn.Embedding(4, 2)
    own_embedding.weight.data.fill_(3)
    target_embedding.weight.data.fill_(7)
    draft = SimpleNamespace(model=SimpleNamespace(embed_tokens=own_embedding))
    if ownership is not None:
        draft.has_own_embed_tokens = ownership
    proposer = SimpleNamespace(method="mtp", use_compress=compress, model=draft)
    target = SimpleNamespace(model=SimpleNamespace(embed_tokens=target_embedding))
    namespace["_maybe_share_embeddings"](proposer, target)
    retained = compress or ownership is True
    assert draft.model.embed_tokens is (own_embedding if retained else target_embedding)
    assert torch.all(draft.model.embed_tokens.weight == (3 if retained else 7))
    assert torch.all(target_embedding.weight == 7)
