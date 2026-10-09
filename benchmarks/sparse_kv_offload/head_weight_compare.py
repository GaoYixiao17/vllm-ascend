# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Compare MTP lm_head in chunks without intercepting Host-pool initialization."""

import importlib.abc
import importlib.machinery
import inspect
import sys
import textwrap

PROPOSER_TARGET = "vllm_ascend.spec_decode.llm_base_proposer"


def chunked_head_equal(left, right):
    import torch

    if left.shape != right.shape:
        return False
    if left.ndim != 2:
        return torch.equal(left, right)
    print("DSA_CHUNKED_LM_HEAD_COMPARE", tuple(left.shape), str(left.dtype), flush=True)
    return all(
        torch.equal(left[start : start + 256], right[start : start + 256]) for start in range(0, left.shape[0], 256)
    )


def patch_proposer(module):
    cls = module.AscendSpecDecodeBaseProposer
    source = textwrap.dedent(inspect.getsource(cls._maybe_share_lm_head))
    assert source.count("torch.equal(") == 1
    source = source.replace("torch.equal(", "_matrix_chunked_head_equal(")
    namespace = dict(module.__dict__)
    namespace["_matrix_chunked_head_equal"] = chunked_head_equal
    exec(compile(source, __file__, "exec"), namespace)
    cls._maybe_share_lm_head = namespace["_maybe_share_lm_head"]


class Loader(importlib.abc.Loader):
    def __init__(self, base):
        self.base = base

    def create_module(self, spec):
        return self.base.create_module(spec)

    def exec_module(self, module):
        self.base.exec_module(module)
        patch_proposer(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != PROPOSER_TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.loader:
            spec.loader = Loader(spec.loader)
        return spec


def install():
    sys.meta_path.insert(0, Finder())
    if PROPOSER_TARGET in sys.modules:
        patch_proposer(sys.modules[PROPOSER_TARGET])
