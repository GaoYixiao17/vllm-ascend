"""Prepare QKV slices in ND while retaining NZ inputs to fused kernels."""

import importlib.abc
import importlib.machinery
import inspect
import sys
import textwrap

TARGET = "vllm_ascend.attention.sfa_v1"


def patch(module):
    cls = module.AscendSFAImpl
    original = cls._process_weights_for_fused_prolog_v3
    source = textwrap.dedent(inspect.getsource(original))
    before = "fused_weight = self.fused_qkv_a_proj.weight.data"
    assert source.count(before) == 1
    source = source.replace(before, "fused_weight = torch_npu.npu_format_cast(self.fused_qkv_a_proj.weight.data, 2)")
    source = source.replace(
        "weight_uq_qr = self.q_proj.weight.data.contiguous()",
        "weight_uq_qr = torch_npu.npu_format_cast(self.q_proj.weight.data, 2).contiguous()",
    )
    source = source.replace(
        "weight_uq_qr = self.q_proj.weight.data.T.contiguous()",
        "weight_uq_qr = torch_npu.npu_format_cast(self.q_proj.weight.data, 2).T.contiguous()",
    )
    namespace = dict(module.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    cls._process_weights_for_fused_prolog_v3 = namespace[original.__name__]


class Loader(importlib.abc.Loader):
    def __init__(self, base):
        self.base = base

    def create_module(self, spec):
        return self.base.create_module(spec)

    def exec_module(self, module):
        self.base.exec_module(module)
        patch(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.loader:
            spec.loader = Loader(spec.loader)
        return spec


sys.meta_path.insert(0, Finder())
if TARGET in sys.modules:
    patch(sys.modules[TARGET])
