# ruff: noqa: I001, E402
# Import order installs experiment hooks before importing vLLM/NPU modules.
"""Experiment-only enablement of the compiled A5 offload custom operators."""

from dataclasses import replace
import importlib.abc
import importlib.machinery
import sys
import fp8_port  # noqa: F401 - installs import hooks

TARGET = "vllm_ascend.device.hardware_profile"


def patch(module):
    profile = module._CURRENT_HARDWARE_PROFILE
    if profile._device_type.name == "A5":
        capabilities = profile.capabilities | {module.HardwareCapability.RUNTIME_CUSTOM_OPS}
        capabilities -= {module.HardwareCapability.BGMV_SGMV_META_REGISTRATION}
        module._CURRENT_HARDWARE_PROFILE = replace(profile, capabilities=capabilities)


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
