# ruff: noqa: I001, E402
# Import order installs experiment hooks before importing vLLM/NPU modules.
"""Experiment-only enablement of the compiled A5 offload custom operators."""

from dataclasses import replace
import importlib.abc
import importlib.machinery
import sys


TARGET = "vllm_ascend.device.hardware_profile"
UTILS_TARGET = "vllm_ascend.utils"


def patch(module):
    profile = module._CURRENT_HARDWARE_PROFILE
    if profile._device_type.name == "A5":
        capabilities = profile.capabilities | {module.HardwareCapability.RUNTIME_CUSTOM_OPS}
        capabilities -= {module.HardwareCapability.BGMV_SGMV_META_REGISTRATION}
        module._CURRENT_HARDWARE_PROFILE = replace(profile, capabilities=capabilities)


def patch_utils(module):
    if getattr(module, "_a5_replay_vendor_pinned", False):
        return
    original = module.bootstrap_custom_op_env
    paths = sys.modules.get("benchmark_paths")
    vendors = getattr(paths, "OPP_PATHS", ())
    if not vendors:
        return
    vendor = vendors[0]

    def bootstrap_custom_op_env(*, include_vendor_lib=False):
        original(include_vendor_lib=include_vendor_lib)
        # Package bootstrap prepends a different, incompatible DsaMaintain API.
        # Keep the exact validated replay vendor first, without editing utils.py.
        entries = [p for p in module.os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":") if p and p not in vendors]
        module.os.environ["ASCEND_CUSTOM_OPP_PATH"] = ":".join(list(vendors) + entries)
        if include_vendor_lib:
            library = vendor + "/op_api/lib"
            entries = [p for p in module.os.environ.get("LD_LIBRARY_PATH", "").split(":") if p and p != library]
            module.os.environ["LD_LIBRARY_PATH"] = ":".join([library] + entries)

    module.bootstrap_custom_op_env = bootstrap_custom_op_env
    module._a5_replay_vendor_pinned = True


class Loader(importlib.abc.Loader):
    def __init__(self, base):
        self.base = base

    def create_module(self, spec):
        return self.base.create_module(spec)

    def exec_module(self, module):
        self.base.exec_module(module)
        patch_utils(module) if module.__name__ == UTILS_TARGET else patch(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (TARGET, UTILS_TARGET):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.loader:
            spec.loader = Loader(spec.loader)
        return spec


sys.meta_path.insert(0, Finder())
if TARGET in sys.modules:
    patch(sys.modules[TARGET])

if UTILS_TARGET in sys.modules:
    patch_utils(sys.modules[UTILS_TARGET])
