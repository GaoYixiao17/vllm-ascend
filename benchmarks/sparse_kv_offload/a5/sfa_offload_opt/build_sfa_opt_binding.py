import subprocess
from pathlib import Path

import torch
import torch_npu
from torch.utils.cpp_extension import include_paths, library_paths

base = Path("/experiment")
npu = Path(torch_npu.__file__).parent
includes = include_paths() + [
    str(npu / "include"),
    str(npu / "include/third_party/acl/inc"),
    str(npu / "include/torch_npu/csrc/aten"),
    str(npu / "include/torch_npu/csrc/core/npu"),
    "/usr/local/Ascend/cann-9.1.0/include",
    "/experiment/source/csrc",
]
libs = library_paths() + [str(npu / "lib"), "/usr/local/Ascend/cann-9.1.0/lib64"]
cmd = [
    "c++",
    "-std=c++17",
    "-O2",
    "-fPIC",
    "-shared",
    "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
    str(base / "sfa_opt_binding.cpp"),
    "/experiment/source/csrc/aclnn_torch_adapter/NPUBridge.cpp",
    "/experiment/source/csrc/aclnn_torch_adapter/NPUStorageImpl.cpp",
    "-o",
    str(base / "sfa_opt_binding.so"),
]
cmd += (
    ["-I" + p for p in includes]
    + ["-L" + p for p in libs]
    + ["-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_npu", "-lascendcl", "-ldl"]
)
subprocess.run(cmd, check=True)
print("BUILT", base / "sfa_opt_binding.so")
