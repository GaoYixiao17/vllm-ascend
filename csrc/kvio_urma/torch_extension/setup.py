# SPDX-License-Identifier: Apache-2.0
"""Build in the target torch/torch_npu/CANN environment, without JIT at runtime."""

import os
from pathlib import Path

import torch_npu
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

root = Path(__file__).resolve().parent
npu = Path(torch_npu.__file__).resolve().parent
cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))

setup(
    name="kvio-ubc",
    version="0.1.0",
    description="NPU UBC KV transport companion library",
    py_modules=["ubc_kv_ops"],
    package_dir={"": str(root)},
    ext_modules=[
        CppExtension(
            "ubc_kvio_ext",
            sources=[str(root / "binding.cpp")],
            include_dirs=[str(npu / "include"), str(cann / "include")],
            library_dirs=[str(npu / "lib"), str(cann / "lib64")],
            libraries=["torch_npu", "ascendcl", "dl"],
            extra_compile_args=["-O2", "-g0", "-std=c++17"],
            extra_link_args=[f"-Wl,-rpath,{npu / 'lib'}", f"-Wl,-rpath,{cann / 'lib64'}"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
