"""Build the original binding with its CPU-only offload helpers on A5."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from sysconfig import get_paths

import pybind11
import torch_npu

original = Path("/vllm-workspace/vllm-ascend")
root = Path("/workspace/mxfp4-offload")
source = root / "binding-source"
source.mkdir(exist_ok=True)

shutil.copytree(
    original / "csrc", source / "csrc", dirs_exist_ok=True, symlinks=True, ignore=shutil.ignore_patterns("build")
)
header = source / "csrc/attention/sfa_offload/sfa_offload_torch_adpt.h"
text = header.read_text()
needle = "if (kv_cache.scalar_type() == at::kChar) {"
assert text.count(needle) == 1
header.write_text(
    text.replace(
        needle, "if (kv_cache.scalar_type() == at::kChar || kv_cache.scalar_type() == at::ScalarType::Float8_e4m3fn) {"
    )
)
header = source / "csrc/attention/sfa_offload/sfa_offload_c8/sfa_offload_c8_torch_adpt.h"
text = header.read_text()
needle = "key.scalar_type() == at::kChar && key.is_contiguous()"
assert text.count(needle) == 1
header.write_text(
    text.replace(
        needle,
        "(key.scalar_type() == at::kChar || key.scalar_type() == at::ScalarType::Float8_e4m3fn) && key.is_contiguous()",
    )
)
for name in ("cmake",):
    link = source / name
    if not link.exists():
        link.symlink_to(original / name, target_is_directory=True)
cmake = (original / "CMakeLists.txt").read_text()
assert cmake.count('if(SOC_VERSION MATCHES "ascend910_93.*")') == 2
cmake = cmake.replace('if(SOC_VERSION MATCHES "ascend910_93.*")', 'if(SOC_VERSION MATCHES "ascend910_93.*|ascend950")')
(source / "CMakeLists.txt").write_text(cmake)
args = [
    "cmake",
    "-S",
    str(source),
    "-B",
    str(root / "binding-build"),
    "-DCMAKE_BUILD_TYPE=Release",
    "-DSOC_VERSION=ascend950",
    f"-DPYTHON_EXECUTABLE={sys.executable}",
    f"-DPYTHON_INCLUDE_PATH={get_paths()['include']}",
    f"-DTORCH_NPU_PATH={Path(torch_npu.__file__).parent}",
    f"-DCMAKE_PREFIX_PATH={pybind11.get_cmake_dir()}",
    f"-DCMAKE_INSTALL_PREFIX={root / 'binding'}",
    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
]
args[args.index("-DSOC_VERSION=ascend950")] = "-DSOC_VERSION=ascend950dt_9582"
args.append(f"-DASCEND_HOME_PATH={os.environ['ASCEND_HOME_PATH']}")
subprocess.run(args, check=True)
subprocess.run(["cmake", "--build", str(root / "binding-build"), "--target", "vllm_ascend_C", "-j", "4"], check=True)
subprocess.run(["cmake", "--install", str(root / "binding-build")], check=True)
