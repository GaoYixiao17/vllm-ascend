# SPDX-License-Identifier: Apache-2.0
"""Execute real C++ wrapper/meta checks on CPU; replace only the device launch.

This catches the packed-FP8 dispatch regression without claiming kernel accuracy.
The A5 integration test must still exercise the matching OPP with mapped memory.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from torch.utils.cpp_extension import include_paths, library_paths

ROOT = Path(__file__).resolve().parents[3]


def test_packed_e4m3_wrapper_and_meta_contract(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("C++ compiler required for the real wrapper/meta CPU contract")
    meta = (ROOT / "csrc/torch_binding_meta.cpp").read_text()
    start = meta.index("at::Tensor sfa_offload_meta(")
    meta = meta[start : meta.index("\nat::Tensor npu_fused_sparse_attention_overlap_meta(", start)]
    wrapper = (ROOT / "csrc/attention/sfa_offload/sfa_offload_torch_adpt.h").read_text()
    wrapper = wrapper[wrapper.index("inline at::Tensor sfa_offload(") : wrapper.index("} // namespace vllm_ascend")]
    source = (
        r"""
#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <iostream>
#include <limits>
// Test-only: all host validation/output allocation runs, no ACL/NPU launch.
#define EXEC_NPU_CMD(...) ((void)0)
#include "attention/sfa_offload/sfa_offload_c8/sfa_offload_c8_torch_adpt.h"
namespace vllm_ascend {
template <typename... Args> at::Tensor npu_sfa_offload_c16(Args&&...) {
    throw std::runtime_error("packed input incorrectly dispatched to C16");
}
"""
        + wrapper
        + meta
        + r"""
}
int main() {
    for (auto query_dtype : {at::kHalf, at::kBFloat16}) {
      for (auto cache_dtype : {at::kChar, at::kFloat8_e4m3fn, at::kFloat8_e5m2, at::kByte}) {
        for (int64_t width : {656, 655}) {
        for (int64_t control : {2080, 16384}) {
          auto query = at::empty({2, 16, 576}, at::TensorOptions().dtype(query_dtype));
          auto cache = at::empty({2, 128, width}, at::TensorOptions().dtype(cache_dtype));
          auto host = at::empty_like(cache);
          auto topk = at::zeros({2, 2048}, at::TensorOptions().dtype(at::kInt));
          auto plan = at::zeros({2, 1, control + 16}, at::TensorOptions().dtype(at::kShort));
          auto table = at::zeros({2, 1}, at::TensorOptions().dtype(at::kInt));
          auto lengths = at::ones({2}, at::TensorOptions().dtype(at::kInt));
          auto resident = topk.unsqueeze(1);
          bool supported = width == 656 && (cache_dtype == at::kChar || cache_dtype == at::kFloat8_e4m3fn);
          for (int kind = 0; kind < 3; ++kind) {
            bool accepted = false;
            try {
              at::Tensor output;
              if (kind == 0) {
                output = vllm_ascend::sfa_offload(query, cache, host, topk, plan, table, table, table,
                    lengths, lengths, lengths, 0.1, c10::nullopt, c10::nullopt, c10::nullopt,
                    resident, lengths, control, 4);
              } else if (kind == 1) {
                output = vllm_ascend::sfa_offload_meta(query, cache, host, topk, plan, table, table, table,
                    lengths, lengths, lengths, 0.1, c10::nullopt, c10::nullopt, c10::nullopt,
                    resident, lengths, control, 4);
              } else {
                auto key = cache.unsqueeze(2);
                output = std::get<0>(vllm_ascend::npu_sfa_offload_c8(query, key, key, resident,
                    0.1, 2, 2, c10::nullopt, c10::nullopt, table, lengths, lengths, 1,
                    "TND", "PA_BSND", 3, INT64_MAX, INT64_MAX, 2, 1, 128, 64, false,
                    topk, plan, table, lengths, reinterpret_cast<int64_t>(host.data_ptr()), 2, control, 4));
              }
              TORCH_CHECK(output.sizes() == at::IntArrayRef({4, 16, 512}));
              TORCH_CHECK(output.scalar_type() == query_dtype);
              accepted = true;
            } catch (const c10::Error&) {}
            if (accepted != supported) {
              std::cerr << "dtype dispatch mismatch kind=" << kind << " dtype=" << cache_dtype << "\n";
              return 1;
            }
          }
        }
        }
      }
    }
    std::cout << "PASS 96 real wrapper/meta cases: INT8/E4M3FN accepted, E5M2/UINT8 rejected\n";
}
"""
    )
    cpp = tmp_path / "contract.cpp"
    exe = tmp_path / "contract"
    cpp.write_text(source)
    command = [compiler, "-std=c++17", "-O0", str(cpp), "-o", str(exe)]
    command += ["-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI))]
    command += ["-I" + p for p in [*include_paths(), str(ROOT / "csrc")]]
    command += ["-L" + p for p in library_paths()]
    command += ["-Wl,-rpath," + p for p in library_paths()]
    command += ["-ltorch_cpu", "-lc10"]
    subprocess.run(command, check=True, capture_output=True, text=True)
    result = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "PASS 96 real wrapper/meta cases" in result.stdout
