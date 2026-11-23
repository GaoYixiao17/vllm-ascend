// SPDX-License-Identifier: Apache-2.0
// Compatibility import for existing deployment scripts. The main extension
// owns context and operator registration, including the URMA Gather overload.
#include <pybind11/pybind11.h>
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  pybind11::module_::import("vllm_ascend.vllm_ascend_C");
  m.attr("abi_version") = 1;
}
