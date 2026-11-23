#!/usr/bin/env bash
set -euo pipefail
cann="${1:?usage: build.sh CANN_ROOT BUILD_DIR}"
build="${2:?BUILD_DIR}"
src="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$build"
g++ -std=c++17 -Wall -Wextra -Werror "$src/endpoint_test.cpp" -o "$build/endpoint_test"
"$build/endpoint_test"
g++ -std=c++17 -Wall -Wextra -Werror "$src/allocation_registry_test.cpp" -o "$build/allocation_registry_test"
"$build/allocation_registry_test"
g++ -std=c++17 -Wall -Wextra -Werror "$src/block_put_test.cpp" -o "$build/block_put_test"
"$build/block_put_test"
g++ -std=c++17 -Wall -Wextra -Werror "$src/gather_test.cpp" -o "$build/gather_test"
"$build/gather_test"
g++ -std=c++17 -Wall -Wextra -Werror "$src/async_queue_test.cpp" -o "$build/async_queue_test"
"$build/async_queue_test"
g++ -std=c++17 -Wall -Wextra -Werror "$src/gather_wqe_test.cpp" -o "$build/gather_wqe_test"
"$build/gather_wqe_test"
network="$cann/aarch64-linux/asc/impl/adv_api/detail/hccl/cc/src/aicpu_kfc/platform/hccp/inc/network"
# URMA UMDK headers: default is the openEuler UMDK install location; URMA_INC
# overrides it for machines where the stack lives elsewhere (build_env.sh
# resolves it and passes it through).
urma_inc="${URMA_INC:-/usr/include/ub/umdk/urma}"
g++ -std=c++17 -O2 -Wall -Wextra -fPIC -shared -I"$network" -I"$cann/include" \
  -I"$cann/aarch64-linux/pkg_inc/aicpu" -I"$cann/aarch64-linux/pkg_inc" \
  -I"$cann/aarch64-linux/pkg_inc/runtime" -I"$urma_inc" \
  "$src/runtime.cpp" -L"$cann/lib64" -lascendcl -lruntime -lra -ltsdclient \
  -Wl,-rpath,"$cann/lib64" -o "$build/libkvio_urma.so"
"$cann/tools/bisheng_compiler/bin/bisheng" -xcce -std=c++17 -O2 --cce-aicore-only \
  --cce-aicore-arch=dav-c310-vec -I"$cann/aarch64-linux/asc" \
  -I"$cann/aarch64-linux/asc/include" -I"$cann/aarch64-linux/asc/include/basic_api" \
  -I"$cann/aarch64-linux/asc/include/adv_api" \
  -I"$cann/aarch64-linux/ascendc/include/highlevel_api" -c "$src/kernel.cpp" -o "$build/kernel.o"
echo NATIVE_URMA_BUILD_PASS
