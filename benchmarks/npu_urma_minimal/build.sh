#!/usr/bin/env bash
set -euo pipefail
cann="${1:?usage: build.sh CANN_ROOT [BUILD_DIR]}"
src="$(cd "$(dirname "$0")" && pwd)"
build="${2:-$src/build}"
mkdir -p "$build"
network="$cann/aarch64-linux/asc/impl/adv_api/detail/hccl/cc/src/aicpu_kfc/platform/hccp/inc/network"
g++ -std=c++17 -Wall -Wextra -fPIC -shared -I"$network" -I"$cann/include" \
    "$src/ra_audit.cpp" -o "$build/ra_audit.so"
g++ -std=c++17 -Wall -Wextra -Werror "$src/wire_test.cpp" -o "$build/wire_test"
"$build/wire_test"
g++ -std=c++17 -Wall -Wextra -I"$network" -I"$cann/include" \
    -I"$cann/aarch64-linux/pkg_inc/aicpu" -I"$cann/aarch64-linux/pkg_inc" \
    -I/usr/include/ub/umdk/urma \
    -I"$cann/aarch64-linux/pkg_inc/runtime" \
    "$src/ra_probe.cpp" "$src/client.cpp" -L"$cann/lib64" -lascendcl -lruntime -lra -ltsdclient \
    -Wl,-rpath,"$cann/lib64" -o "$build/ra_probe"
"$cann/tools/bisheng_compiler/bin/bisheng" -xcce -std=c++17 -O2 --cce-aicore-only \
    --cce-aicore-arch=dav-c310-vec \
    -I"$cann/aarch64-linux/asc" -I"$cann/aarch64-linux/asc/include" \
    -I"$cann/aarch64-linux/asc/include/basic_api" \
    -I"$cann/aarch64-linux/asc/include/adv_api" \
    -I"$cann/aarch64-linux/ascendc/include/highlevel_api" \
    -c "$src/kernel.cpp" -o "$build/kernel.o"
echo 'BUILD_PASS (wire contract tested; NPU kernel not executed)'
