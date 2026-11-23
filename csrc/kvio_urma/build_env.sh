#!/usr/bin/env bash
# Tiered build and validation driver for the native KVIO URMA backend.
#
# build.sh stays the canonical full build: CPU contract tests, then
# libkvio_urma.so, then kernel.o through the bisheng CCE compiler. It needs a
# complete A5 toolchain up front. This wrapper adds environment discovery and
# tiers so one entry point serves three situations:
#
#   1. any Linux with g++ (x86 or aarch64, no CANN): CPU contract tier
#   2. the A5 target host with CANN + bisheng + URMA devel: full native tier
#   3. optional extras: torch companion wheel, smoke-test host_server
#
# Usage:
#   bash csrc/kvio_urma/build_env.sh [--tier cpu|native] [--out DIR]
#        [--with-wheel] [--with-server] [CANN_ROOT]
#
# CANN_ROOT resolution order: positional argument, $ASCEND_HOME_PATH,
# /usr/local/Ascend/ascend-toolkit/latest. The output directory defaults to
# $HOME/kvio-build so build artifacts never land inside the repository.

set -euo pipefail

src="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$src/../.." && pwd)"
tier="native"
with_wheel=0
with_server=0
out="${HOME:-/tmp}/kvio-build"
cann=""
urma_inc="${URMA_INC:-/usr/include/ub/umdk/urma}"
urma_lib="${URMA_LIB:-/usr/lib64}"

usage() {
    cat <<'EOF'
Usage: build_env.sh [--tier cpu|native] [--out DIR] [--with-wheel]
                    [--with-server] [CANN_ROOT]

Tiers:
  cpu      Compile and run the CPU contract tests only. Needs g++ and nothing
           else; works on x86 Linux without CANN.
  native   Full build: CPU contract tests, libkvio_urma.so and kernel.o.
           Needs aarch64, a full CANN toolkit (bisheng CCE included) and the
           URMA UMDK devel headers. Defaults to tier "native".

Options:
  --with-wheel   Also build the kvio-ubc torch companion wheel (needs a
                 python with torch and torch_npu installed).
  --with-server  Also build the smoke-test host_server binary (needs gcc and
                 the URMA UMDK library).
  --out DIR      Output directory. Default: $HOME/kvio-build.
  CANN_ROOT      CANN toolkit root, e.g. /usr/local/Ascend/cann-9.1.0. Falls
                 back to $ASCEND_HOME_PATH, then the standard toolkit path.

Environment:
  URMA_INC       URMA UMDK header directory. Default: /usr/include/ub/umdk/urma
  URMA_LIB       URMA UMDK library directory. Default: /usr/lib64
EOF
}

die() { echo "ERROR: $*" >&2; exit 2; }
note() { echo "== $*"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --tier) tier="${2:?--tier needs a value}"; shift 2 ;;
        --out) out="${2:?--out needs a value}"; shift 2 ;;
        --with-wheel) with_wheel=1; shift ;;
        --with-server) with_server=1; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) die "unknown option: $1 (see --help)" ;;
        *) [ -z "$cann" ] || die "unexpected extra argument: $1"; cann="$1"; shift ;;
    esac
done
case "$tier" in cpu|native) ;; *) die "--tier must be cpu or native, got: $tier" ;; esac

command -v g++ >/dev/null 2>&1 || die "g++ not found (dnf install gcc-c++ / apt install g++)"
mkdir -p "$out"

note "arch=$(uname -m) src=$src out=$out tier=$tier"

# ---------------------------------------------------------------- cpu tier
cpu_contract_tests=(
    endpoint_test
    allocation_registry_test
    block_put_test
    gather_test
    async_queue_test
    gather_wqe_test
)
for t in "${cpu_contract_tests[@]}"; do
    note "cpu contract: $t"
    g++ -std=c++17 -Wall -Wextra -Werror "$src/$t.cpp" -o "$out/$t"
    "$out/$t"
done
note "CPU_CONTRACT_PASS (${#cpu_contract_tests[@]} binaries)"

# ------------------------------------------------------------- native tier
if [ "$tier" = "native" ]; then
    [ "$(uname -m)" = "aarch64" ] || die "kernel.o needs the aarch64 bisheng compiler; on non-aarch64 hosts use --tier cpu"
    if [ -z "$cann" ]; then
        if [ -n "${ASCEND_HOME_PATH:-}" ]; then
            cann="$ASCEND_HOME_PATH"
        else
            cann="/usr/local/Ascend/ascend-toolkit/latest"
        fi
    fi
    [ -d "$cann" ] || die "CANN root not found: $cann (pass CANN_ROOT or source ascend-toolkit/set_env.sh)"
    [ -x "$cann/tools/bisheng_compiler/bin/bisheng" ] ||
        die "bisheng CCE compiler not found under $cann (full toolkit install required for kernel.o)"
    [ -f "$urma_inc/urma_api.h" ] ||
        die "URMA UMDK headers not found at $urma_inc (install urma devel or set URMA_INC)"
    [ -d "$cann/lib64" ] || die "$cann/lib64 missing; is this a complete CANN toolkit root?"
    note "native: CANN=$cann urma_inc=$urma_inc"
    # build.sh re-runs the CPU contract tests before the native artifacts; the
    # double run is cheap and keeps build.sh the single source of truth.
    bash "$src/build.sh" "$cann" "$out"
    note "NATIVE_URMA_BUILD_PASS"
fi

# ------------------------------------------------------------------- wheel
if [ "$with_wheel" = 1 ]; then
    command -v python3 >/dev/null 2>&1 || die "python3 not found for --with-wheel"
    python3 -c "import torch, torch_npu" ||
        die "--with-wheel needs torch and torch_npu importable in this python"
    note "wheel: building kvio-ubc companion"
    (cd "$repo" && python3 -m pip wheel --no-deps --no-build-isolation \
        "$src/torch_extension" -w "$out")
    note "wheel written to $out"
fi

# ------------------------------------------------------------------ server
if [ "$with_server" = 1 ]; then
    command -v gcc >/dev/null 2>&1 || die "gcc not found for --with-server"
    [ -f "$urma_inc/urma_api.h" ] ||
        die "URMA UMDK headers not found at $urma_inc (install urma devel or set URMA_INC)"
    [ -e "$urma_lib/liburma.so" ] || [ -e "$urma_lib/liburma.so.1" ] ||
        die "liburma not found in $urma_lib (install urma or set URMA_LIB)"
    note "server: building smoke host_server (extended-import capable liburma required for RTP)"
    gcc -O2 -Wall -Wextra -Werror -I"$urma_inc" \
        "$repo/benchmarks/ub_kvio_minimal/host_server.c" \
        -L"$urma_lib" -lurma -o "$out/host_server"
    note "host_server written to $out"
fi

# ---------------------------------------------------------------- summary
note "artifacts in $out:"
ls -l "$out" | tail -n +2
if [ "$tier" = "native" ]; then
    cat <<EOF

Next steps (UB-C smoke, see benchmarks/ub_kvio_minimal/README.md):
  client: npu_client.py with kvio_urma_library=$out/libkvio_urma.so \\
          kvio_urma_kernel=$out/kernel.o
EOF
    if [ "$with_server" = 1 ]; then
        cat <<EOF
  server: $out/host_server <urma-device> <bind-ip> <port> endpoint.yaml
EOF
    fi
    cat <<'EOF'

UB-G variant: set UMC_JETTY_TP=rtp on both sides, and UMC_PEER_EID=<client
ipv6 eid> on the server so the endpoint file carries peer_tp_handle.
EOF
fi
