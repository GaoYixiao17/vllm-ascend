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
# URMA UMDK location: explicit URMA_INC/URMA_LIB win; otherwise resolved from
# common install paths before first use (see resolve_urma).
urma_inc=""
urma_lib=""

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
  URMA_INC       URMA UMDK header directory. Auto-discovered from common paths
                 (/usr/include/ub/umdk/urma, ...) when unset.
  URMA_LIB       URMA UMDK library directory. Auto-discovered when unset.
EOF
}

die() { echo "ERROR: $*" >&2; exit 2; }
note() { echo "== $*"; }

urma_missing() {
    cat >&2 <<'EOF'
ERROR: URMA UMDK development files not found.

Probed header paths: /usr/include/ub/umdk/urma, /usr/local/include/ub/umdk/urma,
                     /usr/include/urma
Probed library paths: /usr/lib64, /usr/local/lib64, /usr/local/lib, /usr/lib

Fix options:
  1. install the URMA UMDK devel package (openEuler umdk: headers under
     /usr/include/ub/umdk/urma plus /usr/lib64/liburma.so)
  2. point URMA_INC/URMA_LIB at existing files, e.g. against a umdk source
     checkout: URMA_INC=<umdk>/src/urma/lib/urma/core/include
               URMA_LIB=<directory containing liburma.so>
EOF
    exit 2
}

# Resolve urma_inc/urma_lib. Explicit URMA_INC/URMA_LIB must be valid (a wrong
# explicit path is a user error worth dying on); unset values fall back to
# probing the standard install locations. Returns 1 when headers are missing.
resolve_urma() {
    if [ -n "${URMA_INC:-}" ]; then
        [ -f "$URMA_INC/urma_api.h" ] || die "URMA_INC=$URMA_INC contains no urma_api.h"
        urma_inc="$URMA_INC"
    else
        local d
        for d in /usr/include/ub/umdk/urma /usr/local/include/ub/umdk/urma /usr/include/urma; do
            if [ -f "$d/urma_api.h" ]; then urma_inc="$d"; break; fi
        done
    fi
    if [ -n "${URMA_LIB:-}" ]; then
        [ -e "$URMA_LIB/liburma.so" ] || [ -e "$URMA_LIB/liburma.so.1" ] ||
            die "URMA_LIB=$URMA_LIB contains no liburma.so"
        urma_lib="$URMA_LIB"
    else
        local d
        for d in /usr/lib64 /usr/local/lib64 /usr/local/lib /usr/lib; do
            if [ -e "$d/liburma.so" ] || [ -e "$d/liburma.so.1" ]; then urma_lib="$d"; break; fi
        done
    fi
    [ -n "$urma_inc" ]
}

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

# ------------------------------------- extras (run before the native tier)
# The extras have lighter prerequisites than the native artifacts and do not
# depend on them; running them first means a missing CANN/bisheng/URMA
# prerequisite cannot block the wheel or the server binary.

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
    resolve_urma || urma_missing
    # host_server links -lurma: an empty urma_lib would turn -L into a silent
    # consumer of the next argument, so require the library explicitly.
    [ -n "$urma_lib" ] || urma_missing
    note "server: building smoke host_server (urma: $urma_inc $urma_lib; extended-import capable liburma required for RTP)"
    gcc -O2 -Wall -Wextra -Werror -I"$urma_inc" \
        "$repo/benchmarks/ub_kvio_minimal/host_server.c" \
        -L"$urma_lib" -lurma -o "$out/host_server"
    note "host_server written to $out"
fi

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
    resolve_urma || urma_missing
    [ -d "$cann/lib64" ] || die "$cann/lib64 missing; is this a complete CANN toolkit root?"
    note "native: CANN=$cann urma_inc=$urma_inc"
    # build.sh re-runs the CPU contract tests before the native artifacts; the
    # double run is cheap and keeps build.sh the single source of truth. URMA
    # include location passes through the environment; build.sh keeps its own
    # default when URMA_INC is unset.
    URMA_INC="$urma_inc" bash "$src/build.sh" "$cann" "$out"
    note "NATIVE_URMA_BUILD_PASS"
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
