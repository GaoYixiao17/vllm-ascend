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
  URMA_INC       URMA UMDK header directory. Auto-discovered when unset
                 (standard prefixes, the ldconfig cache, then a bounded scan
                 of /usr /usr/local /opt $HOME and $UMDK_ROOT).
  URMA_LIB       URMA UMDK library directory. Auto-discovered when unset.
  UMDK_ROOT      Optional umdk source checkout root, e.g. a clone of
                 openeuler-umdk; its src/urma/lib/urma/core/include headers
                 and build outputs are probed automatically.
EOF
}

die() { echo "ERROR: $*" >&2; exit 2; }
note() { echo "== $*"; }

urma_missing() {
    {
        echo "ERROR: URMA UMDK ${urma_inc:+headers found at $urma_inc, but the }development files were not located."
        echo
        echo "Auto-detection covered: standard prefixes (/usr, /usr/local), the"
        echo "ldconfig cache, and a bounded scan of /usr /usr/local /opt \$HOME"
        if [ -n "${UMDK_ROOT:-}" ]; then
            echo "and \$UMDK_ROOT ($UMDK_ROOT)."
        else
            echo "(UMDK_ROOT was not set)."
        fi
        echo
        echo "Fix options:"
        echo "  1. install the URMA UMDK devel package (openEuler umdk: headers under"
        echo "     /usr/include/ub/umdk/urma plus /usr/lib64/liburma.so)"
        echo "  2. set URMA_INC/URMA_LIB to existing paths, e.g. against a umdk source"
        echo "     checkout: URMA_INC=<umdk>/src/urma/lib/urma/core/include"
        echo "               URMA_LIB=<directory containing liburma.so>"
        echo "  3. if only a runtime liburma.so.1 exists, set URMA_LIB to its directory:"
        echo "     the server links the soname file directly (no devel symlink needed)"
        echo "  4. point UMDK_ROOT at a umdk source checkout and re-run"
    } >&2
    exit 2
}

# Bounded filesystem scan shared by the probes: only the usual install roots,
# depth-limited and timeout-guarded so a giant NFS tree cannot hang the build.
# The || true guards matter: head closing the pipe SIGPIPEs find (141) and a
# timeout kill (124) would otherwise abort the whole script under pipefail.
scan_urma_file() {  # $1 = file name, prints the first hit path (or nothing)
    local roots=() root
    for root in /usr /usr/local /opt "${HOME:-}" "${UMDK_ROOT:-}"; do
        [ -n "$root" ] && [ -d "$root" ] && roots+=("$root")
    done
    [ "${#roots[@]}" -gt 0 ] || return 0
    if command -v timeout >/dev/null 2>&1; then
        timeout 90 find "${roots[@]}" -maxdepth 8 -name "$1" -type f 2>/dev/null | head -n 1 || true
    else
        find "${roots[@]}" -maxdepth 8 -name "$1" -type f 2>/dev/null | head -n 1 || true
    fi
    return 0
}

probe_urma_inc() {  # prints the URMA header directory (or nothing)
    local d prefix lib_path hit
    for d in /usr/include/ub/umdk/urma /usr/local/include/ub/umdk/urma /usr/include/urma; do
        if [ -f "$d/urma_api.h" ]; then echo "$d"; return 0; fi
    done
    # ldconfig points at the installed library; its install prefix often
    # carries the headers, and umdk source checkouts keep them under
    # src/urma/lib/urma/core/include.
    while IFS= read -r lib_path; do
        [ -n "$lib_path" ] || continue
        prefix="${lib_path%/*/*}"
        for d in "$prefix/include/ub/umdk/urma" "$prefix/include" \
                 "$prefix/src/urma/lib/urma/core/include"; do
            if [ -f "$d/urma_api.h" ]; then echo "$d"; return 0; fi
        done
    done < <(ldconfig -p 2>/dev/null | awk '/liburma\.so/{print $NF}' | sort -u)
    if [ -n "${UMDK_ROOT:-}" ] && [ -f "$UMDK_ROOT/src/urma/lib/urma/core/include/urma_api.h" ]; then
        echo "$UMDK_ROOT/src/urma/lib/urma/core/include"; return 0
    fi
    hit="$(scan_urma_file urma_api.h)"
    [ -n "$hit" ] && dirname "$hit"
    return 0
}

probe_urma_lib() {  # prints the URMA library directory (or nothing)
    local d cached hit
    for d in /usr/lib64 /usr/local/lib64 /usr/local/lib /usr/lib; do
        if [ -e "$d/liburma.so" ]; then echo "$d"; return 0; fi
    done
    cached="$(ldconfig -p 2>/dev/null | awk '/liburma\.so/{print $NF; exit}' || true)"
    if [ -n "$cached" ] && [ -e "$cached" ]; then echo "${cached%/*}"; return 0; fi
    hit="$(scan_urma_file liburma.so)"
    if [ -n "$hit" ]; then echo "${hit%/*}"; return 0; fi
    hit="$(scan_urma_file liburma.so.1)"
    [ -n "$hit" ] && echo "${hit%/*}"
    return 0
}

# Resolve urma_inc/urma_lib. Explicit URMA_INC/URMA_LIB must be valid (a wrong
# explicit path is a user error worth dying on); unset values fall back to
# deep auto-detection. Returns non-zero when headers are missing.
resolve_urma() {
    if [ -n "${URMA_INC:-}" ]; then
        [ -f "$URMA_INC/urma_api.h" ] || die "URMA_INC=$URMA_INC contains no urma_api.h"
        urma_inc="$URMA_INC"
    else
        urma_inc="$(probe_urma_inc)"
    fi
    if [ -n "${URMA_LIB:-}" ]; then
        [ -e "$URMA_LIB/liburma.so" ] || [ -e "$URMA_LIB/liburma.so.1" ] ||
            die "URMA_LIB=$URMA_LIB contains no liburma.so"
        urma_lib="$URMA_LIB"
    else
        urma_lib="$(probe_urma_lib)"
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
    # Source-derived wheel version: rebuilds must upgrade cleanly over a
    # previously installed 0.1.0, or pip silently keeps the stale wrappers
    # (aiv_init_wire/aiv_attach/local_eid) with "same version installed".
    KVIO_UBC_VERSION="0.1.0.$(date +%Y%m%d%H%M)"
    git_sha="$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || true)"
    if [ -n "$git_sha" ]; then
        KVIO_UBC_VERSION="0.1.0.g${git_sha}"
        [ -n "$(git -C "$repo" status --porcelain -- "$src/torch_extension" 2>/dev/null)" ] &&
            KVIO_UBC_VERSION="${KVIO_UBC_VERSION}.dirty"
    fi
    export KVIO_UBC_VERSION
    note "wheel: building kvio-ubc ${KVIO_UBC_VERSION}"
    (cd "$repo" && python3 -m pip wheel --no-deps --no-build-isolation \
        "$src/torch_extension" -w "$out")
    note "wheel written to $out"
fi

# ------------------------------------------------------------------ server
if [ "$with_server" = 1 ]; then
    command -v gcc >/dev/null 2>&1 || die "gcc not found for --with-server"
    resolve_urma || urma_missing
    # host_server links liburma: an empty urma_lib would turn -L into a silent
    # consumer of the next argument, so require the library explicitly. A
    # runtime-only install (liburma.so.1 without the devel symlink) links the
    # soname file directly; the recorded SONAME resolves at run time.
    [ -n "$urma_lib" ] || urma_missing
    urma_link=("-L$urma_lib" -lurma)
    if [ ! -e "$urma_lib/liburma.so" ]; then
        [ -e "$urma_lib/liburma.so.1" ] || urma_missing
        urma_link=("$urma_lib/liburma.so.1")
        note "server: no liburma.so devel symlink; linking ${urma_link[0]} directly"
    fi
    note "server: building smoke host_server (urma: $urma_inc $urma_lib; extended-import capable liburma required for RTP)"
    # -ldl for the RaSocket control plane: libhccp is dlopen'd at run time so
    # the binary still loads on hosts without the HCCP SDK.
    gcc -O2 -g -Wall -Wextra -Werror -I"$urma_inc" \
        "$repo/benchmarks/ub_kvio_minimal/host_server.c" \
        "${urma_link[@]}" -ldl -o "$out/host_server"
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
    if [ "$with_wheel" = 1 ]; then
        cat <<EOF

Next (UB-G wire-bootstrap smoke, no endpoint file copy):
  pip install --no-deps --no-index --force-reinstall $out/kvio_ubc-*.whl
  python benchmarks/npu_urma_minimal/native_backend_e2e.py \\
      --bootstrap --server <ASU-ipv4> --port 29763
  (the driver finds libkvio_urma.so and kernel.o in this output directory;
   offline hosts: rebuild vllm-ascend itself with
   'pip install --no-deps --no-build-isolation --force-reinstall -e .')
EOF
    else
        cat <<'EOF'

Next (UB-C file-copy smoke, see benchmarks/ub_kvio_minimal/README.md):
  pass kvio_urma_library/kvio_urma_kernel from this output directory,
  or rebuild with --with-wheel and use the --bootstrap flow above.
EOF
    fi
    if [ "$with_server" = 1 ]; then
        cat <<EOF
  server: $out/host_server <urma-device> <bind-ip> <port> endpoint.yaml
          (UB-G: UMC_JETTY_TP=rtp and no UMC_PEER_EID; the peer TP is
           resolved when the client announces itself via NDESC)
EOF
    fi
fi
