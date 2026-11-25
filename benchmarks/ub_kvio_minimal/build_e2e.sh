#!/usr/bin/env bash
# End-to-end rebuild driver for the KVIO smoke toolchain.
#
# One entry point that rebuilds every layer with source in this repository
# and produces what the two ends deploy:
#
#   ASU (server):  host_server.c compiled fresh — the one binary this branch
#                  keeps changing — then packaged with its URMA/RaSocket
#                  closure by package_server.sh. Needs gcc and the URMA UMDK
#                  library only; no CANN.
#   A5 (native):   the recommended UB-G client: build_env.sh native-tier
#                  artifacts (libkvio_urma.so, kernel.o, kvio-ubc wheel).
#                  Reuses the UB-C-validated operators; UB-G adds only the
#                  endpoint transport declaration and the peer TP handle.
#   A5 (legacy):   optional zero-compile smoke through the pinned prebuilt
#                  nids_container_e2e bundle (93cfae2) and npu_client.py;
#                  not on the recommended path.
#   A5 (source):   a git-archive tarball for the relay transfer either way.
#
# Layers that are prebuilt-only (no source in this repository, pinned by
# commit 93cfae2 "add NIDS e2e deployment bundle", unchanged since): libumc,
# libumc_kv, libub_init_bridge, libub_resource_bridge, libcust_opmaster_rt2.0,
# the ub_kv_ops/ub_kvio_ext python modules, and the vendor package's
# host/proto/api/tiling .so files. The vendor AscendC kernel sources ARE
# committed (nids_container_e2e/vendors/.../ascendc/), but a kernel rebuild
# has to go through the CANN opbuild pipeline — the hash-named .o files and
# binary_info_config.json are regenerated together — and nothing on this
# branch has changed them, so no rebuild is warranted. "--stage audit"
# prints this layer map at any time; it is also printed at the end of a full
# run so stale assumptions cannot hide.
#
# Usage:
#   bash benchmarks/ub_kvio_minimal/build_e2e.sh [--stage STAGE] [--out DIR]
#        [CANN_ROOT]
#
# Stages (default: server):
#   server   CPU contract tests + host_server compile (build_env.sh
#            --tier cpu --with-server), then the ASU server tarball
#            (package_server.sh). No CANN required.
#   native   Full native kvio_urma stack plus the kvio-ubc wheel
#            (build_env.sh --tier native --with-wheel --with-server).
#   archive  git archive HEAD into the A5 source tarball. Warns loudly when
#            the worktree is dirty: uncommitted changes would be missing.
#   audit    Print the layer/rebuildability map and per-layer freshness
#            (last commit touching each source group); builds nothing.
#   all      server + native + archive.
#
# Environment:
#   CANN_ROOT / ASCEND_HOME_PATH  native tier toolkit root
#   HCCP_LIB                      RaSocket provider path (package_server.sh)
#   URMA_INC / URMA_LIB           URMA UMDK overrides (build_env.sh)
#   KVM_E2E_OUT                   default output directory

set -euo pipefail

src="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$src/../.." && pwd)"
stage="server"
out="${KVM_E2E_OUT:-${HOME:-/tmp}/kvio-e2e}"
cann=""

die() { echo "ERROR: $*" >&2; exit 2; }
note() { echo "== $*"; }

usage() {
    cat <<'EOF'
Usage: build_e2e.sh [--stage server|native|archive|audit|all] [--out DIR]
                    [CANN_ROOT]

Stages (default server):
  server   contract tests + host_server + ASU server tarball (no CANN)
  native   kvio_urma native stack + kvio-ubc wheel (aarch64 + CANN + bisheng)
  archive  git-archive source tarball for the A5 relay transfer
  audit    layer/rebuildability map + freshness, no build
  all      server + native + archive
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --stage) stage="${2:?--stage needs a value}"; shift 2 ;;
        --out) out="${2:?--out needs a value}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) die "unknown option: $1 (see --help)" ;;
        *) [ -z "$cann" ] || die "unexpected extra argument: $1"; cann="$1"; shift ;;
    esac
done
case "$stage" in
    server|native|archive|audit|all) ;;
    *) die "--stage must be server, native, archive, audit or all, got: $stage" ;;
esac

mkdir -p "$out"
build="$out/build"

last_commit() {  # $1 = path; prints "hash date subject"
    git -C "$repo" log -1 --format="%h %ad %s" --date=short -- "$1" 2>/dev/null || echo "(untracked)"
}

dirty() { [ -n "$(git -C "$repo" status --porcelain 2>/dev/null)" ]; }

audit() {
    cat <<EOF
== Layer map (what is rebuildable from this repository and how)
  ASU server binary        host_server.c                    this script: --stage server
  A5 client (native, rec.) csrc/kvio_urma/**               this script: --stage native
  A5 client (legacy smoke) npu_client.py + pinned bundle   none; optional
                           (nids_container_e2e, 93cfae2)
  vendor AscendC kernels   vendors/.../ascendc/*.cpp       CANN opbuild pipeline (not
                                                             wired here; sources unchanged)
  vendor host/proto/api    prebuilt .so only               no source in this repo
  UMC core + bridges       prebuilt .so only               no source in this repo
                           (libumc, libumc_kv, libub_*_bridge,
                           libcust_opmaster, ub_kv_ops,
                           ub_kvio_ext — pinned by 93cfae2)

== Freshness (last commit touching each source group)
  host_server.c        $(last_commit benchmarks/ub_kvio_minimal/host_server.c)
  npu_client.py        $(last_commit benchmarks/ub_kvio_minimal/npu_client.py)
  csrc/kvio_urma       $(last_commit csrc/kvio_urma)
  nids_container_e2e   $(last_commit nids_container_e2e)
EOF
    if dirty; then
        echo "  WARNING: worktree is dirty; uncommitted changes are excluded" >&2
        echo "  from --stage archive and are not reflected by the commits above." >&2
    fi
}

want() { [ "$stage" = "$1" ] || [ "$stage" = "all" ]; }

note "stage=$stage out=$out repo=$repo"

# ------------------------------------------------------------ server stage
if want server; then
    note "server: contract tests + host_server compile (no CANN needed)"
    if [ -n "$cann" ]; then
        bash "$repo/csrc/kvio_urma/build_env.sh" --tier cpu --with-server \
            --out "$build" "$cann"
    else
        bash "$repo/csrc/kvio_urma/build_env.sh" --tier cpu --with-server \
            --out "$build"
    fi
    note "server: packaging the ASU bundle"
    ( cd "$out" && bash "$repo/benchmarks/ub_kvio_minimal/package_server.sh" \
        "$build" kvio-server )
    note "ASU server package: $out/kvio-server.tar.gz"
    cat <<EOF

Deploy on the ASU host:
  tar xzf kvio-server.tar.gz
  cd kvio-server && ./run_server.sh <urma-device> :: 29761 endpoint.yaml
EOF
fi

# ------------------------------------------------------------ native stage
if want native; then
    note "native: full kvio_urma stack + kvio-ubc wheel (aarch64 + CANN)"
    if [ -n "$cann" ]; then
        bash "$repo/csrc/kvio_urma/build_env.sh" --tier native --with-wheel \
            --with-server --out "$build" "$cann"
    else
        bash "$repo/csrc/kvio_urma/build_env.sh" --tier native --with-wheel \
            --with-server --out "$build"
    fi
    note "native artifacts in $build (libkvio_urma.so, kernel.o, wheel, host_server)"
fi

# ----------------------------------------------------------- archive stage
if want archive; then
    if dirty; then
        note "archive: WARNING — dirty worktree, committing or stashing first"
        git -C "$repo" status --porcelain | head -n 20 || true
    fi
    note "archive: git archive HEAD -> A5 source tarball"
    git -C "$repo" archive --format=tar.gz --prefix=vllm-ascend/ \
        -o "$out/vllm-ascend-src.tar.gz" HEAD
    note "A5 source tarball: $out/vllm-ascend-src.tar.gz"
    cat <<EOF

Relay it into the A5 container and extract to /vllm-workspace/vllm-ascend;
the nids_container_e2e bundle inside needs no build:
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /vllm-workspace/vllm-ascend/nids_container_e2e/env.sh
EOF
fi

audit
note "done (stage=$stage)"
