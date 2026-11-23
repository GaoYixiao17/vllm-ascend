#!/usr/bin/env bash
# Bundle the smoke-test host_server with its URMA user-space library closure
# into a relocatable tar.gz, plus a launcher script.
#
# The server side never touches CANN: host_server only needs the URMA UMDK
# library (and its own dependency closure) plus the kernel ubcore driver that
# already exists on the target host. This script exists so a machine without
# gcc or the URMA devel headers can still run the server.
#
# Usage:
#   bash benchmarks/ub_kvio_minimal/package_server.sh [BUILD_DIR] [NAME]
#
#   BUILD_DIR  directory containing the host_server binary
#              (default: $HOME/kvio-build, where build_env.sh --with-server
#              puts it)
#   NAME       package base name (default: kvio-server)
#
# Output: ./NAME.tar.gz containing
#   NAME/bin/host_server      the server binary
#   NAME/lib/*.so             URMA closure excluding base system libraries
#   NAME/run_server.sh        relocatable launcher (LD_LIBRARY_PATH, --selftest)
#   NAME/MANIFEST.txt         provenance, sha256 of every bundled file
#
# The bundled liburma must match the target host's ubcore kernel driver. If
# the target already carries its own URMA stack, run the launcher with
# USE_SYSTEM_LIBS=1 to use the system libraries instead of the bundled ones.

set -euo pipefail

src_repo="$(cd "$(dirname "$0")/../.." && pwd)"
build_dir="${1:-${HOME:-/tmp}/kvio-build}"
name="${2:-kvio-server}"

die() { echo "ERROR: $*" >&2; exit 2; }
note() { echo "== $*"; }

command -v ldd >/dev/null 2>&1 || die "ldd not found"
command -v tar >/dev/null 2>&1 || die "tar not found"
command -v sha256sum >/dev/null 2>&1 || die "sha256sum not found"

server="$build_dir/host_server"
[ -x "$server" ] || die "host_server not found or not executable: $server (build it with: bash csrc/kvio_urma/build_env.sh --with-server)"

# Base system libraries must come from the target host itself: bundling libc
# or the loader breaks on any machine with a different glibc, and every Linux
# has the rest of these.
base_lib_re='^(linux-vdso|ld-linux|libc|libm|libpthread|libdl|librt|libresolv|libgcc_s|libstdc++)\.so'

note "collecting library closure for $server"
missing="$(ldd "$server" | grep 'not found' || true)"
[ -z "$missing" ] || die "host_server has unresolved libraries on this machine:$missing"

mapfile -t libs < <(ldd "$server" | awk '/=> \//{print $3}' | sort -u)
bundle=()
for lib in "${libs[@]}"; do
    if [ "$(basename "$lib")" =~ $base_lib_re ]; then
        note "skip (base system lib): $(basename "$lib")"
    else
        bundle+=("$lib")
    fi
done
[ "${#bundle[@]}" -gt 0 ] || note "no non-base libraries found; package will rely on the target's own URMA stack"

stage="$(mktemp -d)"
root="$stage/$name"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$root/bin" "$root/lib"

install -m 0755 "$server" "$root/bin/host_server"
for lib in "${bundle[@]}"; do
    install -m 0755 "$lib" "$root/lib/"
done

cat > "$root/run_server.sh" <<'EOF'
#!/usr/bin/env bash
# Relocatable launcher for the KVIO UB smoke host_server.
#
# Usage:
#   ./run_server.sh <urma-device> <bind-ip> <port> <endpoint.yaml> [bytes]
#   ./run_server.sh --selftest
#
# Environment:
#   UMC_JETTY_TP=ctp|rtp   transport-point type: ctp is UB-C (default), rtp is
#                          UB-G. Must match the NPU client side.
#   UMC_PEER_EID=<eid>     client EID (plain IPv4, ::ffff:-mapped or full IPv6
#                          text are all accepted; the fabric routes IPv4);
#                          UB-G exports publish the server->client TP handle
#                          (peer_tp_handle) into the endpoint file.
#   USE_SYSTEM_LIBS=1      use the target host's own URMA libraries instead of
#                          the bundled ones (needed when the bundled liburma
#                          does not match the local ubcore kernel driver).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [ "${USE_SYSTEM_LIBS:-0}" != "1" ] && [ -d "$here/lib" ] && compgen -G "$here/lib/*.so*" >/dev/null; then
    export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [ "${1:-}" = "--selftest" ]; then
    unresolved="$(ldd "$here/bin/host_server" 2>/dev/null | grep 'not found' || true)"
    [ -z "$unresolved" ] || { echo "SELFTEST_FAIL: missing libraries:$unresolved" >&2; exit 1; }
    set +e
    "$here/bin/host_server" >/dev/null 2>&1
    rc=$?
    set -e
    [ "$rc" -eq 2 ] || { echo "SELFTEST_FAIL: unexpected usage exit code $rc (expected 2)" >&2; exit 1; }
    echo "SELFTEST_OK: host_server loads and runs with the bundled libraries"
    exit 0
fi
exec "$here/bin/host_server" "$@"
EOF
chmod 0755 "$root/run_server.sh"

{
    echo "KVIO UB smoke server package"
    echo "built:   $(date -Is)"
    echo "host:    $(uname -srnm) ($(uname -m))"
    echo "source:  $(cd "$src_repo" && git rev-parse --show-toplevel >/dev/null 2>&1 && git -C "$src_repo" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "binary:  $server"
    echo
    echo "Bundled libraries (base system libs excluded; the target provides them):"
    for lib in "${bundle[@]}"; do echo "  $(basename "$lib") <- $lib"; done
    echo
    echo "NOTE: the bundled liburma must match the target host's ubcore kernel"
    echo "driver. On version mismatch run with USE_SYSTEM_LIBS=1 if the target"
    echo "has its own URMA stack installed."
    echo
    echo "The NPU client side is NOT part of this package; it needs the native"
    echo "libkvio_urma.so + kernel.o and the NIDS bundle in the NPU container."
    echo
    echo "sha256:"
    (cd "$root" && find . -type f | sort | xargs sha256sum)
} > "$root/MANIFEST.txt"

tar -czf "$name.tar.gz" -C "$stage" "$name"
note "wrote $PWD/$name.tar.gz"
note "wrote $PWD/$name.tar.gz"
sha256sum "$name.tar.gz"
note "verify on the target: tar xzf $name.tar.gz && $name/run_server.sh --selftest"
