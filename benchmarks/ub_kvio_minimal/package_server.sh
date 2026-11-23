#!/usr/bin/env bash
# Bundle the smoke-test host_server with its URMA user-space library closure
# (plus the dlopen'd RaSocket provider — libra.so or libhccp.so, same ABI,
# invisible to ldd) into a relocatable tar.gz, plus a launcher script.
#
# The server side never touches CANN: host_server only needs the URMA UMDK
# library (and its own dependency closure), the RaSocket provider, and the
# kernel ubcore driver that already exists on the target host. This script
# exists so a machine without gcc or the URMA devel headers can still run
# the server.
#
# Usage:
#   bash benchmarks/ub_kvio_minimal/package_server.sh [BUILD_DIR] [NAME]
#
#   BUILD_DIR  directory containing the host_server binary
#              (default: $HOME/kvio-build, where build_env.sh --with-server
#              puts it)
#   NAME       package base name (default: kvio-server)
#
# Environment:
#   HCCP_LIB   explicit RaSocket provider path (libra.so or libhccp.so) to
#              bundle for the control plane; set it when this host has no
#              Ascend driver and you copied the file off an NPU node.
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
    if [[ "$(basename "$lib")" =~ $base_lib_re ]]; then
        note "skip (base system lib): $(basename "$lib")"
    else
        bundle+=("$lib")
    fi
done

# The RaSocket control plane provider is dlopen'd and therefore never shows
# up in ldd output of the server binary: discover it explicitly and bundle it
# (plus its own non-base dependency closure) so EID-only fabrics work out of
# the box. Providers, in preference order: libra.so (the RA library shipped
# with the Ascend driver / CANN — what HCCL and shmem dlopen, and what this
# fabric's machines carry) and libhccp.so (the hcomm build; same ABI). When
# this build host has neither, copy the file off a node that does and point
# HCCP_LIB=<path> at it. On the run host, run_server.sh performs the same
# search and wires the found directory into LD_LIBRARY_PATH; host_server.c
# re-resolves through UMC_HCCP_LIB, dlopen sonames, or its driver-tree scan
# (all under both v1 CamelCase and v2 lowercase symbol names).
hccp_lib="${HCCP_LIB:-}"
if [ -n "$hccp_lib" ] && [ ! -f "$hccp_lib" ]; then
    note "WARNING: HCCP_LIB=$hccp_lib does not exist; falling back to auto-detection"
fi
if [ -z "$hccp_lib" ] || [ ! -f "$hccp_lib" ]; then
    hccp_lib="$(ldconfig -p 2>/dev/null | awk '/libra\.so/{print $NF}' | sort -u | head -n1 || true)"
fi
if [ -z "$hccp_lib" ] || [ ! -f "$hccp_lib" ]; then
    hccp_lib="$(ldconfig -p 2>/dev/null | awk '/libhccp\.so/{print $NF}' | sort -u | head -n1 || true)"
fi
if [ -z "$hccp_lib" ] || [ ! -f "$hccp_lib" ]; then
    hccp_lib="$(find /usr/local/Ascend/driver -maxdepth 3 \
        \( -type f -o -type l \) -name 'libra.so*' 2>/dev/null | sort | head -n1 || true)"
fi
if [ -z "$hccp_lib" ] || [ ! -f "$hccp_lib" ]; then
    hccp_lib="$(find /usr/local/Ascend/driver -maxdepth 3 \
        \( -type f -o -type l \) -name 'libhccp.so*' 2>/dev/null | sort | head -n1 || true)"
fi
if [ -z "$hccp_lib" ] || [ ! -f "$hccp_lib" ]; then
    for cand in /usr/lib64/libra.so /usr/lib/libra.so /usr/lib64/libhccp.so.1 /usr/lib/libhccp.so.1; do
        if [ -f "$cand" ]; then hccp_lib="$cand"; break; fi
    done
fi
if [ -n "$hccp_lib" ] && [ -f "$hccp_lib" ]; then
    note "adding RaSocket control-plane library: $hccp_lib"
    bundle+=("$hccp_lib")
    mapfile -t hccp_deps < <(ldd "$hccp_lib" 2>/dev/null | awk '/=> \//{print $3}' | sort -u || true)
    for lib in "${hccp_deps[@]}"; do
        if [[ "$(basename "$lib")" =~ $base_lib_re ]]; then
            note "skip (base system lib): $(basename "$lib")"
        else
            bundle+=("$lib")
        fi
    done
else
    note "WARNING: no RaSocket provider (libra.so/libhccp.so) found on this build host"
    note "  Benign when the package runs on a host with the Ascend driver:"
    note "  run_server.sh searches UMC_HCCP_LIB, its own lib/ dir, ldconfig"
    note "  and /usr/local/Ascend/driver on the RUN host. Otherwise copy"
    note "  libra.so off an NPU node (/usr/local/Ascend/driver/lib64) and"
    note "  re-run with HCCP_LIB=<path>, or drop it into $name/lib/ of the"
    note "  unpacked package; IP-reachable labs can use UMC_OOB_MODE=tcp."
fi
# Keep first occurrence, drop duplicates from the provider expansion. The
# guard keeps printf from emitting a phantom empty line for an empty bundle.
if [ "${#bundle[@]}" -gt 0 ]; then
    mapfile -t bundle < <(printf '%s\n' "${bundle[@]}" | awk '!seen[$0]++')
fi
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
# Arguments:
#   <bind-ip>   the server's own address: plain IPv4, or fabric EID text
#               (full IPv6-shaped, e.g. 0000:0000:0048:0a80:0010:0000:0a64:0a0a;
#               the embedded IPv4 in the low 32 bits is the control address).
#
# Environment:
#   UMC_JETTY_TP=ctp|rtp   transport-point type: ctp is UB-C (default), rtp is
#                          UB-G. Must match the NPU client side.
#   UMC_PEER_EID=<eid>     client EID (full IPv6-shaped EID text, ::ffff:-
#                          mapped or plain IPv4 are all accepted); UB-G
#                          exports publish the server->client TP handle
#                          (peer_tp_handle) into the endpoint file.
#   UMC_OOB_MODE=ra_socket|tcp
#                          control-plane transport. ra_socket (default) is
#                          HCCP's socket API proxied through the Ascend
#                          device's namespace: the only path that works on
#                          EID-only fabrics where host TCP cannot route. tcp
#                          binds the embedded IPv4 for IP-reachable labs.
#   UMC_HCCP_LIB=<path>   explicit RaSocket provider path (libra.so or
#                          libhccp.so, same ABI); authoritative — a missing
#                          file fails hard in the binary instead of
#                          silently loading another provider. Without it
#                          this launcher searches its own lib/ dir, the
#                          ldconfig cache, and /usr/local/Ascend/driver
#                          (libra preferred), and appends the found
#                          directory to LD_LIBRARY_PATH (printed as
#                          "RaSocket provider: <path>" at startup).
#   UMC_PHY_ID=<n>         Ascend device index whose namespace owns the EID
#                          (default 0); the NPU client passes the same index
#                          to ub_init as phy_id.
#   USE_SYSTEM_LIBS=1      use the target host's own URMA libraries instead of
#                          the bundled ones (needed when the bundled liburma
#                          does not match the local ubcore kernel driver).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [ "${USE_SYSTEM_LIBS:-0}" != "1" ] && [ -d "$here/lib" ] && compgen -G "$here/lib/*.so*" >/dev/null; then
    export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# Locate the RaSocket provider (libra.so, preferred, or libhccp.so; same
# ABI) and put its directory on LD_LIBRARY_PATH. The build host often has
# no Ascend driver, so this package may ship without a provider; the run
# host must have the driver anyway (URMA and the HDC mailbox both need it)
# and provides libra.so. Search order mirrors host_server.c's
# load_ras_provider: UMC_HCCP_LIB override, this package's lib/ dir, the
# ldconfig cache, then the Ascend driver tree. Echoes the found file path,
# or nothing when absent.
find_libhccp() {
    local f
    if [ -n "${UMC_HCCP_LIB:-}" ]; then
        # The override is authoritative: a missing file must fail hard in
        # the binary, never silently load some other provider.
        if [ -f "$UMC_HCCP_LIB" ]; then
            echo "$UMC_HCCP_LIB"
            return 0
        fi
        echo "WARNING: UMC_HCCP_LIB=$UMC_HCCP_LIB not found; the binary will fail" >&2
        echo "         (unset it to use the search path instead)" >&2
        return 1
    fi
    for f in "$here"/lib/libra.so* "$here"/lib/libhccp.so*; do
        if [ -f "$f" ]; then
            echo "$f"
            return 0
        fi
    done
    f="$(ldconfig -p 2>/dev/null | awk '/libra\.so/{print $NF}' | sort -u | head -n1 || true)"
    if [ -n "$f" ] && [ -f "$f" ]; then
        echo "$f"
        return 0
    fi
    f="$(ldconfig -p 2>/dev/null | awk '/libhccp\.so/{print $NF}' | sort -u | head -n1 || true)"
    if [ -n "$f" ] && [ -f "$f" ]; then
        echo "$f"
        return 0
    fi
    f="$(find /usr/local/Ascend/driver -maxdepth 3 \
        \( -type f -o -type l \) -name 'libra.so*' -print -quit 2>/dev/null || true)"
    if [ -n "$f" ] && [ -f "$f" ]; then
        echo "$f"
        return 0
    fi
    f="$(find /usr/local/Ascend/driver -maxdepth 3 \
        \( -type f -o -type l \) -name 'libhccp.so*' -print -quit 2>/dev/null || true)"
    if [ -n "$f" ] && [ -f "$f" ]; then
        echo "$f"
        return 0
    fi
    return 1
}
if [ "${UMC_OOB_MODE:-ra_socket}" != "tcp" ]; then
    hccp="$(find_libhccp || true)"
    if [ -n "$hccp" ]; then
        # Append, never prepend: the bundled lib/ keeps precedence and the
        # found dir only contributes the provider plus its own dependencies.
        hccp_dir="$(cd "$(dirname "$hccp")" 2>/dev/null && pwd || true)"
        if [ -n "$hccp_dir" ]; then
            case ":${LD_LIBRARY_PATH:-}:" in
                *":$hccp_dir:"*) ;;
                *) export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$hccp_dir" ;;
            esac
        fi
        echo "RaSocket provider: $hccp" >&2
    else
        echo "NOTE: no RaSocket provider (libra.so/libhccp.so) found; the" >&2
        echo "      default RaSocket control plane needs one" >&2
        echo "      (copy it into $here/lib/, or set UMC_HCCP_LIB=<path>, or use" >&2
        echo "      UMC_OOB_MODE=tcp on IP-reachable fabrics)" >&2
    fi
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
    echo "NOTE: the RaSocket control-plane provider (libra.so preferred, or"
    echo "libhccp.so; same ABI, UMC_OOB_MODE=ra_socket by default) must match"
    echo "the run host's Ascend driver. It is bundled when present at build"
    echo "time; otherwise run_server.sh resolves it on the run host (package"
    echo "lib/, ldconfig, /usr/local/Ascend/driver)."
    echo
    echo "The NPU client side is NOT part of this package; it needs the native"
    echo "libkvio_urma.so + kernel.o and the NIDS bundle in the NPU container."
    echo
    echo "sha256:"
    (cd "$root" && find . -type f | sort | xargs sha256sum)
} > "$root/MANIFEST.txt"

tar -czf "$name.tar.gz" -C "$stage" "$name"
note "wrote $PWD/$name.tar.gz"
sha256sum "$name.tar.gz"
note "verify on the target: tar xzf $name.tar.gz && $name/run_server.sh --selftest"
