#!/usr/bin/env bash
# Bundle the smoke-test host_server with its URMA user-space library closure
# (plus the dlopen'd RaSocket provider — libra.so or libhccp.so, same ABI,
# invisible to ldd — when one can be found) into a relocatable tar.gz, plus
# a launcher script.
#
# The server side never touches CANN: host_server only needs the URMA UMDK
# library (and its own dependency closure), optionally a RaSocket provider,
# and the kernel ubcore/Ascend drivers that already exist on the target
# host. When no provider file exists anywhere, the server speaks the
# RaSocket wire protocol itself through libascend_hal.so — a driver
# component the run host always has — so the package stays deployable.
# This script exists so a machine without gcc or the URMA devel headers
# can still run the server.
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
#   NAME/lib/urma/*.so        urma device providers (dlopen'd by liburma from
#                             a sibling urma/ dir; invisible to ldd — without
#                             them the bundled liburma sees zero devices)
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

# liburma dlopens its device providers from a sibling "urma/" directory next
# to the loaded library (urma_main.c: dladdr on its own path + "/urma"), and
# only sysfs devices matched by a provider become urma devices. Those .so
# files are invisible to ldd of the server binary — the same blind spot the
# RaSocket provider has — so a package shipping liburma.so.1 without lib/urma/
# enumerates ZERO devices on the target and every device name fails with
# "No such device". Bundle the provider directory found next to the resolved
# liburma; when this build host has none (a devel-only install), warn loudly
# instead: the deployer must either drop the providers into lib/urma/ of the
# unpacked package or run with USE_SYSTEM_LIBS=1 against the target's own
# urma stack.
urma_lib_path=""
for lib in "${libs[@]}"; do
    case "$(basename "$lib")" in
        liburma.so*) urma_lib_path="$lib"; break ;;
    esac
done
provider_dir=""
if [ -n "$urma_lib_path" ] && [ -d "$(dirname "$urma_lib_path")/urma" ]; then
    provider_dir="$(dirname "$urma_lib_path")/urma"
fi


# The RaSocket control plane provider is dlopen'd and therefore never shows
# up in ldd output of the server binary: discover it explicitly and bundle it
# (plus its own non-base dependency closure) so EID-only fabrics work out of
# the box. Providers, in preference order: libra.so (the RA library shipped
# with CANN — what HCCL and shmem dlopen; the NPU side has it via CANN, a
# driver-only host does not) and libhccp.so (the hcomm build; same ABI).
# When this build host has neither, copy the file off a node that does and
# point HCCP_LIB=<path> at it — or skip bundling entirely: on the run host,
# run_server.sh performs the same search and wires the found directory into
# LD_LIBRARY_PATH, and host_server.c itself falls back to the HAL-direct
# backend (libascend_hal.so, always present with the Ascend driver), so a
# provider file is optional (re-resolved via UMC_HCCP_LIB, dlopen sonames,
# or the driver-tree scan, under both v1 CamelCase and v2 lowercase names).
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
    note "  Benign: run hosts with the Ascend driver resolve the control plane"
    note "  through the HAL-direct backend (libascend_hal.so, a driver"
    note "  component) or their own libra.so (run_server.sh searches"
    note "  UMC_HCCP_LIB, the package lib/ dir, ldconfig and"
    note "  /usr/local/Ascend/driver). Otherwise copy libra.so off a node"
    note "  that has it and re-run with HCCP_LIB=<path>, or drop it into"
    note "  $name/lib/ of the unpacked package; IP-reachable labs can use"
    note "  UMC_OOB_MODE=tcp."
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
# Field-deployment helper: fabric reachability self-check to run on the ASU
# (ping peer EIDs, list listeners/interfaces); optional, never fatal.
if [ -f "$src_repo/benchmarks/ub_kvio_minimal/check_fabric.sh" ]; then
    install -m 0755 "$src_repo/benchmarks/ub_kvio_minimal/check_fabric.sh" "$root/"
fi
for lib in "${bundle[@]}"; do
    install -m 0755 "$lib" "$root/lib/"
done

# Provider staging: lib/urma/ must sit next to the bundled liburma so the
# loaded library's dladdr-based scan (<own dir>/urma) finds it at run time
# (run_server.sh puts lib/ first on LD_LIBRARY_PATH, so the bundled copy is
# the one that loads, and lib/urma is exactly its scan directory).
n_prov=0
if [ -n "$provider_dir" ]; then
    mkdir -p "$root/lib/urma"
    for so in "$provider_dir"/liburma*.so; do
        [ -f "$so" ] || continue
        install -m 0755 "$so" "$root/lib/urma/"
        note "adding urma provider: $(basename "$so")"
        n_prov=$((n_prov + 1))
    done
    if [ "$n_prov" -eq 0 ]; then
        rmdir "$root/lib/urma" 2>/dev/null || true
    fi
fi
if [ "$n_prov" -eq 0 ]; then
    note "WARNING: no urma providers found (looked next to ${urma_lib_path:-liburma})"
    note "  The bundled liburma will enumerate ZERO devices on the target and"
    note "  every DEVICE argument fails with 'No such device'. Fix: copy a"
    note "  provider set (liburma*.so from <urma-lib-dir>/urma/, same stack"
    note "  version as the target's ubcore driver) into lib/urma/ of the"
    note "  unpacked package, or run with USE_SYSTEM_LIBS=1 when the target"
    note "  host has its own urma stack installed."
fi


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
#   UMC_OOB_MODE=ra_socket|tcp|ras_tcp
#                          control-plane transport. ra_socket (default) is
#                          HCCP's socket API proxied through the Ascend
#                          device's namespace: the only path that works on
#                          EID-only fabrics where host TCP cannot route. tcp
#                          binds the embedded IPv4 for IP-reachable labs.
#                          ras_tcp binds the embedded IPv4 AND accepts an
#                          RaSocket-mode NPU client: the accept path drains
#                          the device side's 256-byte connection frame (tag +
#                          decimal phyId, NUL padded), so client-side no
#                          change is needed — the device-side kernel TCP
#                          routes over the fabric's L3 to this host. This is
#                          the mode for pure-CPU UB server hosts (udma
#                          device, no NPU, e.g. an ASU).
#   UMC_HCCP_LIB=<path>   explicit RaSocket provider path (libra.so or
#                          libhccp.so, same ABI); authoritative — a missing
#                          file fails hard in the binary instead of
#                          silently loading another provider. Without it
#                          this launcher searches its own lib/ dir, the
#                          ldconfig cache, and /usr/local/Ascend/driver
#                          (libra first, then libascend_hal.so), and appends
#                          the found directory to LD_LIBRARY_PATH (printed
#                          as "RaSocket provider: <path>" at startup). When
#                          nothing is found the binary's HAL-direct backend
#                          takes over (libascend_hal.so on the run host).
#   UMC_HDC_TYPE=6|18     HDC service type for the HAL-direct backend: 6
#                          (default, the classic RDMA service shmem uses)
#                          or 18 (RDMA_V2, multi-process). Ignored when a
#                          provider library was found.
#   UMC_PHY_ID=<n>         Ascend device index whose namespace owns the EID
#                          (default 0); the NPU client passes the same index
#                          to ub_init as phy_id.
#   USE_SYSTEM_LIBS=auto|1|0
#                          1: use the target host's own URMA libraries
#                          instead of the bundled ones (needed when the
#                          bundled liburma does not match the local ubcore
#                          kernel driver). Default 'auto': switch to the
#                          system stack exactly when the target carries
#                          its own liburma in the ldconfig cache — the
#                          usual case for pure-CPU UB hosts (ASU) that
#                          ship a matching urma userland with their
#                          kernel driver. Set 0 to force the bundled
#                          libraries.
#   UMC_OOB_MODE           control-plane mode; 'auto' by default. Pure-CPU UB
#                          hosts (udma device, no NPU) select ras_tcp
#                          automatically; NPU hosts keep ra_socket. Explicit
#                          ra_socket|tcp|ras_tcp still overrides.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
system_urma=""
if command -v ldconfig >/dev/null 2>&1; then
    system_urma="$(ldconfig -p 2>/dev/null | awk '/liburma\.so/{print $NF; exit}' || true)"
fi
use_system_libs="${USE_SYSTEM_LIBS:-auto}"
use_bundled=0
case "$use_system_libs" in
    1) ;;
    0) use_bundled=1 ;;
    auto) if [ -z "$system_urma" ]; then use_bundled=1; fi ;;
    *) echo "ERROR: USE_SYSTEM_LIBS must be auto, 0 or 1 (got $USE_SYSTEM_LIBS)" >&2; exit 2 ;;
esac
if [ "$use_system_libs" = "auto" ] && [ -n "$system_urma" ]; then
    echo "== USE_SYSTEM_LIBS=auto: system liburma found ($system_urma); using the system urma stack" >&2
fi
if [ "$use_bundled" = 1 ] && [ -d "$here/lib" ] && compgen -G "$here/lib/*.so*" >/dev/null; then
    export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# Control-plane default: a udma device with no Ascend stack means a pure-CPU
# UB host — RaSocket cannot exist there; the ras_tcp wire-compat acceptor is
# the only correct default. Keep ra_socket where an Ascend driver exists.
if [ -z "${UMC_OOB_MODE:-}" ]; then
    # Pure-CPU UB host: has a urma stack but neither the Ascend driver nor
    # any davinci device node.
    if [ -n "$system_urma" ] && [ ! -e /usr/local/Ascend/driver/libascend_hal.so ] \
        && ! ls /dev/davinci* >/dev/null 2>&1; then
        export UMC_OOB_MODE=ras_tcp
        echo "== UMC_OOB_MODE=auto: pure-CPU UB host detected; defaulting to ras_tcp" >&2
    else
        export UMC_OOB_MODE=ra_socket
    fi
fi
# Locate the RaSocket provider (libra.so, preferred, or libhccp.so; same
# ABI) and put its directory on LD_LIBRARY_PATH. The build host often has
# no Ascend driver, so this package may ship without a provider; the binary
# then falls back to the HAL-direct backend: it dlopens libascend_hal.so —
# a driver component, present on the run host because URMA/HDC need the
# driver anyway — and speaks the RaSocket wire protocol over HDC itself,
# so no provider file is required on driver-only hosts. Search order
# mirrors host_server.c's provider chain: UMC_HCCP_LIB override, this
# package's lib/ dir, the ldconfig cache, then the Ascend driver tree
# (libra first, then libascend_hal.so as the HAL backend's carrier).
# Echoes the found file path, or nothing when absent.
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
    # HAL-direct backend carrier: not bundled (a driver component must
    # match the run host's kernel driver), just expose it for the dlopen.
    f="$(ldconfig -p 2>/dev/null | awk '/libascend_hal\.so/{print $NF}' | sort -u | head -n1 || true)"
    if [ -n "$f" ] && [ -f "$f" ]; then
        echo "$f"
        return 0
    fi
    f="$(find /usr/local/Ascend/driver -maxdepth 3 \
        \( -type f -o -type l \) -name 'libascend_hal.so*' -print -quit 2>/dev/null || true)"
    if [ -n "$f" ] && [ -f "$f" ]; then
        echo "$f"
        return 0
    fi
    return 1
}
if [ "${UMC_OOB_MODE:-ra_socket}" != "tcp" ] && [ "${UMC_OOB_MODE:-ra_socket}" != "ras_tcp" ]; then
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
        echo "NOTE: no RaSocket provider file found; the binary falls back" >&2
        echo "      to the HAL-direct backend (libascend_hal.so from the run" >&2
        echo "      host's Ascend driver) and needs no provider file; a copy" >&2
        echo "      of libra.so in $here/lib/, UMC_HCCP_LIB=<path>," >&2
        echo "      UMC_OOB_MODE=ras_tcp (pure-CPU UB hosts: RaSocket-wire" >&2
        echo "      over TCP, NPU client unchanged), or UMC_OOB_MODE=tcp" >&2
        echo "      (IP-reachable fabrics, client --oob-mode tcp) remain options" >&2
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
    echo "Bundled urma providers (staged into lib/urma/):"
    if [ "$n_prov" -gt 0 ]; then
        for so in "$root/lib/urma"/liburma*.so; do
            [ -f "$so" ] && echo "  $(basename "$so")"
        done
    else
        echo "  (none — see the providers NOTE below)"
    fi
    echo
    echo "NOTE: the bundled liburma must match the target host's ubcore kernel"
    echo "driver. This launcher defaults to USE_SYSTEM_LIBS=auto: when the"
    echo "target carries its own liburma in the ldconfig cache (pure-CPU UB"
    echo "hosts usually do), the system stack wins automatically; set"
    echo "USE_SYSTEM_LIBS=0 to force the bundled libraries."
    echo
    echo "NOTE: lib/urma/ carries the device providers liburma dlopens from its"
    echo "own directory (invisible to ldd). Missing providers = zero devices"
    echo "enumerated = every DEVICE name fails with 'No such device'. When the"
    echo "package ships without lib/urma (build host had a devel-only urma"
    echo "install), copy a provider set of a matching stack version into"
    echo "lib/urma/ on the target, or run with USE_SYSTEM_LIBS=1."
    echo
    echo "NOTE: the RaSocket control-plane provider (libra.so preferred, or"
    echo "libhccp.so; same ABI, UMC_OOB_MODE=ra_socket by default) is optional:"
    echo "bundled when present at build time, resolved on the run host by"
    echo "run_server.sh (package lib/, ldconfig, /usr/local/Ascend/driver),"
    echo "and — when absent — replaced by the server's HAL-direct backend"
    echo "(libascend_hal.so, shipped with the run host's Ascend driver)."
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
