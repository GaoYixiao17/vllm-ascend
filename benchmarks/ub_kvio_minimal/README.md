# Minimal NPU single-sided Host-memory experiment

> **跑冒烟看这里**:[B_STACK_RUNBOOK.md](B_STACK_RUNBOOK.md) —
> 从源码包到 PASS 的 B 栈(native)完整操作流程,含故障对照表。
> **设计思路与参考代码仓**:[UBG_DESIGN_NOTES.md](UBG_DESIGN_NOTES.md) —
> agent 交接文档:为什么这么设计、硬契约、代码地图、参考仓索引。
> 本文件保留设计、契约与 UB-C 文件流兼容说明。

Status on the tested A5 environment (2026-11-12): resource initialization and
remote MR import succeed, but 576-byte NPU GET/PUT do not pass. GET returns
SendWait `0x3002`; PUT returns `0x0302`, and verified Host bytes remain unchanged.
Reciprocal RM import and a same-host PUT control also fail. This reproducer
must not be treated as a validated transport backend.

This standalone diagnostic uses the existing `nids_container_e2e` GetPutBatch
and SendWait kernels. It skips the DsaKvGather planner and the unavailable
`kv_hash_staged_server`. It does not change the vLLM integration.

`host_server.c` registers 32 MiB of Host memory through native URMA, exports its
actual segment and jetty metadata, and answers control commands. It never posts
a CPU READ/WRITE work request. `npu_client.py` registers a small NPU buffer and
submits GET (`0x46`) and PUT (`0x45`) from the NPU kernel. The control channel
carries commands and verification replies only; no KV payload travels over it.

## Control plane: RaSocket (default) or TCP

Machines on this fabric are addressed by their URMA EID — full IPv6-shaped text
such as `0000:0000:0048:0a80:0010:0000:0a64:0a0a` whose low 32 bits embed the
device IPv4 (`0a64:0a0a` = 10.100.10.10). On an **NPU host** that IPv4 lives in
the Ascend device's network namespace, so **host TCP cannot route between the
two machines**: the default control plane is HCCP **RaSocket**
(`UMC_OOB_MODE=ra_socket`), whose listen/connect/send/recv calls are proxied
through the HDC mailbox into the device namespace — the same channel UMC's
`oob_mode=ra_socket` bootstrap uses. The server dlopen's the RaSocket provider
at run time (bundled by `package_server.sh`).

**Pure-CPU UB server hosts (a udma device, no NPU — an ASU-class machine) are
a different story**: they have no Ascend device, hence no HDC, no AICPU
rdma socket service — RaSocket cannot exist there in any form, no matter
which library is wrapped (not a deployment error; it is the architecture).
On these hosts use **`UMC_OOB_MODE=ras_tcp`**: a plain TCP listener whose
accept path consumes the 256-byte RaSocket connection frame the NPU client's
device side sends right after the TCP handshake (192B NUL-padded tag + 64B
NUL-padded decimal phyId text — `RsSocketTagSync`/`RsAllocClientConnNode` in
hccp's rs_socket.c), so the **client keeps running the default
`--oob-mode ra_socket` unchanged**: its connect is proxied from the Ascend
device namespace onto the fabric's L3, which routes the device-side kernel
TCP straight to the server host's kernel TCP (UB-G's L3 is an IP network;
the reference kv server on ASU works exactly this way). The reference server
never replies to the frame when its white-list is disabled and the device
side treats tag-sync as connection-complete, so the smoke server only drains
and verifies the frame, then both ends speak the plain line protocol. If the
fabric carries no host-level IPv4 routing, `UMC_OOB_MODE=tcp` (client
`--oob-mode tcp`, both ends host TCP) remains the IP-reachable-lab fallback;
the launcher skips the RaSocket provider search in both TCP modes.

**Zero-configuration ASU runs.** The launcher defaults make the intended
deployment the no-env run:

```bash
./run_server.sh udma1 :: 29761 endpoint.yaml
```

`USE_SYSTEM_LIBS` defaults to `auto` (system liburma in the ldconfig cache
wins — the usual pure-CPU UB host case), `UMC_OOB_MODE` defaults to
`ras_tcp` on udma devices without an Ascend driver, and `BIND_IP ::` binds
every local address. `UMC_JETTY_TP` also auto-defaults to `rtp` on
pure-CPU UB hosts (their only deployment shape is cross-switch UB-G; the
reference ASU server defaults the same way) — set `UMC_JETTY_TP=ctp` to
override. No server-side client knowledge is required anywhere: the
endpoint file's `peer_tp_handle` is appended at runtime after the
connected client announces its EID over the control plane
(`UMC_PEER_EID` remains an optional shortcut for file-copy deployments
that want a complete file before any client exists). The client side
needs no matching flag: an unset `--jetty-tp` follows the endpoint file's
`transport:` field, and an explicit value that contradicts it is rejected
with guidance instead of the silent empty-CQ hang a mismatched pair
produces. Explicit values still override each default.

**BIND_IP `::`** is production parity with kv_hash_staged_server's
`--bind ::`: one dual-stack wildcard listener accepts connections addressed
to any local IPv4/IPv6 address, so the server never needs to know its own
fabric IP and the "EID low 32 bits is a fabric node id (255.x.x.x) that
cannot be bound" failure class cannot occur. `IPV6_V6ONLY` is explicitly
disabled per socket, which also neutralizes a `net.ipv6.bindv6only=1`
sysctl that would otherwise silently drop IPv4 peers. The NPU client's
`--server-ip` then carries whichever server address is routable from the
device namespace (usually the fabric NIC's real IPv4; EID text only on
hosts whose EIDs embed a routable IPv4). Concrete-IPv4 BIND_IP also still
works; EID text remains the form for A5-class RaSocket servers, where it
doubles as the rdev local_ip.

The RaSocket API lives in two same-ABI provider libraries: **`libra.so`** —
the RA library shipped with CANN (the NPU side has it; production stacks
such as HCCL and shmem dlopen it) — and `libhccp.so`, the hcomm build of
the same source. Builds export the symbols under v1 CamelCase
(`RaSocketInit`) or v2 lowercase (`ra_socket_init`) names; both are tried.
The launcher, the server binary and the client all resolve the provider in
the same order: an explicit `UMC_HCCP_LIB=<path>` override (a failing
override is a hard error), this package's `lib/` dir, the ldconfig cache,
then a bounded scan of `/usr/local/Ascend/driver` — libra outranks libhccp
when both are present. The launcher (`run_server.sh`) performs the search
before exec'ing the binary, appends the found library's directory to
`LD_LIBRARY_PATH` (bundled `lib/` keeps precedence), and prints
`RaSocket provider: <path>` — so a package built on a host without the
driver picks up the run host's libra.so automatically.

When no RA library exists — the server host's case: Ascend driver but no
CANN — the server falls back to its **HAL-direct backend**: libra/libhccp
are themselves only RPC shims over HDC, whose entry points live in
`libascend_hal.so`, a **driver** component present on every host with the
Ascend driver. The backend speaks the same wire protocol (opcode RPC to
the AICPU rdma socket service) directly against `libascend_hal.so`, so the
server needs no provider file at all; the startup banner then shows
`backend=hal-rpc`. Optionally force the HDC service type with
`UMC_HDC_TYPE=6` (default; shmem's classic RDMA service) or `18` (V2
multi-process service). The build host and run host may differ (the package
is relocatable; the bundled liburma must match the run host's ubcore kernel
driver, else `USE_SYSTEM_LIBS=1`), and the run host must carry the Ascend
driver anyway (URMA, the HDC mailbox and the HAL backend all need it).
Otherwise copy the provider off a node that has it — into the package's
`lib/` dir, or pointed at with `UMC_HCCP_LIB`, or given to the packer via
`HCCP_LIB=<path>`.

One more dlopen'd dependency the packer handles explicitly: liburma loads
its **device providers** from an `urma/` directory *sibling to the loaded
liburma.so* (its own path via `dladdr` + `/urma`), and only sysfs devices a
provider matches become URMA devices. `ldd` cannot see them, so the packer
stages the provider set it finds next to the resolved liburma into the
package's `lib/urma/` — exactly the scan directory of the bundled copy. A
package without `lib/urma/` (build host had a devel-only urma install)
enumerates **zero devices** on the target: every DEVICE argument then fails
with "No such device" no matter the name. Remedy on the target: drop a
provider set of a matching stack version into `lib/urma/`, or run with
`USE_SYSTEM_LIBS=1` when the host has its own urma stack. The authoritative
device names on any host are `cat /sys/class/ubcore/*/ubdev` and
`ls /dev/uburma/` (what `urma_admin show` reads).

The NPU client keeps using CANN's own libra.so (found through the CANN
environment's `LD_LIBRARY_PATH`) — no change is needed there.

Both RaSocket ends must use the same connection tag (`kvio-smoke`, hardcoded on
both sides) and the server needs `UMC_PHY_ID=<n>` (default 0): the Ascend
device index whose namespace owns the EID — the same index the NPU client
passes to `ub_init` as `phy_id`.

## Run

Requirements: two A5 machines with a configured UB fabric, matching
URMA/CANN drivers, native URMA development headers on the Host server,
libra.so (CANN's copy) on the NPU machine for the client, and, for the
optional zero-compile smoke only, the Python 3.12 NIDS bundle in the NPU
container (the recommended native client below needs none of it). The
server host needs only the
Ascend driver (its libascend_hal.so carries the HAL-direct RaSocket
backend). The initial target is one 576-byte
IO. Do not increase the count until both operations pass.

On the remote Host, using the device name corresponding to its intended EID
(`gcc -ldl` is required for the dlopen'd control plane):

```bash
gcc -O2 -Wall -Wextra -Werror -I/usr/include/ub/umdk/urma host_server.c \
    -L/usr/lib64 -lurma -ldl -o host_server
./host_server udmac0d1e2 0000:0000:0048:0a80:0010:0000:0a64:0a0a 29761 endpoint.yaml
```

BIND_IP takes the server's own EID text (or plain IPv4 for TCP labs). The
URMA device name (`urma_admin show`) and `UMC_PHY_ID` must select the same
physical device that owns that EID.

`bash csrc/kvio_urma/build_env.sh --with-server` from the repository root
compiles the same binary (honoring URMA_INC/URMA_LIB overrides) next to the
native artifacts; `bash benchmarks/ub_kvio_minimal/package_server.sh` bundles
it with the URMA and RaSocket provider (libra.so/libhccp.so) closures for
deployment without a compiler.

`bash benchmarks/ub_kvio_minimal/build_e2e.sh` is the end-to-end wrapper
around those pieces: `--stage server` (default) runs the contract tests,
compiles host_server and produces the ASU tarball in one command;
`--stage native` adds the kvio_urma native stack and the kvio-ubc wheel;
`--stage archive` emits the `git archive` source tarball for the A5 relay
transfer (and warns when the worktree is dirty). `--stage audit` prints the
layer map — which layers rebuild from this repository and which are the
prebuilt, pinned NIDS bundle (commit 93cfae2: the UMC core, bridges, python
modules and the vendor package's host/proto/api `.so`; the AscendC kernel
sources are committed but a kernel rebuild belongs to the CANN opbuild
pipeline). Nothing under `nids_container_e2e/` needs rebuilding for this
smoke: no source feeding those artifacts changes on this branch.

For the UB-G (cross-switch, RTP) variant the transport switch is all a
server needs — no client EID. The client announces its EID over the
control plane right after connecting, and the server appends
`peer_tp_handle` to the endpoint file at that moment (copy the file into
the NPU container after the client has connected at least once, or use
`UMC_PEER_EID=<client-eid>` to have the complete file from startup for
file-copy deployments). EID text, `::ffff:`-mapped text and plain IPv4
are all accepted.

```bash
UMC_JETTY_TP=rtp \
    ./host_server udmac0d1e2 0000:0000:0048:0a80:0010:0000:0a64:0a0a 29761 endpoint.yaml
```

Wait for `READY`. Registrations and jetty IDs are valid only for that
live process.

Inside the NPU container (addresses are EID text; `--device` doubles as the
RaSocket phy_id):

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /vllm-workspace/vllm-ascend/nids_container_e2e/env.sh
export ASCEND_CUSTOM_OPP_PATH=/vllm-workspace/vllm-ascend/nids_container_e2e/vendors/vllm-ascend_transformer
export UMC_URMA_DEVICE_NAME=udmac0d1e2
timeout 100 python3 -u npu_client.py \
    --local-ip 0000:0000:0048:0a80:0010:0000:0a14:0802 \
    --server-ip 0000:0000:0048:0a80:0010:0000:0a64:0a0a \
    --counts 1 --rounds 3 \
    --result npu-result.json > client.log 2>&1
```

No endpoint file is passed anymore: the client pulls every bootstrap fact
(EID, jetty id, qp key, mem key, remote address, peer TP handle) from the
live server over the control plane (`DESC` right after connecting), then
feeds the runtime's YAML interface from memory (`/dev/shm`, deleted after
`ub_init`). An optional `--endpoints <snapshot>` only pre-selects the
transport type before the server is asked; the server's own
`endpoint.yaml` remains a human-readable snapshot of the same values.

The client defaults to the RaSocket control plane too
(`--oob-mode ra_socket`, also selectable via `UMC_OOB_MODE`); `--oob-mode tcp`
connects the server's embedded IPv4 instead. This control-plane choice is
independent of the UMC data-path bootstrap, which now also travels the
control plane (DESC) and only takes the runtime's YAML input shape
in-memory.

UB-G clients switch the transport-point type with `export
UMC_JETTY_TP=rtp` or `--jetty-tp rtp`, or simply leave `--jetty-tp` unset:
it then follows the RTP server's endpoint file (the server's own default
on pure-CPU UB hosts). A value that contradicts the endpoint file is
rejected with guidance. The profile stays `ubc` on both paths; nothing
normalizes CTP into RTP, and mismatched sides are refused rather than
left hanging with empty CQs.

## UB-G with the native client (no NIDS bundle)

`npu_client.py` above drives the pinned prebuilt NIDS/UMC bundle
(`nids_container_e2e`, commit 93cfae2) — a zero-compile convenience smoke.
The recommended UB-G path reuses the UB-C-validated native operators
instead (`csrc/kvio_urma`): the queue/WQE engine is transport-agnostic, and
UB-G adds only the endpoint transport declaration plus the peer TP handle,
both already implemented (`endpoint.hpp`, `runtime.cpp`'s RTP EXP import).
No `nids_container_e2e` library, vendor package or `ASCEND_CUSTOM_OPP_PATH`
is involved; the pool loads `libkvio_urma.so` and `kernel.o` by path, and
the control plane is plain TCP to this same host_server (CLEAR/CRC/QUIT).

On A5 (aarch64, CANN 9.1, bisheng, URMA UMDK devel), build the native
tier plus the companion wheel — everything lands in `~/kvio-build`:

```bash
bash csrc/kvio_urma/build_env.sh --tier native --with-wheel
python -m pip install --no-deps --no-index --force-reinstall ~/kvio-build/kvio_ubc-*.whl
```

Wheel rebuilds carry a source-derived version (`0.1.0.g<sha>`), so pip
upgrades normally; `--force-reinstall` stays as a belt-and-braces
option, and `--no-index` keeps the install fully offline. The wheel is
only the Python wrapper layer
(`ubc_kv_ops.aiv_init_wire/aiv_attach/local_eid`). The C++ context
methods they call live in the main `vllm_ascend_C` extension
(`csrc/attention/dsa_kv_gather/urma_context.cpp`, compiled when
SOC_VERSION is ascend950), so **rebuild the vllm-ascend package itself
when updating from an older source tree** — a stale `vllm_ascend_C`
fails `--bootstrap` with `initialize_wire` missing on the
`kvio_ubc.Context` class. Keep the rebuild offline too: all
dependencies (vllm, torch, torch_npu) are already installed, and
dependency resolution would try to reach the package index:

```bash
python -m pip install --no-deps --no-build-isolation --force-reinstall -e .
```

`--force-reinstall` without `--no-deps` re-resolves and re-downloads
every dependency, which is the usual source of a connect timeout on
air-gapped hosts.

On the ASU host, build and start the RTP exporter with no client
identity at all (the smoke needs only `host_server`, not the wheel).
Two ways to get the binary:

```bash
# (a) build on the ASU itself (needs gcc + the URMA UMDK headers):
bash csrc/kvio_urma/build_env.sh --tier cpu --with-server

# (b) build on A5 and ship the binary back (no compiler needed on
#     the ASU; the binary is a single static-ish gcc artifact — only
#     a matching architecture and liburma at run time matter):
#   on A5:  bash csrc/kvio_urma/build_env.sh --tier cpu --with-server
#           tar czf kvio-host-server.tar.gz -C ~/kvio-build host_server
#           scp kvio-host-server.tar.gz <ASU>:~/
#   on ASU: mkdir -p ~/kvio-server && tar xzf kvio-host-server.tar.gz -C ~/kvio-server
```

Then start it (no `UMC_OOB_MODE`: a pure-CPU UB host auto-selects
`ras_tcp` — a plain TCP listener that drains the 256-byte RaSocket
connection frame each client sends after the handshake):

```bash
UMC_JETTY_TP=rtp ~/kvio-server/host_server udma1 :: 29761 \
    ~/kvio-server/endpoint.yaml
```

The first success marker on the server console is
`RaSocket-wire frame consumed: tag=kvio-smoke peer_dev_id=<id>` when
the A5 client connects. On the ASU verify the binary's runtime deps
with `ldd`: it needs `liburma.so.1` (resolve via the ASU's own URMA
stack — do not copy A5's liburma over a mismatched driver stack) and
a glibc at least as new as the A5 build host's; a GLIBC version error
means the ASU userspace is older — build on the ASU instead (option a).

The client's transport point toward the server only exists after the
client creates its local jetty/QP — the driver builds it then — so a
UB-G endpoint file cannot be pre-completed at startup. The server
resolves the peer TP lazily, when the client announces itself; the
endpoint file is never copied to the client. The smoke driver reads the
build outputs from `~/kvio-build` automatically, so the whole client
side is one command:

```bash
python benchmarks/npu_urma_minimal/native_backend_e2e.py \
    --bootstrap --server <ASU-ipv4> --port 29761
```

The bootstrap is two-phase because of the TP timing above, and the
client speaks the wire handshake the production server expects — the
256-byte RaSocket connection frame (tag `kvio-smoke` + decimal
physical device id, NUL padded) is sent before the first command:

1. the client queries `TRANSPORT` and follows the server's answer
   (`--transport rtp` additionally asserts it);
2. phase 1 creates the local jetty/QPs and registers regions — no
   import yet — then reads the local jetty's EID back from the QpKey;
3. `NDESC <local-eid>` announces the EID and requests the descriptor in
   one round-trip: the server looks the TP up toward that EID (newest
   list entry) and answers `DESC <eid> <jetty> <qp-key> <mem-key>
   <addr> <size> <tp>`;
4. phase 2 imports from that live answer and loads the kernel.

The endpoint-file flow (`--endpoint endpoint.yaml`, no `--bootstrap`)
still works for UB-C file-copy deployments: the first announced EID
completes the file's `peer_tp_handle` line server-side.

`benchmarks/ubc_fuse/` exercises the same transport through the fused
`UrmaGatherPool` once `torch.ops._C_ascend.dsa_kv_gather.urma` is
registered (build the extension per its README). An RTP import failure
surfaces as `tpn=0` or EINVAL in the client log — the full contract,
including the fixed zero PSN and the newest-TP-entry selection, is in
`csrc/kvio_urma/README.md` under "RTP (UB-G) import contract".

In TCP control mode the server serves multiple clients concurrently
(up to 32 control connections; one A5 host brings at most 16 NPU/EID
peers). Clients are tracked by EID per connection: `QUIT` closes only
that client's connection, and a re-announce of the same EID from a new
connection is the P→D instance swap — the TP list is re-queried and the
newest entry selected, the stale old-TP handle is never reused. In the
default `ra_socket` mode the legacy single-client behavior is
unchanged: `QUIT` terminates the server. Use `--operations PUT
--rounds 1` with `npu_client.py` to diagnose writes independently. The
optional `--reciprocal-import-log client.log` asks the server to import
the first actual NPU jetty logged by this same process. This is an
experimental diagnostic for RM reciprocity, uses this bundle's token
value 4242, and depends on its log format. The default test does not
require log parsing.

After a passing 576-byte test, restart the Host server for the
file-copy flow (fresh metadata), or simply rerun the bootstrap flow
(nothing is cached client-side), then run `--counts 1 16 4096
--rounds 3`.

## Oracles and memory use

Success requires zero GetPutBatch and SendWait results, exact NPU payload bytes,
unchanged local guards, and exact remote bytes plus all guards across the
32 MiB registered Host segment. Payload patterns change by operation and round.
Remote block `j+1` starts at `(j+1)*4096`; each transfer is 576 bytes. The hash
table capacity is deliberately below four to select arithmetic addressing.

The largest NPU payload is 2.25 MiB plus 128 guard bytes. The PyTorch allocator
is capped at 256 MiB, **which does not cap the external NIDS runtime**. The
runtime separately allocates staging, flags, queue resources and diagnostics
(observed staging about 185 MiB and dump workspace 75 MiB). This is a small
operator experiment, not a model load, performance benchmark, or GLM Decode
validation. JSON records distinguish local payload matches from remote writes.

The YAML exporter follows the installed CANN `hccp_ctx.h` UB QpKey convention
(24-byte jetty ID and transport mode, padded to 32 bytes). MemKey bytes and size
come from `urma_get_seg_ctx`, not a guessed memory key. Verify ABI compatibility
before using a different driver. Endpoint files contain live memory metadata;
keep them within the experiment machines.
