# Persistent native URMA backend for sparse KV offload

This backend connects the existing KVIO device descriptor planner, demand
Gather, historical tail-prefix initialization, and accepted-page writeback to
real A5 AIV single-sided access to remote Host DRAM. It does not call NIDS,
the vendor UMC GetPutBatch/SendWait, CPU payload WR APIs, or the mock payload-copy kernel.
The existing planner class is reused only to generate its device descriptor ABI.

Architecture and the 2026-11-15 validation scope are summarized in the
[KVIO architecture and UBC validation record](../../docs/source/developer_guide/Design_Documents/kvio_ubc_architecture_and_validation.md).

The fused Gather's wait-kernel core occupancy (CQ polling on AIVs) and the
three incremental schemes to remove or hide it — fold-into-finish serial
sweep, stream-ordered AICPU sleep-poll operator, inter-layer early issue —
are analyzed in
[dsa_kv_gather poll de-occupency](docs/dsa_kv_gather_poll_offload.md).

## Supported initial scope

- Ascend950DT / CANN 9.1.0, UB_CTP or UB_RTP transport-point type, one dedicated live token-none Host segment.
- TP1/2/4/8 configuration with PP/PCP/DCP1 and prefetch disabled. Optional MTP is restricted
  to eager `mtp`/`deepseek_mtp` with three speculative tokens.
- Packed byte KV, including a tested 656B main plane, and separate BF16 K/RoPE.
- Dynamic device IO count, zero-IO no-op, bounds/overflow checks, persistent
  SQ/CQ phases, partial and multi-chunk descriptors, sticky failure publication.
- Device-generated accepted-tail PUT descriptors. Dirty bits clear only after
  CQ completion and generation validation; failures poison subsequent Gather.

The real A5 transport contract has passed four-row MTP descriptor and accepted
writeback tests, including zero IO, TopK 2048 and speculative-page guards. This
does not establish successful model generation or draft acceptance. The reduced
GLM MTP model experiment is separate. Dedicated single-card Eager/Graph checks,
including the companion library and fused Gather, are recorded in
`torch_extension/README.md`. Those transport checks do not establish prefetch,
full-model Decode correctness or model performance.
Admission checks reject unsupported combinations.
KVIO uses native URMA only. Legacy `kvio_mock` configurations are rejected.

### Endpoint transport admission (UB-C and UB-G)

UB-G is not a separate profile: both paths keep the `Ubc` profile and
`nicPosition=NETWORK_OFFLINE`; the only divide is the transport-point type.
UB-C (same superpod direct) uses CTP and relies on link-layer reliability;
UB-G (cross-switch) uses RTP for end-to-end reliability. The queue and WQE
wire layouts are transport-type agnostic.

Initialization requires a local priority slot whose `priorityInfo` transport
type matches the selected kind; the slot is looked up from device caps, never
hardcoded, and the kind is resolved once so JFS priority and the later import
cannot disagree. Imported transport types remain ABI4's values, checked
against the SDK's `URMA_RTP`/`URMA_CTP` enums at build. Single-peer endpoint
files should explicitly include `transport: UB_CTP`/`UB_RTP` (or the numeric
`tp_type: 1`/`tp_type: 0`); all present declarations must agree. Explicit
declarations, unknown/empty values and duplicate fields are rejected before
RA/QP creation. This is the existing limited exporter format, not a general
YAML parser.

The transport kind is resolved as: endpoint declaration, then an optional
`UMC_JETTY_TP=ctp|rtp` environment override that must not contradict an
explicit declaration. Nothing normalizes CTP into RTP implicitly, so a
cross-switch deployment must request RTP explicitly — a silent CTP default
over a switch will hang with empty CQs. Older files containing only
`cluster.protocol: UB_PROTO` (or no transport declaration) retain the CTP
default and log `endpoint_protocol=legacy-default`; opaque exported keys do
not attest to the peer protocol.

### RTP (UB-G) import contract

RTP imports always take the extended `JETTY_IMPORT_MODE_EXP` path with an
explicit TP configuration: CANN 9.1's compatibility layer forwards plain
imports with an all-zero TP config and the kernel rejects them. The local TP
handle comes from `RaCtxGetTpInfoList` queried with the RTP flag from the
context EID (driver-assigned at `RaCtxInit`) towards the peer EID; the newest
list entry is selected to skip TPs stranded by abnormally exited processes,
and `UMC_TP_INDEX` overrides the selection for triage. The peer TP handle
arrives out of band, never guessed: the file-copy flow reads it from the
endpoint file the exporter completed (`UMC_PEER_EID`), and the wire flow
reads it from the live `DESC` answer (below) — a zero handle fails
import with EINVAL. Both ends use a fixed zero PSN so published and imported
values cannot diverge. TP retransmission attributes are never set from user
space — the firmware rejects those calls (128100/EINVAL) and kernel defaults
apply. After import, a zero `tpn` is rejected immediately: it means the TP
never activated and every WQE would be dropped with empty CQs (0x3002).

### Wire bootstrap (UB-G, two-phase)

The TP toward a client exists only after that client creates its local
jetty/QP — the driver builds it then — so no UB-G endpoint can be complete
before the client boots. The native library therefore splits `open()` at the
import boundary for deployments without a copyable endpoint file:

* `kvio_urma_create_wire(device, name, transport, lanes, window, regions,
  count, &out, err, cap)` — phase 1: device checks, RA context, local
  jetty/QPs (priority slots chosen from the transport argument: 0 RTP,
  1 CTP, -1 defers to `UMC_JETTY_TP`) and region registration. No import.
* `kvio_urma_local_eid(out, text, 40)` — the created jetty's EID in colon
  text, captured from the QpKey: exactly the fact the server's TP lookup
  keys on, so the announce needs no user-side configuration.
* `kvio_urma_attach_wire(out, desc_line, kernel, err, cap)` — phase 2:
  `parse_desc_line` parses the server's `DESC <eid> <jetty> <qp-key>
  <mem-key> <addr> <size> <tp>` answer, the transport answer must agree
  with phase 1 (a mismatch means stale priority slots — the 0x3002
  signature), then import, metadata upload and kernel load complete the
  context exactly as `open()` would.

The OOB control round-trip (`NDESC <local-eid>` → `DESC ...`) runs between
the two phases; the smoke driver is
`benchmarks/npu_urma_minimal/native_backend_e2e.py --bootstrap`.

## Memory and stream ownership

`runtime.cpp` exposes an internal C API without a PyTorch C++ ABI dependency.
Python now calls the separately built [UBC companion library](torch_extension/README.md):
`ubc_kv_ops` owns initialization and `ubc_kvio_ext` registers
`torch.ops.kvio_ubc.npu_get_put_batch/npu_send_wait/npu_gather`.
The companion extension depends on the target PyTorch/torch_npu ABI and uses
`OpCommand` to enqueue native launches on the current NPU stream. There is no
Python ctypes transport fallback. The worker owns its RA context, remote imports, per-AIV QP/CQs,
NPU queue state, immutable GET/PUT argument blocks and descriptor registrations.
Initialization and binding happen once. Submit only launches kernels onto the
current PyTorch NPU stream; it does not read device descriptor counts on CPU,
allocate, register, or synchronize the host on each transfer.

When HCCL already provides a usable online RA/HDC service in the same process,
the backend borrows that service. It never calls `RaDeinit` or closes HCCL's
TSD child. Otherwise it starts and owns the RA/TSD service itself. The caller
must keep a borrowed service alive until the native backend has closed. One
persistent backend is owned by each model worker. The hardware lifecycle probe
tests owned and HCCL-borrowed NPU GET/PUT, closes the native contexts, and checks
that HCCL remains usable afterward.

RA/HCCP context initialization uses the physical device ID resolved by ACL.
The caller's logical device ID is retained for stream/runtime ownership. This
matters when an engine sees physical card 1 as its only visible logical card 0;
the real transfer contract has also been tested with that visibility mapping.

Transactions serialize planners, staging buffers and consumers across threads
and streams using a lock and stream events. Caller cache tensors and workspaces
stay alive until device drain and QP teardown. Native close never calls
aclInit/aclFinalize/aclrtResetDevice on the caller's ACL runtime. A failed close
retains ownership for an explicit retry.

A device polling timeout (`-55`) poisons the context but does not cancel posted
WQEs. Kernel/stream completion alone does not establish that the NIC has stopped
accessing the registered buffers. Close drains the device, destroys every local
QP, then unregisters memory. QP destruction failure preserves registrations for
retry. The remaining acceptance requirement is to establish, for the deployed
SDK/provider, that successful `RaCtxQpDestroy` quiesces all outstanding DMA before
returning. Until then, timeout recovery is not proven safe for buffer reuse.

### Timeout acceptance without network disruption

Run after the model experiments have released the reserved device, in a separate
client process with its own RA/QPs, dedicated Host exporter, and small disposable
MRs. Do not inject into the model's process, borrowed RA service, endpoint, or
remote segment. Keep production library/kernel artifacts unchanged. Do not reset
a device, stop an HCCP service, modify a route/port, or kill/unregister the exporter.
Pausing the exporter process does not reliably stall RNIC-serviced memory access.

The bounded, non-network experiment can validate software timeout handling:

1. In separate test artifacts, preserve the real CQ address and direct only the
   test kernel's CQ polling address to retained scratch memory containing an
   explicitly not-ready owner phase. Issue a bounded batch through the actual
   QP/SQ. Observe `-55`, a sticky failure, and sanitized ready routes. Do not use
   an invalid address, alter live CQ contents, or alter the real provider mapping.
   Correct scratch owner phases are required across ring wrap; zero-filled CQ
   memory is not universally a not-ready fixture.
2. Inspect/drain the real CQ with a separate bounded test-only verifier, keeping
   all MR buffers, real queues, scratch CQ and the exporter alive. Account for
   every issued WQE and check CQ error status. A software producer/consumer gap
   against the scratch CQ is not evidence of outstanding hardware DMA. If real
   completions cannot be accounted for, stop with resources retained; do not
   unregister/reuse memory or force process exit to turn the run into a PASS.
3. After all issued WQEs have real successful completions, verify normal close
   order. A process-local test interposer may reject one `RaCtxQpDestroy` call
   without invoking the provider; check that MR unregister is not reached and a
   retry succeeds. This tests ownership/error handling after a drained timeout,
   not cancellation of outstanding DMA. Repeat READ/WRITE, ring wrap and 1/64 AIV.

A small poll budget against the real CQ is another possible software-timeout
test, but may never time out on a healthy link. Neither method creates a real
link failure. No existing acceptance script performs the scratch-CQ fault; this
recipe requires isolated test artifacts, not a production fault-injection switch.

For the separate outstanding-DMA teardown acceptance, first obtain the deployed
SDK/provider contract for successful `RaCtxQpDestroy`: does it stop both local
DMA and already-issued remote accesses before return, and what retry/cancel
procedure applies after timeout? An explicitly supported, context-scoped fault
or cancellation API would allow testing without modifying shared networking.
Until that contract exists, keep **real disconnect/outstanding-DMA quiesce and
safe buffer reuse after timeout pending**. Do not run production close through
MR unregister while DMA ownership is unknown. Retain the process and exporter
allocations until all real WQEs complete or a documented recovery establishes
quiescence; an OS process kill is not a demonstrated substitute.

Once the contract authorizes outstanding-work teardown, use retained buffers
and a test interposer that stops before MR unregister to observe canaries after
QP destruction. Check READ destinations and WRITE targets at stated intervals,
record actual CQ/SQ state, SDK/provider versions, destroy results and MR teardown
order. A quiet finite observation window only establishes "no late mutation
observed"; it cannot prove the provider guarantee or justify freeing an unknown
DMA target. Confirm HCCL coexistence separately after the isolated case passes.

KV buffers are registered directly. `aclrtMemGetAddressRange` identifies each
underlying allocation, and the worker registers that complete allocation with
`nonPin=1`. Exact registration of an internal caching-allocator slice can fail
with rc=528101; registering its owning allocation passed the isolated A5 test.
The allocation registry deduplicates aliases by device, base and size, checks
that each logical region fits within one allocation, and retains registrations
until QP teardown. It never expands an arbitrary pointer by blind alignment.

AIV WQEs reference the logical tensor address directly. There is no explicit
bounce mode or per-transfer payload copy. One WQE is outstanding per AIV; earlier
high-window standalone microbenchmark bandwidth does not describe this backend.
ABI version 3 requires matching host and kernel artifacts. Runtime statistics
separate logical regions, physical registrations, registered address span and
explicit allocation overhead; registering existing HBM does not allocate it again.

The cold KV pool is represented by metadata-only `meta` tensors on A. It consumes
neither a full HBM mock segment nor a local CPU mirror. Additional fixed memory
includes SQ+two CQs (about 3 MiB/AIV in this configuration), descriptor workspace,
and a bounded device ingress staging tensor. The profile path reserves the
fixed queue/staging overhead; allocator and runtime overhead still need model
memory profiling. The exported B segment must cover the complete planned KV
layout; initialization rejects an undersized segment.

Remote cache addresses are deliberately not locally dereferenceable. Historical
tail prefixes use device-generated GET descriptors. Raw remote pointers must
never be passed into a local Triton load/store kernel.
Native tail-prefix preparation uses one device program to append a contiguous
descriptor prefix across requests and parities. It avoids the A5 Triton global
atomic-lock path that timed out on a repeated model request. Local tail copies
retain their parallel request/parity grid. The small hardware regression checks
32 pool reuses with two requests for BF16 and packed KV layouts.

## Build

Inside the existing A5 `test` container:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash /vllm-workspace/vllm-ascend/csrc/kvio_urma/build.sh \
  /usr/local/Ascend/cann-9.1.0 /tmp/kvio-native-20261112/build
```

Outputs: `libkvio_urma.so` and `kernel.o`. Keep them from the same source build
and SDK. No large vLLM wheel rebuild is needed for this standalone C API;
Python integration files must also be deployed into the loaded package.

`build_env.sh` next to `build.sh` is a convenience wrapper for moving between
machines: it discovers CANN, validates prerequisites (aarch64, bisheng, URMA
devel headers) and supports `--tier cpu` for running only the CPU contract
tests on any Linux with g++, plus `--with-wheel` / `--with-server` extras:

```bash
bash csrc/kvio_urma/build_env.sh --tier cpu            # any Linux, tests only
bash csrc/kvio_urma/build_env.sh --out ~/kvio-build     # full native build
bash csrc/kvio_urma/build_env.sh --with-wheel --with-server
```

## Export remote Host DRAM

The minimal exporter uses real native URMA segment/QP keys. On B:

```bash
umask 077
gcc -O2 -Wall -Wextra -Werror -I/usr/include/ub/umdk/urma \
  benchmarks/ub_kvio_minimal/host_server.c -L/usr/lib64 -lurma -o host_server
./host_server udmac0d1e2 192.168.0.214 29764 endpoint.yaml
```

Default Host allocation is 32 MiB for the integration test. An optional final
`BYTES` argument configures a larger dedicated registration, for example
`67108864` for 64 MiB. Choose actual model capacity from the worker's planned KV
layout and available Host RAM. The exporter must remain alive for the complete
worker lifetime. Copy its fresh endpoint file to A only after READY; never reuse
metadata from an exited exporter. Keep the file private and dedicate the segment
to one worker/job; this prototype does not implement multi-tenant namespaces or
remote lease recovery. QUIT ends the diagnostic exporter; native transfer itself
does not use its TCP control channel.

## Select the native backend

D-side additional config example; artifact paths are inside the container:

```json
{
  "sparse_kv_offload_config": {
    "enabled": true,
    "transfer_backend": "kvio",
    "lookup_backend": "turbo_lookup",
    "kvio_urma_endpoint": "/tmp/kvio-native-20261112/endpoint.yaml",
    "kvio_urma_library": "/tmp/kvio-native-20261112/build/libkvio_urma.so",
    "kvio_urma_kernel": "/tmp/kvio-native-20261112/build/kernel.o",
    "kvio_urma_device": "udmac0d1e2",
    "kvio_urma_aivs": 64
  }
}
```

Run the model with eager execution and disabled prefetch. Speculative decoding
must either be disabled or use the restricted eager MTP3 configuration above.
Use the existing `SfaRemoteD2HConnector` P/D workflow with connector extra config
`{"transfer_backend":"kvio","use_layerwise":true}` on both
sides; D uses the offload config above, while P leaves sparse offload disabled.
TP must be 1 and asynchronous scheduling disabled. The model's existing KV
quantization/layout and sparse-attention settings still apply.

The existing P/D TCP protocol still receives bounded prefill frame bytes on A's
CPU. For the main KV planes, the receiver now stages those bytes onto NPU,
executes native PUT to B, and GETs them back for the existing receipt/hash
verification. Indexer tensors retain their existing local-device path. Thus
P-to-D ingress transport is unchanged; NPU-to-B KV offload is real URMA.

## Reproduce the real integration test

Start a fresh default-size exporter on B and copy its endpoint into the container:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /vllm-workspace/vllm-ascend
python benchmarks/npu_urma_minimal/native_backend_e2e.py \
  --endpoint /tmp/kvio-native-20261112/endpoint.yaml \
  --library /tmp/kvio-native-20261112/build/libkvio_urma.so \
  --kernel /tmp/kvio-native-20261112/build/kernel.o \
  --port 29764 --aivs 8
```

The script uses no model weights. It tests two sequential contexts (packed 656B
and BF16 512/64 planes), snapshot PUT, actual P/D producer/receiver delivery,
counts 0/1/7/65/2048, repeated Gather and ring wraps, historical tail GET,
accepted full-page PUT, dirty retention and sticky failure. Local payloads and
guards are checked byte-for-byte. B computes CRC over the entire 32 MiB Host
registration, compared to an independently maintained CPU reference image.
TCP CRC carries only verification data, never replacement KV payload movement.

The 8-AIV test intentionally runs enough descriptors to wrap every queue while
using little payload HBM. Runtime queries the available Vector Core count and
rejects excessive block counts. This is an integration proof, not a throughput
benchmark or full GLM Decode validation.

## Lifecycle and performance validation

`benchmarks/npu_urma_minimal/native_validation.py` provides two additional modes.
Start a fresh dedicated exporter on B and pass its current endpoint, library and
kernel paths as in the integration command above:

```bash
python benchmarks/npu_urma_minimal/native_validation.py lifecycle \
  --endpoint "$ENDPOINT" --library "$LIBRARY" --kernel "$KERNEL" \
  --port 29765 --aivs 64 --cycles 16
python benchmarks/npu_urma_minimal/native_validation.py benchmark \
  --endpoint "$ENDPOINT" --library "$LIBRARY" --kernel "$KERNEL" \
  --port 29765 --aivs 64 --device-events
```

Each process ends its diagnostic exporter with QUIT; start a new exporter and
copy its new endpoint before the next command. The lifecycle test checks alias
deduplication, allocation-span rejection, logical-window bounds, stream handoff,
GC/cache release, repeated rebuild and injected close-call failure/retry. It
does not deliberately fault the hardware or force driver teardown failures.

The benchmark uses 4096 independent 576B IOs in 4KiB pages, five warmups and
enough samples to wrap each lane's persistent queue. Local payload and guards,
completion status, and the complete remote Host registration are verified.
P50/P95 cover host C API submit, two kernels and stream synchronization; setup,
descriptor construction, reset and verification are outside that interval.
Optional NPU events measure the average span of 100 queued transfers separately.
Run two rounds at 8/16/32/64 AIV and reverse comparison order in round two.

`--memory-only` records initialization statistics, PyTorch memory, global free
HBM delta and an `npu-smi` process snapshot. Global deltas can include other
processes. Registered allocation span is existing mapped memory, not additional
HBM. `--historical` is an isolated benchmark adapter for an immutable ABI-v1
library/kernel pair; production accepts only ABI v3 and has no bounce mode.

## Synthetic two-layer Decode KV chain

```bash
python benchmarks/npu_urma_minimal/native_decode_chain.py \
  --endpoint "$ENDPOINT" --library "$LIBRARY" --kernel "$KERNEL" \
  --port 29765 --aivs 64
```

This exercises two layers with BF16 K/RoPE and packed FP8 656B KV, a 1024-token
remote source, one request pool, and changing counts 1/3/129/128/257/0/65/7.
Each case reuses the pool for a new synthetic request and runs the manager's
tail-generation reset. Physical page mappings and current KV values change.
The real resident-plan adapter feeds A5 sparse attention after native Gather;
outputs are compared against local-NPU SFA and an independent CPU oracle.
Historical-tail GET and accepted full-page PUT are followed by another Gather
and attention evaluation to check visibility of updated remote data. Local
guards, remote full-segment CRC and stable registration counts are checked.

These are synthetic eager KV/attention-chain checks. They do not run a model
scheduler, real weights, token generation, multi-rank communication or Graph,
and do not establish full GLM Decode correctness or TPOT.

## Shared storage backend integration

The manager and prefetch scheduler submit Gather and block PUT directly through
`UrmaKVBackend` or `MemFabricMappedBackend`. Shared submission functions preserve
stream ordering and tensor lifetime without a separate storage pool object.
URMA and mapped MemFabric retain separate data movement kernels.
The default MemFabric fused attention path remains available; explicit
`attention_backend="gather_sfa"` selects mapped Gather plus resident SFA.

Each TP rank registers its own resident HBM. Physical NPU IDs can select local
UDMA endpoints through `kvio_urma_devices`; endpoint names must be verified on
the target machine. The owner rank posts block PUT, and group errors prevent
dirty-state publication. Native prefetch remains disabled, and
`keep_device_kv_cache=true` is rejected.

This integration retains the ABI4 batched SQ publication and stalled-head CQ
polling kernel. CPU contracts and controller preparation are regression checks,
not evidence of full-model or serial TP8 Prefill/Decode acceptance. Local
Prefill registration and offline checkpoint/resume remain experimental and are
not included in this integration.

## Experimental fused logical Gather

This section describes the low-level `KVIOPrimitiveURMA` experiment. Its fused
entry points require matching native library and kernel builds. The unified
model path now always submits through `ModelTransfer` and the common runtime;
setting the legacy `kvio_urma_fused_gather` model option emits a warning and does
not bypass that path. Existing ABI4 descriptor GET/PUT entry points and their
SQ/CQ pipeline remain available.

The fused path launches logical READ followed by a single completion publisher,
instead of bind, transfer, finish and Triton finalize. READ derives each WQE
address directly from the shared logical slot/source plan. The publisher joins
all transfer AIVs through the stream launch dependency, copies ready routes,
merges sticky errors, updates counters and invalidates failed routes. It never
uses a spin barrier between AIV blocks. Ready buffers require 32-byte alignment.
Zero-IO plans skip queue initialization and status scans, while still executing
the two launches needed to publish ready routes and errors.
IO counts, slots and sources stay device-resident and refresh on graph replay;
scalar layer geometry and buffer addresses are captured as launch arguments.

The associated low-level attention guard can handle contiguous FP16/BF16/FP32
output with one out-of-place copy/mask kernel. The common model path retains its
NaN-safe output guard; low-level fused measurements do not establish the new
common model path's performance.

The native operator, storage pool and model validation tools accept
`--fused-gather`. Run identical hit/miss fixtures with and without this flag,
using matching artifacts, before enabling it in a model. CPU queue emulation
checks logic only; it does not establish device cache ordering, Graph replay,
cross-machine correctness or a latency improvement. Those remain hardware
acceptance requirements, and the option stays disabled by default.
