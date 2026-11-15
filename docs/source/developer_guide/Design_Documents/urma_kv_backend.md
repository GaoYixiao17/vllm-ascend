# URMA KV backend contract

The URMA backend adapts the staged addressing contract from
`dsa-offload-develop-kvio-gyx` at commit
`bf216eb13e4ec6bab1de0d3b06692bb628d337e8`.
The manager selects exactly one storage backend, without an intermediate pool:

```text
SparseKVOffloadManager
  -> MemFabricMappedBackend
  -> UrmaKVBackend -> UrmaModelStorage -> ModelTransfer
                                     -> UbcRuntimeAdapter / UmcRuntimeAdapter
```

The two arrows from the manager are alternatives. `storage_submission.py`
contains shared functions for stream ordering, tensor lifetime recording and
completion events, with no separate stateful storage object.

## Ownership

- The cache manager owns Lookup policy, resident allocation, MTP acceptance,
  complete-block eligibility, TP owner selection and stable ready-plan buffers.
- `MemFabricMappedBackend` owns mapped Gather/writeback submission and its
  transfer stream. Closing drains this stream before the manager releases
  mapped memory.
- The manager owns one `storage_backend`; `close_storage_backend` is its single
  storage shutdown entry point. Failed close retains resources for retry.
- `UrmaKVBackend` owns the local layout binding and the imported snapshot's
  block directory. A request binds producer block IDs to decoder block IDs;
  their numerical IDs need not match.
- `UrmaModelStorage` owns common Gather/tail/writeback policy. Its `ModelTransfer`
  translates logical model ranges to the common dense-slot descriptor ABI, then
  calls the same runtime GetPutBatch/SendWait contract for UBC and UMC.
  `native_storage.NativeUrmaStorage` is only a compatibility import of this same
  class, not a second implementation. The manager's historical `native_storage`
  attribute points to this common object for either runtime.
- Standalone snapshot-directory binding and model binding remain distinct
  lifecycle entry points, but both submit through the same runtime. Model binding
  uses an immutable static pool covering all layers and planes. Lookup/tail block
  generations remain manager-owned; the runtime does not allocate cache slots.
- `UmcRuntimeAdapter` owns the registered tensor references, device descriptor
  submission, task sequence and completion interpretation. The optional
  `ub_kv_ops` and `ub_kvio_ext` dependencies are loaded only when needed.

## Addressing

Remote storage keys include layer, plane and producer storage ID. Each maps to
a unique dense slot. The remote address is:

```text
GET: dense_slot * remote_stride + token_offset * token_bytes
PUT: dense_slot * remote_stride
```

PUT must use zero remote offset. The ASU implementation ignores this field on
PUT, so a nonzero offset cannot express plane separation. The layout determines
the registered MR ID and layer offset; callers must not assume that K/V are
always MR 0/1 or that the model ID is always zero.

The UMC runtime supports at most 16 business MRs. Share backing allocations across
layers and register their views with explicit byte offsets. Indexer scratch
cannot be reused until both the GET and the copy to its final cache complete.
The remote stride must accommodate every transferred block and agree with both
runtime read and write strides.

## Snapshot and request boundaries

Import validates version, layout identity, namespace, model identity, capacity,
generation and unique dense slots. Legacy staged manifests require an explicit
compatibility choice and the missing identity information; missing generation
must not silently become zero.

Binding and release happen at request boundaries. Releasing a decoder page
invalidates its binding before reuse; it does not free or overwrite the immutable
ASU snapshot. Dynamic ASU block allocation and Decode writeback publication need
an additional server allocation/commit contract.

## Submission and completion

UBC and UMC both use companion modules for initialization and `torch.ops` for
device submission. UBC loads `ubc_kv_ops` / `ubc_kvio_ext` and dispatches through
`torch.ops.kvio_ubc`; UMC loads `ub_kv_ops` / `ub_kvio_ext` and dispatches through
`torch.ops._C_ascend`. UBC's separate namespace and explicit custom-class context
allow both libraries to coexist. Its compiled extension owns the ABI4 native
library handle, registered tensors and queue context, and schedules launches
through torch_npu `OpCommand`. Python no longer calls the native C API through
ctypes. Build/install instructions are in `csrc/kvio_urma/torch_extension/README.md`.

Both adapters expose the same managed interface:

```python
binding = runtime.initialize(layout, local_regions, config)
ticket = runtime.get_put_batch(descriptors, "get", constraints=constraints)
completion = runtime.send_wait(ticket)
# Outside capture, at an explicit step boundary:
completion = runtime.check_completion(completion)
completion.wait_on()  # raises on failed completion
```

`AsuDescriptors` packs the vendor's `io_nums`, `cache_ids`, `storage_ids`,
`cache_offsets`, `storage_offsets` and `lengths`. Model/namespace are fixed at
initialization; the adapter supplies opcodes and owns task IDs. This is one
Python adapter API, not binary replacement of `ub_kvio_ext` operators.
Both adapters enforce a maximum of 16 backing MRs and 131072 descriptors.
Provider connection settings remain internal to their initialization.

`get_put_batch` returns a single-use ticket, not success. `send_wait` rejects
foreign, stale and already consumed tickets. A batch must be paired before
another submission; unresolved eager completion blocks workspace reuse and
close. The convenience `submit_batch` uses this same pair and resolves status
outside capture. Unknown submission/wait failures retain registrations and
poison further submissions. Original provider status tensors remain available
for diagnostics; callers consume the common `CompletionState`.

UBC currently launches a native kernel that both submits SQ work and drains CQ.
Its `send_wait` exposes that kernel's per-batch completion snapshots and stream
dependency; it does not launch a second CQ consumer or claim independently
overlapped submission. Task IDs advance through device tensor operations on
Graph replay, and zero-work batches do not consume a successful task ID.
UMC calls the actual GetPutBatch and SendWait separately. Its host status checks
and unverified vendor completion contract still prevent Graph capture; interface
parity does not remove that capability restriction.

`RuntimeAdapter` now implements registration ownership, immutable registration
fingerprints, MR/IO limits, stream affinity, descriptor bounds and generation
checks, submission tickets, quarantine, replay and close for both providers.
The provider hooks are limited to configuration/registration, address staging,
device submission and device completion/teardown. Both `send_wait` calls leave
nonempty work pending until the same `check_completion` boundary publishes
success; neither permits another batch or close before that check. Completion
ownership is checked in the common layer: foreign and already resolved pending
handles cannot release a newer batch. A replay retains all captured completions
until every plane has been checked, rather than releasing the workspace after
only the first plane.

The device validation expression is shared. UBC passes its status directly to
its DMA-gated operator. UMC must inspect the status before calling its vendor
operator until device-side failure gating is verified. This is a device-submit
limitation, not a separate descriptor bounds policy. Unsupported Graph capture
or replay raises explicitly and never falls back to Eager.

The model path also uses this runtime. `ModelTransfer` validates and converts
logical byte ranges into dense slots, in-block offsets and backing MR offsets on
NPU. UBC maps slots back to tightly packed segment addresses; UMC consumes the
slots with its configured fixed stride. Each compact UBC slot carries its actual
block size, so a smaller V block cannot be addressed using a larger K stride.

Model submission chains have one event-ordered stream owner. `submit_ordered`
uses the same GetPutBatch/SendWait pair, merges device completion into sticky
status and permits FIFO workspace reuse after device completion. It does not
insert per-layer CPU completion checks into UBC Graph. The ordinary standalone
API still requires explicit completion checks before reuse. Neither mode may
consume another mode's unfinished batch.

Model selection is `kvio_runtime="ubc"` (default) or `"umc"`, alongside
`transfer_backend="kvio"`. UBC takes the existing endpoint/library/kernel fields.
`kvio_runtime_config` supplies model ID, namespace and expected registration
settings; the actual UMC connection/profile/jetty configuration remains owned by
the installed `ub_kv_ops` configuration mechanism. UMC Graph remains explicitly
unavailable until its vendor device-gating/completion contract is verified; this
never causes a silent Eager fallback.

Resident layers share one backing allocation before model binding, with stable
per-layer views, plus a bounded registered ingress buffer. This keeps a 78-layer
model and MTP within the 16-MR limit. Profile allocations are explicitly separate
and cannot consume the real model arena. UBC's offset/size tables reserve up to
32 bytes per model layer/block in the HBM block budget.

Snapshot and P/D frame ingress publish complete blocks in batches. Unaligned
edge fragments read an already initialized block to NPU staging, update it, then
PUT the complete block; first writes zero-initialize the block. This common
assembly obeys UMC's zero-offset PUT contract. Routing metadata may reach CPU at
these request boundaries; remote payload transfer is always NPU READ/WRITE.
Decode accepted-block eligibility and dirty publication remain the same device
operations for both runtimes. Ingress tracking describes blocks assembled by
this receiver, not an authoritative directory of arbitrary external writes.
P/D retains its contiguous-frame, exclusive-block-lease and complete-prompt
publication checks; partial updates to unknown, externally written blocks are
not a supported ingress contract. Snapshot and token route IDs must be int32
or int64; floating-point IDs are rejected before any remote write.

The old native fused-Gather model toggle now emits a warning and does not bypass
the common model path. Native fused operators remain available for low-level
experiments. The added translation/validation kernels require new performance
measurements; model-path unification alone is not a performance claim.

On 2026-11-15, this interface passed real A5 UBC validation in the `test`
container on 116.63.188.7, using physical NPU 0 and a dedicated 32 MiB remote
Host pool on 116.63.178.251. Seeds 3/19/41 produced 24 passing checks: two-plane
block PUT, scattered GET, actual Graph replay with per-plane IO counts 0/1/8/0,
same-buffer Eager checks, local guards and whole-pool CRC. The run used native
ABI4 artifacts and the shared GetPutBatch/SendWait wrapper. It establishes
neither UMC/UBG support nor model-output equivalence. CPU coverage also verifies
split-call ownership, failure retention and replayed task progression.

The subsequent common-lifecycle refactor was revalidated with 684 CPU tests and
24 real UBC Eager/Graph checks. It also rejects stale/foreign completion handles
and keeps a multi-plane replay pending until every completion is checked. The
2026-11-15 final evidence is stored under
`runtime-unified-final-20261115` in the A5 experiment artifact directory. No
full-model equivalence or performance conclusion follows from these checks.

The completed model-path migration has 743 passing CPU contract tests. Its real
A5 UBC checks cover nine two-layer Gather cases (Eager and Graph, 0/90/100 percent
hits), fourteen historical-tail and accepted-block writeback cases (including
MTP acceptance 0/1/3/4 and dynamic dirty state), and a 79-layer registration layout
with 159 logical regions sharing two backing MRs. The latter replayed dynamic
0/1/6/0/6 IO counts and checked payload plus untouched bytes. Tail/writeback used
about 37 MiB peak PyTorch allocation; no model weights were loaded. Evidence is
under `common-model-20261115`. The first atomic translation implementation failed
Graph capture; the verified version uses separate tile-error and reduction
kernels. UMC byte/plane contracts are CPU-tested only; full-model correctness,
model TPOT and UMC hardware/Graph acceptance remain separate validations.

Descriptors retain the GetPutBatch ABI: local MR IDs, dense remote slots, local
byte offsets, remote byte offsets and lengths. Descriptor capacity and the
device's valid IO count are distinct. A zero-work batch is a successful no-op.

Pre-submission validation errors do not imply posted IO. Once a runtime call may
have submitted work, an error is conservatively treated as unknown in-flight
state. Do not publish ready, clear dirty, rebind pages, or release registered
buffers in that state. A Python exception or a completed kernel is not proof of
NIC quiescence.

Registration is process-wide. An already-ready external singleton cannot be
reused based only on a matching stride: its MR addresses, sizes, device and
configuration must also match. Closing the adapter must not reset the caller's
ACL device or silently destroy another owner's runtime.

## Current validation boundary

The UBC adapter uses the same device validation, staging and native submission
nodes in Eager and Graph modes. Capture and replay do not read IO counts or
status on the CPU. A captured submission returns `PENDING_DEVICE`, never a
static success result. Resolve it at an explicit step boundary with
`check_completion`; `wait_on` establishes ordering but does not certify success.

The separate UMC provider still rejects capture: the gyx library contract needs
a verified device-side partial-submission/completion protocol. This capability
limit must not be bypassed by ignoring errors or merely incrementing a task ID.

CPU tests validate layout, addressing and adapter state transitions with injected
runtime dependencies. They do not establish ASU/UBG connectivity, NPU execution,
Graph support, timeout recovery, or model performance. Hardware acceptance must
use a dedicated pool and matching library/operator artifacts.

## Standalone integration sequence

The standalone directory/manifest API below is separate from the model-manager
binding through `UrmaModelStorage` described above. A standalone caller provides
a validated local layout, HBM backing tensors and a committed manifest:

```python
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.urma_backend import UrmaKVBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.asu_layout import StorageSnapshot

backend = UrmaKVBackend()
binding = backend.initialize(
    local_layout,
    local_regions,
    {"model_id": model_id, "namespace": namespace, "num_blocks": local_num_blocks},
)
snapshot = StorageSnapshot.from_manifest(manifest, layout=local_layout)
backend.import_snapshot(
    snapshot, namespace=namespace, model_id=model_id, generation=expected_generation
)
backend.bind_blocks(layer_id, producer_blocks, decoder_blocks)
prepared = backend.prepare_batch(
    layer_id, plane, decoder_blocks, device_descriptors, direction="get"
)
completion = backend.gather_tokens(prepared)
completion.wait_on()
```

`local_layout`, buffers, block IDs and descriptors above are application inputs,
not allocations made by this example. Remote-layout compatibility deliberately
ignores P/D-local MR IDs and byte offsets. Descriptors must use the decoder's
actual `binding.planes` MR IDs and offsets.

Preparation is a host control boundary with descriptor metadata validation.
For ordinary submissions, mutating descriptors requires preparing again; PyTorch
version counters alone cannot detect arbitrary device writes. A captured batch
may change descriptor contents at stable addresses: device validation checks the
active count, MR, plane span, token alignment, allowed-slot bitmap and lease epoch
on every replay.
Submission retains the prepared batch while completion is unknown. Block PUT
uses the same sequence with `direction="put"` and `backend.submit_batch(prepared, "put")`;
its slots must already exist and its source must be a complete committed block.

Initialization fixes a single NPU owner stream. Directory changes, preparation,
submission and close must run on that stream; a CPU lock alone cannot order
asynchronous device copies issued on different streams. The backend rejects
cross-stream access instead of inserting a global device synchronization.

The caller configures the matching UMC runtime and vendor operator libraries
before initialization. This adapter does not rewrite per-device configuration,
guess EIDs/profiles, or search and replace vendor libraries. Before `aiv_init`,
the imported vendor singleton module atomically retains its runtime owner and
registered tensors. A second owner is rejected even when `ub_is_ready` is false.
Initialization failure and logical close do not release this reference: only
worker exit does, because no verified unregister/quiesce API is available.

## Exercising the same backend over UBC

When the UMC libraries or an ASU are unavailable, inject `UbcRuntimeAdapter`
instead. It uses the existing native `KVIOPrimitiveURMA` implementation, not a
GetPutBatch mock. Neither `ub_kv_ops` nor `ub_kvio_ext` is needed for this path.

```python
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.ubc_runtime import UbcRuntimeAdapter

runtime = UbcRuntimeAdapter(model_id=model_id, namespace=namespace)
backend = UrmaKVBackend(runtime=runtime)
binding = backend.initialize(
    local_layout,
    local_regions,
    {
        "num_blocks": local_num_blocks,
        "max_io": 1024,
        "remote_base_offset": arena_base,
        "native_config": {
            "kvio_urma_endpoint": endpoint_path,
            "kvio_urma_library": native_library_path,
            "kvio_urma_kernel": native_kernel_path,
            "kvio_urma_device": local_urma_device,
            "kvio_urma_aivs": 2,
            "kvio_urma_window": 16,
        },
    },
)
```

`local_urma_device` identifies the NPU-side endpoint on the current host; it
is not the remote exporter's device name. On node05 (`122.9.130.212`), the
validated override is `udmac0d0e2` (`--urma-device udmac0d0e2` for the
validator). The Host exporter on `116.63.178.251` uses `udmac0d1e2`.
Copying the latter name into the node05 client can allow initialization and
registration but fail the first PUT. Validate this choice again when changing
hosts or topology; do not infer it from the remote endpoint YAML.

Snapshot import, P/D page binding, prepared descriptors, `gather_tokens`,
`submit_batch(prepared, "put")` and completion-state handling are unchanged. The UBC adapter
translates remote positions to:

```text
arena_base + dense_slot * remote_stride + storage_offset
```

It registers complete backing byte views in stable MR order and checks that
the native segment contains the entire requested arena. Oversized READ splitting
is handled by the existing native primitive. Its workspace is persistent.

Use a dedicated remote segment or explicitly disjoint arenas. Model ID and
namespace are framework identity checks here; native UBC memory does not enforce
ASU object namespaces. P and D must use the same endpoint and arena. Successful
close releases the native context without clearing its remote data, allowing a
new decoder context to import the same snapshot. Unknown in-flight failures
still quarantine the native context and registered buffers.

This proves backend layout, mapping and completion integration only after
execution on real UBC hardware. CPU tests inject a memory-backed primitive and
prove address translation, not network transport. Neither form establishes UMC
binary compatibility, ASU server protocol, RTP/UBG connectivity, Graph behavior,
or equivalence of provider performance. UBC Graph support needs its own actual
NPU validation; it cannot establish the UMC provider's Graph capability.

## Graph and Eager use the same submission implementation

Initialize on an explicitly selected non-default NPU stream: torch_npu does not
allow graph capture on the default stream. After binding the request and
preparing batches outside capture, warm the native kernels on that same stream,
then capture stable buffers:

```python
lease = backend.capture_graph((prepared,))
# Update the existing descriptor/input buffers; do not replace their storage.
completions = backend.replay(lease)
for pending in completions:
    pending.wait_on()
    completed = backend.check_completion(pending)  # outside capture
    completed.wait_on()  # raises if the operation failed
lease.close()
```

The same prepared batch can instead be submitted with `gather_tokens` or
`submit_batch(prepared, "put")` outside capture. Model scheduling uses the
separate `put_blocks_async(common, sampled)` interface. Only boundary completion checking differs; there
is no separate CPU payload-copy or Eager data path.

Import, bind and release advance a device lease epoch before changing the
directory. Old graph leases are rejected on the host, and device checks also
suppress DMA from stale raw replay. Rebind requires preparing/capturing a new
lease. This conservative request-boundary policy does not yet provide a
model-wide reusable graph across arbitrary request remappings.

Do not clear dirty or publish Attention-ready solely because replay returned.
Those operations must depend on device completion/status and the framework's
commit protocol. The model factory now selects `UrmaKVBackend`, adopting native
UBC model storage. UMC model integration remains unsupported, and UMC capture is
still explicitly rejected. This structural refactor does not establish new
NPU Graph, full-model correctness or performance results.

## Reduced-model validation status (2026-11-15)

On A5 with CANN 9.1, six-layer GLM-5.3 MXFP4 ran with TP8, main-model
FULL_DECODE_ONLY Graph and optional three-token MTP (draft Eager). The HBM
baseline produced repeatable outputs with matching MTP-on/off tokens. Accepted
draft tokens were zero, so accepted-draft commit correctness remains untested.

Real UBC Graph GET and whole-block PUT completed without reported transport
errors. However, remote MTP-on/off outputs both diverged from HBM at output
token index 1 and matched each other. Model numerical acceptance therefore
failed; successful transfers and Graph replay must not be reported as model
correctness. Diagnose identical forced-input steps by comparing per-layer KV,
slot/tail state, Attention outputs and logits before performance acceptance.

The native completion fence uses a normal NPU Event, recorded outside capture
and synchronized before capture. An ExternalEvent host synchronization
independently segfaulted on this CANN version. Real capture-scope replay and
byte comparisons passed after this fix. Python bindings and DSA kernels must
also be rebuilt together: the current lookup call requires its 16-argument ABI.

These runs used spare HBM alongside other jobs. They establish neither
performance acceptance nor full-model, UMC or UBG validation.
