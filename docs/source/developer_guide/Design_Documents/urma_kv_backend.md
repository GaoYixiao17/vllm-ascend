# URMA KV backend contract

The URMA backend adapts the staged addressing contract from
`dsa-offload-develop-kvio-gyx` at commit
`bf216eb13e4ec6bab1de0d3b06692bb628d337e8`.
The manager selects exactly one storage backend, without an intermediate pool:

```text
SparseKVOffloadManager
  -> MemFabricMappedBackend
  -> UrmaKVBackend -> UbcRuntimeAdapter / UmcRuntimeAdapter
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
- In the current model path, `UrmaKVBackend.from_manager` adopts the existing
  `NativeUrmaStorage` through `UbcRuntimeAdapter` without registering memory
  twice. `NativeUrmaStorage` is an internal native implementation, not a third
  selectable backend. Runtime close drains native work before unregistering.
- Standalone `initialize` and model adoption are mutually exclusive. The model
  path keeps its optimized logical Gather and block writeback implementation;
  the standalone dense descriptor path is not yet the model execution path.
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

## Explicit integration sequence

The adapter is not selected by the existing model-manager factory. A caller
provides a validated local layout, HBM backing tensors and a committed manifest:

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
guess EIDs/profiles, or search and replace vendor libraries. Preserve the backend
and runtime references until worker exit: logical close is not native MR teardown.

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
