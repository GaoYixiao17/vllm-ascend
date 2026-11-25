# UBC companion library

The A5 main `vllm_ascend_C` extension now registers the persistent context,
`torch.ops.kvio_ubc` compatibility operators and
`torch.ops._C_ascend.dsa_kv_gather.urma`. Rebuild that extension first.
`kvio-ubc` provides the existing `ubc_kv_ops` Python helpers and an
`ubc_kvio_ext` compatibility import that loads the main extension.
The paired native CTP runtime and device kernel are built separately. ABI5 adds deferred CQ reclamation for fused Gather; the rebuilt main extension also accepts paired ABI4 artifacts. See [async Gather completion](../../../benchmarks/ubc_fuse/ASYNC_CQ.md).

Build in the target torch, torch_npu and CANN environment from this checkout:

```bash
bash csrc/kvio_urma/build.sh "$ASCEND_HOME_PATH" /path/to/native-build
MAX_JOBS=2 python -m pip wheel --no-deps --no-build-isolation \
  ./csrc/kvio_urma/torch_extension -w /path/to/wheels
python -m pip install --no-deps /path/to/wheels/kvio_ubc-*.whl
```

The wheel contains the Python module and compiled torch extension. Configure
`kvio_urma_library`, `kvio_urma_kernel` and a fresh `kvio_urma_endpoint` for the
native ABI4 artifacts separately — except in wire-bootstrap mode, where the
live DESC answer replaces the endpoint file and `kvio_urma_bootstrap` is the
callable that fetches it. Build the wheel against the installed
torch/torch_npu/CANN versions; it is not a stable-ABI wheel. There is no runtime
JIT build and no fallback to Python ctypes if the extension is missing.

## Calls

- `ubc_kv_ops.create_context(library)` creates an explicit owned context.
- `ubc_kv_ops.aiv_init(...)` registers local regions and stable workspace tensors.
- `ubc_kv_ops.aiv_init_wire(...)` — UB-G wire bootstrap phase 1: local
  jetty/QPs and registration without import (`kvio_urma_bootstrap` config;
  `kvio_urma_transport` 0 RTP / 1 CTP / -1 defer to `UMC_JETTY_TP`).
  `ubc_kv_ops.local_eid(context)` then returns the created jetty's EID text
  for the OOB announce, and `ubc_kv_ops.aiv_attach(context, desc_line,
  kernel)` — phase 2 — imports from the server's live DESC answer.
- `torch.ops.kvio_ubc.npu_get_put_batch(...)` submits native READ/WRITE.
- `torch.ops.kvio_ubc.npu_send_wait(...)` validates completion on the device.
- `torch.ops.kvio_ubc.npu_gather(...)` preserves fused logical Gather support.
- `ubc_kv_ops.aiv_destroy(context)` drains torch_npu work and closes native resources.

The common UBC/UMC adapter API and dense-slot translation remain unchanged.
These lower-level UBC operators take an explicit custom-class context and bound
Tensor lists; they do not replace the vendor's `_C_ascend` binary schema. Keeping
an independent namespace allows UMC and UBC extensions to coexist.

Every payload launch uses a torch_npu `OpCommand` handler on the current NPU
stream. Operator schemas declare mutated region/workspace tensors. Registration,
workspace allocation and binary loading occur outside capture. Eager and Graph
use the same operators. Ordinary descriptor transfer kernels still wait for CQ; their SendWait operator retains device-side count/status checking. ABI5 fused Gather uses a separate CQ wait kernel before publishing a usable result. Neither path reads a CPU scalar inside Graph.

The custom class owns native context, library and tensor lifetimes. Explicit
close flushes the torch_npu host queue before native QP/MR destruction. Failed
close retains resources for retry. Dropping an unclosed context quarantines its
registered tensors until worker exit instead of freeing memory still reachable
by DMA. Graph leases must be closed before the context. Unknown late-DMA safety
remains subject to the native runtime's documented provider teardown contract.

This library supports NPU Graph capture/replay; torch.compile/FakeTensor and
serialization of live contexts are not supported.

## Validation

Built and executed on 2026-11-15 in `test` on 116.63.188.7, using one A5 NPU
and dedicated 32 MiB Host pools on 116.63.178.251. The wheel was built for
Python 3.12, torch 2.10, the installed torch_npu and CANN 9.1 environment.

- 664 CPU regression tests passed, including public dispatch and failure handling.
- 24 real UBC Eager/Graph checks passed: two-plane PUT, scattered GET, dynamic
  IO counts, local guards and whole-remote-pool CRC across three payload seeds.
- 9 fused logical Gather checks passed: two layers, 0/90/100 percent hit rates,
  device output comparison and actual Graph capture/replay.

These are transport/operator results. They do not resolve the previously
observed remote-KV model token mismatch or establish full-model, UMC/UBG,
performance or unknown-late-DMA recovery acceptance.
