# Scattered two-plane transport acceptance

`validate_scattered_io.py` is a standalone, destructive-to-its-dedicated-pool
acceptance script. Use a fresh 32 MiB `host_server` exporter and its live
endpoint. Do not point it at a model's shared pool. Root scheduling must reserve
the NPU and exporter before running it.

```bash
python benchmarks/npu_urma_minimal/validate_scattered_io.py \
  --endpoint /private/run/endpoint.yaml \
  --library /private/run/libkvio_urma.so --kernel /private/run/kernel.o \
  --server HOST_IP --port CONTROL_PORT --device 0 \
  --urma-device DEVICE_NAME --output /private/run/scattered-results.json
```

The transport payload uses NPU-issued URMA READ/WRITE. CPU/TCP initializes the
oracle, checks completion/bytes, and clears/verifies the dedicated Host pool.
Two planes have 576-byte and 64-byte tokens; each iteration changes token order,
sparse local slots, and payload. Whole local allocations and whole remote-pool
CRC check payload, untouched slots, and guards. Eager and Graph each repeat with
changed descriptor tensors at stable addresses. Explicit stream dependencies
protect producer copies, and every reuse follows successful completion checks.
This exercises descriptor ABI4, not the fused logical Gather kernel; the latter
also requires `validate_native_optimizations.py --fused-gather` and
`validate_storage_tp.py --fused-gather` on the selected artifacts.

A middle invalid descriptor tests partial-batch failure. Earlier valid WRs may
have executed, so failure does **not** imply rollback. The script checks negative
completion, sticky failure after the per-batch error tensor is cleared, and no
further local writes from a subsequent valid batch. It then requires successful
native close (QP stop before MR deregistration) before re-registering and reusing
the same allocations in a fresh context. It does not clear the native error latch
and resume a failed context.

## Safety and evidence boundaries

- Completed successful CQ work plus stream/event ordering permits normal slot
  reuse. Attention-ready/dirty publication remains a separate framework contract.
- A device error tensor, `wait_out == -1`, CPU exception, timeout, or attempted
  drain does not prove that all remote DMA has stopped. Partial results must not
  be published as valid KV.
- On network disconnect, CQ timeout, failed QP stop, or unknown late DMA, keep
  source/destination allocations, registrations, endpoint/exporter, and queue
  resources quarantined until stop/destruction is confirmed. Reusing only a slot
  or resetting error state can let old DMA corrupt a new request. A failed close
  must abort this acceptance run; recovery needs an external teardown procedure.
- This script intentionally does not kill the exporter or inject network loss.
  Such tests require an isolated pair and an approved teardown/quarantine plan.
  Local-invalid and successful-close coverage cannot establish their safety.
- CPU tests prove plan/oracle behavior only. A5 eager/Graph/failed-batch results
  stay pending until actual execution with matching artifact hashes. UBG hardware,
  network-loss recovery, delayed-DMA/failed-stop recovery, full-model Decode, and
  performance are not established by this script or its CPU tests.
