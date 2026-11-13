# Stage 0–1: Lookup miss export and native URMA descriptor planning

Status as of 2026-11-13: A5 compilation, low-memory one/four-row correctness,
ABI 3 baseline collection, ABI 4 native READ/WRITE window measurements and
window-8 grouped/Graph/async correctness have passed. See
[OPTIMIZATIONS.md](OPTIMIZATIONS.md) for exact coverage and outstanding acceptance.
Window-16 Graph/writeback regression and 64-AIV transfer acceptance subsequently
passed, including stalled-head CQ polling. Matched optimized Lookup/group
performance and full model Decode remain pending.

Stage 0 supplies a reproducible benchmark matrix and manifest. Stage 1 exports
ranks using Lookup's existing scan and allocation decisions. KVIO consumes these
ranks and shares a logical miss plan across one Lookup group; layer-specific
bindings emit direct URMA offsets. The transport uses direct PyTorch HBM
registration and NPU AIV URMA READ/WRITE.

## ABI and layout

`dsa_lookup_prepare_plan(..., lookup_phase=0, emit_misses=False)` retains the
original return values by default. Compact NORMAL Lookup with `emit_misses=True`
adds a fourth int32 `[tokens, 2048]` tensor. Prediction/reconciliation and
MemFabric retain the previous interface. Miss export currently requires A5.

The new preparation bit is 64. Each half's 16-word membership header reserves
int32 counts at int16 offsets 8 and 10, and int32 segment width at offset 14.
The rank tensor reserves 1024 entries per half, split into either one 1024-entry
segment or two 512-entry segments. Only each segment's count is initialized.
Ranks contain positions in the original TopK row, not remote addresses. Counts
are allocated-miss budgets; the existing safe marker rejects truncated allocation.

The descriptor planner reads counts and ranks on device, computes segment
prefixes without global atomic reservations, validates ranks and address bounds,
and publishes one descriptor count/error. It does not perform host counter reads.
The existing dense planner remains available for matched baseline measurement and
callers without an exported miss list. Neither path provides a mock payload store.

Both the DsaLookup custom operator and `vllm_ascend_C` bindings must be rebuilt
together before an NPU run. An old binary cannot accept the new argument.
CPU tests do not check CANN or Triton compilation.

## Local checks without NPU access

Run from the repository root:

```bash
python -m pytest --confcutdir=tests/ut/ops \
  tests/ut/ops/test_kvio_miss_plan_contract.py \
  tests/ut/ops/test_kvio_lookup_export_contract.py \
  tests/ut/ops/test_kvio_plan_runtime_scalars.py -q
python benchmarks/npu_urma_minimal/benchmark_lookup_misses.py \
  --output /tmp/kvio-lookup-prepared --prepare-only
```

Use a new output directory. Prepare-only imports no NPU runtime and records
`PREPARED_NOT_MEASURED`. Semantic tests execute the actual planner function bodies
with a CPU tensor interpreter and compare an independent descriptor oracle;
they do not execute native URMA or validate Lookup's device-side rank stores.

## Hardware acceptance procedure

Use an explicitly available device, fresh endpoint metadata from the passive
Host DRAM exporter, and rebuilt native library/kernel. Follow the native backend
setup in README.md. Do not start or reconfigure services on busy cards.

```bash
python benchmarks/npu_urma_minimal/benchmark_lookup_misses.py \
  --output /tmp/kvio-lookup-measured \
  --endpoint /path/to/live-endpoint.yaml \
  --library /path/to/libkvio_urma.so \
  --kernel /path/to/kernel.o --aivs 64
```

The script uses logical NPU 0. Apply the established device-isolation procedure
before launch. The matrix contains rows 1/4, hit rates 0/90/100 percent and
low/high TopK overlap, with TopK 2048, 65536 source tokens and 576 bytes per KVIO.
For rows 4 and a zero hit rate this is 8192 IOs; rows 4 at 90 percent produce
820 misses because the hit count is floored per row. Each case compares dense
planning with exported misses for two rounds, three warmups and twenty samples.
State reset, remote source upload and byte checks are outside NPU event timing.
P50/P95 are reported for Lookup, planning, GET and their complete chain.

Acceptance requires matching descriptor signatures, exact KV bytes, no device
errors/overflow, stable repeated results, and all-hit/miss latency comparisons.
The manifest captures checkout, tracked diff, relevant source hashes and, on real
runs, supplied library/kernel hashes, Torch versions and the registered schema.
Record the actual CANN version and installed DsaLookup/binding artifact hashes
alongside the result before accepting a hardware measurement. NPU event timings
can include host submission gaps and require interpretation with a device trace.

This benchmark covers Lookup → descriptors → real GET only. It does not measure
attention, accepted-token writeback, Graph replay, MTP correctness or full Decode.
Native transport speedups are reported separately in OPTIMIZATIONS.md; matched
optimized Lookup-chain and full Decode speedups remain unmeasured.

## Bounded low-memory correctness smoke

`--smoke` defaults to one row, 4096 source tokens, hit rates 0/90/100 percent,
4096 descriptor capacity and two URMA AIVs. `--smoke-rows 4` uses 8192 source
tokens and descriptor capacity, covering both low and high TopK overlap with
four independent MTP rows. It performs one iteration per variant
without warmups or performance statistics. Its Torch allocator limit is 0.5
percent of the device's HBM; CANN context and native allocations are outside this
allocator limit. Actual peak allocated/reserved tensor memory is recorded in
results. A host-side timeout must bound the complete process. This is a small
correctness run, not a contention-free performance acceptance test.

For exported source snapshots without `.git`, prepare the source manifest in
the original checkout, copy it with the snapshot and pass `--source-manifest`.
Every recorded source hash must match before the manifest is accepted.

```bash
python benchmarks/npu_urma_minimal/benchmark_lookup_misses.py \
  --smoke --prepare-only --output /tmp/kvio-smoke-source
# On the explicitly isolated NPU device, with fresh live endpoint metadata:
timeout 180 python benchmarks/npu_urma_minimal/benchmark_lookup_misses.py \
  --smoke --output /tmp/kvio-smoke-results \
  --source-manifest /path/to/kvio-smoke-source/manifest.json \
  --endpoint /path/to/live-endpoint.yaml \
  --library /path/to/libkvio_urma.so --kernel /path/to/kernel.o
```

The tested A5 environment requires a real working `npu-smi` inside the container
before Python starts. Triton 3.2.2 determines `is_compile_on_910_95` at import
time through PCI information or this command. A missing tool selected the wrong
launcher/compiler path even though the later target name was Ascend950DT_9582:
the initial failure was unsupported FFTS (207000), and disabling FFTS alone then
produced an invalid GM address. Supplying the real tool restored A5 detection
and the one-row test passed without manually overriding FFTS. The script now
rejects a mismatch between the actual A5 device and this import-time detection
before it starts any URMA transfer. Merely forcing FFTS off is insufficient.

For the tested container, physical card 3 is exposed as logical card 0. The
container has only `/dev/davinci3`, with the necessary manager/HDC/URMA nodes;
`ASCEND_RT_VISIBLE_DEVICES=0` selects the container logical device. Verify the
physical mapping with `aclrtGetPhyDevIdByLogicDevId` rather than assuming the
number in the visibility variable is a host physical card ID. HDC also needs
its management URMA device nodes, not only the data endpoint.
