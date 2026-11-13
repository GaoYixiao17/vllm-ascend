# Block-granular native URMA PUT

Implemented on 2026-11-13. GET continues using its existing 576-byte chunks.

## Behavior

The writeback planner already emits one descriptor per eligible KV block and
nonempty plane. Native WRITE now sends that descriptor in one non-inline,
single-SGE WQE instead of splitting it into 576-byte WQEs. Each WQE still requests
a CQE; the existing window, completion drain, timeout poisoning and finish kernel
are preserved. A separate K and V allocation needs one WQE per plane.

For 128 tokens per block:

| Bytes per token/plane | Block bytes | Previous WQEs | New WQEs |
|---|---|---|---|
| 576 | 73728 | 128 | 1 |
| 656 packed | 83968 | 146 | 1 |
| 1024 BF16 K | 131072 | 228 | 1 |
| 128 BF16 V | 16384 | 29 | 1 |

These are encoded-request counts, not measured latency speedups. Network packet
segmentation remains a hardware responsibility; one WQE is not one network packet.

WRITE length is capped at 256 MiB per WQE to match the deployed endpoints'
`max_write_size`; larger snapshot descriptors split at that boundary without
32-bit truncation. Both A5 and Host endpoints were queried read-only via
`urma_admin show --dev udmac0d1e2 --whole` and reported `max_write_size=268435456`,
`max_read_size=268435456`, `max_msg_size=65536`. The separate SEND message limit
is not used as the one-sided WRITE limit. Recheck capabilities before using this
policy on another platform; no UBG compatibility claim is made.

Only fully valid, dirty blocks whose final token belongs to the confirmed plus
accepted prefix are eligible. Incomplete or unaccepted tails stay dirty locally.
Completion validates the block generation and remote mapping before dirty bits
are cleared. Error or overflow keeps dirty state and poisons the batch. Completion
is not an atomic remote rollback guarantee.

The completion validator also had two unused arguments absent from its caller;
these were removed. New tests execute the real wrappers as well as kernel bodies,
so this signature mismatch is covered.

## Verification

- C++ `block_put_test.cpp` exercises the exact request-length helper and WQE
  encoder for packed/split blocks, 256 MiB boundaries, >4 GiB logical uploads,
  address overflow and unchanged GET chunk sizing. It runs during `build.sh`.
- 37 CPU block-contract tests execute actual planner/validation/commit wrappers
  and kernels. They cover accepted lengths 0–4, packed and split layouts,
  direct/legacy descriptors, byte offsets, full block lengths, partial tails,
  stale generations, invalid remote blocks, clean blocks, overflow and errors.
- 143 focused contract tests and 210 existing offload/connector CPU regressions
  passed (353 total); `git diff --check` passed.
- A5 native library and kernel compiled successfully in the isolated no-NPU
  container. The artifacts are `/stage/block-put-build/libkvio_urma.so` and
  `/stage/block-put-build/kernel.o`; older `/stage/opt-build` artifacts are kept.
- The updated `native_mtp_contract.py` checks per-plane block descriptors,
  untouched partial/unaccepted tails and the complete 32 MiB remote CRC.

Live block-WRITE correctness and latency are still pending. All eight cards were
occupied by other users' experiments, so no NPU runtime test was launched.
Only the isolated CPU build container was started. Do not infer NPU runtime
acceptance from compilation or CPU tests. Existing 4096×576B measurements describe
the earlier small-IO workload and do not benchmark this new block path.

## Next hardware acceptance

With an available isolated physical card, matching source and fresh live Host
exporter metadata, run the packed/split contract (the script uses logical NPU 0):

```bash
timeout 300 python benchmarks/npu_urma_minimal/native_mtp_contract.py \
  --aivs 2 --window 16 --server 192.168.0.214 --port PORT \
  --endpoint /path/to/live-endpoint.yaml \
  --library /stage/block-put-build/libkvio_urma.so \
  --kernel /stage/block-put-build/kernel.o
```

Use the established real npu-smi, SDK, custom-op and device mapping setup. This
script closes the exporter on exit. Run with a fresh endpoint; never reuse stale
registration metadata. No production container artifact was replaced.

## node05 acceptance update

The migrated ABI4 binary passed real remote Host DRAM READ/WRITE on node05
physical cards 4–7 after explicitly selecting the local NPU RA endpoint
`udmac0d0e2`. The old server uses `udmac0d1e2`; blindly copying that name
caused LOCAL_OP_ERR / LOCAL_ACCESS_ERR on node05 even though registration
succeeded. The remote Host exporter continues to use its own `udmac0d1e2`.

Use `kvio_urma_device="udmac0d0e2"` in the node05 backend configuration, or
`--urma-device udmac0d0e2` in these validation scripts. The compatibility default
for older deployments has not changed. On node05 cards 5–7 the packed 656-byte
and split BF16 K/V accepted-tail tests passed, including complete remote CRC,
partial/unaccepted tail preservation and full block descriptor sizes.

A 4096×576B native matrix passed two rounds of windows 1/4/8/16 with payload,
guard and ring-wrap checks. Dynamic grouped Graph, multi-stream and serial raw
replays passed on card5 with the matching Lookup vendor explicitly selected.
The migrated package also contains older tiling binaries; the isolated acceptance
runner is `/opt/kvio-validation/run-lookup-vendor.py`. A full model still needs
consistent operator packaging and its own Decode validation.
