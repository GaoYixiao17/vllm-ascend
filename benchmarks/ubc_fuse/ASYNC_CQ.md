# Deferred CQ reclamation for fused UBC Gather

This implementation targets the native UB CTP Decode Gather GET path. It does not merge scattered payload reads. The existing Gather interface still returns a ready tensor with its original stream contract: native submission enqueues **Gather submit → CQ wait → error/route finish** on the same stream. Attention must run after that wait. The change does not yet schedule communication across model layers or move ordinary descriptor PUT completion into a separate operator.

## Reference findings

The reference [SHMEM UDMA implementation](https://github.com/LingquLab/shmem/blob/master/src/device/gm2gm/engine/shmem_device_udma.hpp) separates `post_send` and `quiet`, with CQ reclamation near SQ capacity. Its current WQE flags still request a CQE for every request. Therefore its shared WQE/CQE count cannot be copied unchanged when suppressing CQEs.

The [URMA API guide](https://docs.openeuler.org/zh/docs/24.03_LTS_SP3/unifiedbus/unifiedbus/urma/URMA%20API%20Guide.ch.html) defines complete-enable and READ fence independently. A checkpoint READ uses both: its completion covers prior READs. The [UDMA provider](https://github.com/openeuler-mirror/umdk/blob/master/src/urma/hw/udma/udma_u_jfc.c) uses the CQE SQ entry index when advancing SQ retirement. These are UB references; RoCE wire layouts are not used.

## Queue ownership and completion

- Each AIV exclusively owns one QP and queue-state cache line.
- The staging window controls SQ publication granularity, not the maximum number of in-flight GETs.
- The physical ring allocation is retained. The default software in-flight budget increases to 2048 WQEs per AIV; the staging maximum increases to 64.
- The SQ producer, CQ consumer, retired SQ position, and expected CQE count are separate. Sparse completion advances CQ by one and SQ retirement by the covered range.
- Every configured group requests one CQE. Every partial publication tail also requests a CQE and is fenced, so no suffix is left without a completion checkpoint.
- Normal CQ polling runs in the wait kernel. Only capacity pressure causes early reclamation in the producer, before the next staged publication could exceed the budget.
- Wait fetches multiple CQEs per `DataCopy`, checks each owner/status, and probes only the head after a stalled fetch. It updates the CQ doorbell after reclamation.
- The finish kernel joins all AIV wait kernels through stream ordering, aggregates errors, and invalidates the entire ready plan on failure. No global spin barrier is introduced.

The producer may write provisional positive routes before communication completes. They become usable only after the same-stream wait and finish have executed. Registered buffers and captured graphs remain owned by `UrmaGatherPool` until close.

## Error handling

The ordered RM QP retains `errorSuspend=1` and disables out-of-order completion. A failed unsignaled request must not be treated as covered by a later successful checkpoint. CQ errors, an impossible retirement index, and timeout poison the plan. Failed pools retain registrations; a timeout is not cancellation of DMA. This change does not claim recovery from link failure or prove a late-DMA teardown procedure.

Zero work, partial tails, ring generations, ordinary PUT/GET interoperation, and sticky failures require regression coverage. Dynamic-payload validation places an immediate same-stream snapshot consumer after Gather in the captured graph.

## ABI and configuration

Native ABI5 extends `Params` and uses independent SQ/CQ state. ABI5 kernel entry names differ from ABI4 so a mixed library/kernel pair fails during registration. The rebuilt main extension accepts paired ABI4 or ABI5 artifacts; explicit asynchronous configuration requires ABI5. Do not install an ABI5 native library with an older main extension that only accepts ABI4.

The pool accepts `completion_interval` and `max_inflight`. They are also forwarded from `urma_config` by `UrmaModelStorage`. Configuration is immutable after the first fused launch. For an initial rollout, test:

```python
urma_config = {
    # library, kernel, endpoint, and explicit physical device_names as before
    "aivs": 8,
    "window": 64,
    "completion_interval": 16,
    "max_inflight": 2048,
}
```

The completion interval must be a power of two within the staging window. In-flight capacity must cover a window and remain within the retirement ambiguity bound. The tested capacities are 64 and 2048. Larger accepted capacities require workload validation.

## Reproduce

Rebuild the main extension and the paired native library/kernel from this checkout. Keep build products, endpoint metadata, and logs outside the repository.

```bash
bash csrc/kvio_urma/build.sh "$ASCEND_HOME_PATH" /private/run/native
python benchmarks/ubc_fuse/validate.py \
  --server HOST_IP --port PORT --endpoint /private/run/endpoint.yaml \
  --library /private/run/native/libkvio_urma.so \
  --kernel /private/run/native/kernel.o --urma-device NPU_UDMA \
  --window 64 --completion-interval 64 --max-inflight 2048 \
  --ring-replays 4100 --shuffle-query --output /private/run/validation.json
```

Use a fresh dedicated 32 MiB exporter. Validation overwrites that pool and exits the exporter with QUIT. Do not use a model's live pool.

The 4100-replay configuration crosses CQ owner generations even with 64 requests per CQE and one query row. Validation also exercises changed remote payloads, dynamic miss counts, partial groups, ordinary GET after sparse Gather, allocator pressure, full-pool CRC, and pre-existing sticky errors with no outstanding DMA. This remains operator/lifecycle validation rather than complete model correctness.

## Validation results

Validated on node05 in `kvio-test`, with a dedicated 32 MiB node03 Host DRAM pool. Random source indices prevent payload-read coalescing. For one row with 2048 missing tokens, graph replay medians were:

| Layout | Original window 16 | Deferred wait, window 64, CQ interval 16 |
|---|---:|---:|
| Packed 656 B | 307.91 us | 71.13 us |
| Separate 576 B + 64 B | 595.56 us | 122.62 us |

Other workloads remained resident; batch timings varied. These are repeated-working-set operator results, not model latency or network bandwidth measurements.

- 400 performance configurations passed payload, ready-route, SQ/CQ counter and PUT/Gather interoperation checks.
- 108 final ABI5 validation checks passed, including changed remote payloads, immediate graph consumers, 4100 replays, ordinary GET interoperation, whole-pool CRC and sticky-error propagation without outstanding DMA.
- Native CPU contract tests and the new queue-protocol tests passed. After adapting to the latest IndexShare prefetch commit, 35 interface/model-layout CPU tests passed.
- Full model/MTP end-to-end validation has not been repeated for this optimization.

## Iteration 1: immutable WQE fields and plane bounds

The producer caches per-launch plane capacities, base addresses and transport fields on the first miss. Each reached staging slot initializes its immutable words once; subsequent uses overwrite all six dynamic words, including owner, complete-enable and fence state. Per-token slot/source bounds remain checked. The public fused Gather geometry limits keep each plane read within one WQE.

Compared with the ABI5 checkpoint implementation, paired forward/reverse graph runs with scattered source indices gave:

| Layout | Rows | Missing tokens per row | ABI5 before | Cached WQE/bounds |
|---|---:|---:|---:|---:|
| Packed 656 B | 1 | 2048 | 70.31 us | 61.80 us |
| Separate 576 B + 64 B | 1 | 2048 | 102.22 us | 78.88 us |
| Packed 656 B | 4 | 2048 | 227.46 us | 187.64 us |
| Separate 576 B + 64 B | 4 | 2048 | 359.87 us | 260.42 us |

The 20 workload shapes, two versions and two orders produced 80 passing executions; each point uses 14 batches of 200 graph replays in total. Low-miss differences were within approximately 0.5 us. The full 108-case real-pool validator and 35 CPU interface/model-layout tests passed, along with native CPU contracts and a new byte-for-byte WQE oracle covering partial capacities, stale CQ/fence flags and owner flips.

A stopped remote container invalidated an early test pool. That failed baseline PUT was excluded; all reported paired runs used a fresh dedicated Host DRAM exporter on the node03 host. Experimental source-level timing materially perturbed code generation and was excluded from performance claims. Full model/MTP validation remains outstanding.

## Iteration 2: enumerate only completion checkpoints

The publication loop now visits `ceil(pending / interval)` selected descriptors instead of testing every WQE with a runtime modulo operation. The selected index is `min((ordinal + 1) * interval, pending) - 1`, preserving the original partial-tail checkpoint. No queue-state publication, fence or retirement semantics change. CPU tests compare every publication size from 0 through 64 and all supported power-of-two intervals against the original per-WQE predicate.

Three independent candidates were compared with iteration 1. Deferred software-state stores and 64-bit staging writes did not give stable gains across both layouts, so they were not adopted. Only checkpoint enumeration was retained.

To limit host-feeding gaps in short kernels, confirmation also used eight sequential Gathers per captured graph, reporting device-event time divided by eight. Paired forward/reverse results were:

| Layout | Rows | Missing tokens per row | Iteration 1 | Checkpoint enumeration |
|---|---:|---:|---:|---:|
| Packed 656 B | 1 | 2048 | 57.93 us | 55.25 us |
| Separate 576 B + 64 B | 1 | 2048 | 75.12 us | 72.56 us |
| Packed 656 B | 4 | 2048 | 183.67 us | 172.32 us |
| Separate 576 B + 64 B | 4 | 2048 | 257.18 us | 246.02 us |

This batched-graph metric is distinct from the single-Gather graph measurements above. It confirmed roughly 3.4%–6.2% improvement for these full-miss cases. Zero/single-miss device-batched differences were approximately 0.1 us or less; an anomalous host-fed low-miss run was not used to infer device-kernel regression or benefit.

Validation included 80 forward/reverse batched-graph executions, 80 additional compatibility executions over staging windows 16/64 and CQ intervals 1/4/16/64 with a capacity of 64, two complete 108-case real-pool runs (recommended capacity 2048 and forced-backpressure capacity 64), 35 CPU interface/model-layout tests and native CPU contracts.

CANN task profiling, without source instrumentation, recorded all three kernels 16 times per configuration. Iteration 1 reduced the submission kernel from 55.08 to 46.73 us for packed KV and from 87.82 to 64.41 us for separate KV. Wait remained approximately 8–10 us and finish approximately 1.7–1.8 us. This identifies submission as the current main kernel cost; it does not separately attribute WQE preparation versus Gather metadata work.

## Large batches with 100 misses per row

A queue now carries its partial WQE window across rows of the same Gather launch. A full window still publishes immediately. The final drain publishes the remaining tail before the same-stream wait and finish kernels. Each WQE retains its own destination, source and SQ index. A row boundary has no separate consumer in this operator.

Node05 measured against `67953f9a0` with 32 rows, TopK 2048, 100 misses per row, a shuffled source permutation and a dedicated node03 host pool. Clustered misses occupy the first 100 rank positions. Scattered misses occupy 100 randomly selected positions independently per row. Each result is the median device Event time in microseconds across two opposite execution orders, seven batches per order, 50 graph replays per batch and four Gather calls per graph. Window 64, CQ interval 16 and inflight limit 2048 apply throughout.

| Rank positions | Bytes per token | Previous, 8 AIVs | Cross-row, 8 AIVs | Cross-row, 16 AIVs | Cross-row, 32 AIVs |
| --- | --- | ---: | ---: | ---: | ---: |
| Clustered | 656 | 147.36 | 127.97 | 72.78 | 53.78 |
| Clustered | 576 + 64 | 180.54 | 163.55 | 91.03 | 139.75 |
| Scattered | 656 | 132.73 | 111.37 | 64.68 | 82.81 |
| Scattered | 576 + 64 | 160.42 | 138.98 | 78.93 | 150.35 |

For this workload, set `aivs=16` at pool creation for a consistent gain across the four cases. Each extra queue costs approximately 3 MiB per pool in ring allocations. The default stays at eight. The benchmark checks complete output buffers, ready routes, per-queue SQ and CQ deltas, retirement and pending completions. These timings cover the Gather operator on a single NPU.

## Captured GLM-5.3 Decode inputs

The remote Gather kernel copies the aligned 64-byte prefix of a narrow membership plan on lane zero. It stages this prefix next to the header while MTE2 reads the signed routes. The row-end drain covers the header, prefix and route stores. Wide plans retain per-lane prefix copies.

The capture at `6341a4689` contains 486 calls from TP ranks 0 and 4 during a 64K NarrativeQA request with BS1 and MTP3. Both ranks have identical inputs and expected routes. The three Decode steps provide 243 distinct calls. At each step, 78 main-model Graph calls have four query rows per call. The three MTP Eager calls have one row each. All three steps use packed 656-byte KV and 128-token pages.

On node05 a single NPU replayed the 78 main-model Gathers in layer order inside one captured graph against a private node03 host pool. Every layer had its own local KV region and ready tensor. The table gives milliseconds per graph, using the median of 18 batches over forward and reverse configuration orders, with 16 replays per batch. The reference uses the archived native binary. Window 64, CQ interval 16 and inflight limit 2048 apply throughout.

| Decode step | Reference 8 AIVs | Optimized 8 AIVs | Reference 16 AIVs | Optimized 16 AIVs |
| --- | ---: | ---: | ---: | ---: |
| 12 | 2.328 | 2.173 | 1.895 | 1.825 |
| 32 | 2.452 | 2.294 | 2.019 | 1.941 |
| 64 | 2.073 | 1.921 | 1.729 | 1.662 |

The kernel change reduces graph latency by 6.4–7.3% at eight AIVs and 3.7–3.9% at sixteen. Explicitly configuring sixteen AIVs with the optimized kernel reduces latency by 19.8–21.6% relative to the captured eight-AIV configuration. These measurements cover Gather on one device. Full-model TPOT and MTP acceptance require a model run.

Individual replay checked all 243 distinct calls in their captured Graph or Eager mode, including each queue's WQE/CQE deltas, retirement, complete local KV buffers and expected ready tensors. MTP calls two and three had zero WQEs at all three steps. The Eager measurements showed no consistent latency improvement. The lifecycle validator also exercises nonzero, changing prefix data for both supported control layouts.
