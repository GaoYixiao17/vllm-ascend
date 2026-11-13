# KVIO optimization acceptance — 2026-11-13

Latest acceptance: ABI4 with 64 AIVs/window16, block PUT and grouped/multistream
Graph passed on node05. Stalled-head CQ polling is the selected kernel; rolling
refill1/4/8 was slower and was not adopted. See the final two follow-up sections
for current results. Earlier tables below are historical checkpoints and their
pending items are superseded where later acceptance is recorded.

Deployment requires rebuilding the native library/kernel together and installing
matching Lookup vendor and Torch binding artifacts. Full GLM Decode and matched
optimized Lookup-chain performance remain unverified.

Implemented items 1, 2, 3, 4 and 6. Item 5 (MTP query deduplication) is excluded.
These results describe operator/transport validation, not full GLM Decode acceptance.

## Implementation and evidence

| Item | Implementation | Completed acceptance | Remaining acceptance |
|---|---|---|---|
| 1 Baseline | Frozen ABI 3 benchmark, manifests, source/artifact identification; one/four rows, TopK 2048, 0/90/100% hit, dense/exported planners | 36 records, two rounds, three warmups, 20 samples per case | Matched ABI 4 Lookup-chain and group performance |
| 2 Pipeline | ABI 4, per-AIV bounded outstanding window 1–16, batched SQ/CQ doorbells; CQ ownership, wrap, drain and sticky failure | Real remote Host DRAM READ/WRITE, windows 1/4/8/16, two AIVs, byte/guard checks | 64-AIV scaling and production-size acceptance |
| 3 Group plan | Translate Lookup ranks once per immutable step/group, bind each layer's MR/base; capture-local cache | Two real layers, K576/V64, distinct MR/bases; Eager and dynamic Graph; CPU geometry and large-address tests | Matched all-hit group performance |
| 4 Descriptors | Four native arrays (MR, local offset, length, remote offset); remove native block/hash/storage arrays; fuse binding/readiness/error and completion publication | ABI 4 compilation, one/four-row native bytes, grouped Graph, fail-closed errors | Final direct writeback regression after empty-storage cleanup |
| 6 Graph/async | Stable buffers/queue state, capture-safe submission, transaction ownership, async manager API/private ready plan | Dynamic Graph inputs, manager multi-stream replay, sticky invalid-table failure, real compute/GET overlap at window 8 | Window-16 final regression, newly added serial raw replay, full model integration/performance |

Native descriptor array storage at capacity 131072 falls from 13 MiB to 4 MiB
(69.2% reduction). This excludes counters, shared logical scratch and runtime allocations.
Group cache lifetime is one Lookup result, not multiple decoding steps.
Prefetch policy flags stay disabled; the async API alone does not enable a model prefetch policy.
The independent finish kernel remains necessary to join all AIV completions.

## Native 4096 IO measurements

Physical A5 card 3, two AIVs, 4096 × 576 B, real remote Host DRAM, direct HBM
registration, no bounce buffer and no CPU-posted data-transfer WRs. Scope is
native submit/transfer/finish/completion; planning, attention and model execution
are excluded. Two rounds, three warmups and 20 timed samples per direction/window
per round. Full local/remote guard bytes and queue wrapping were checked.

| Outstanding per AIV | READ P50 / P95 (ms) | WRITE P50 / P95 (ms) |
|---|---|---|
| 1 | 13.596 / 13.875 | 13.095 / 13.177 |
| 4 | 5.900 / 5.992 | 5.720 / 5.755 |
| 8 | 4.415 / 4.441 | 4.264 / 4.280 |
| 16 | 3.635 / 3.671 | 3.510 / 3.563 |

Window 16 is approximately 3.74× faster for READ and 3.73× for WRITE versus
window 1 under this two-AIV setup. The configurable default is 16; these results
do not establish the optimum for 64 AIVs. Torch peak allocated/reserved memory
was 32.4/36 MiB; runtime/context memory is additional.

## Group/Graph correctness and overlap

Window 8, four rows and two layers: 0/90/100% hits produced
16384/1640/0 descriptors per layer (K plus V). Six Graph replays changed inputs
and addresses; three manager multi-stream replays matched expected bytes.
Invalid host-table input produced sticky error -53, blocked subsequent work and
cleared exposed readiness/routes rather than publishing incomplete KV.

A synthetic independent stream of 512 FP16 256×256 matmuls overlapped native
GET/finish by 0.944 ms. This proves concurrent execution for that fixture;
it is not a full Decode latency improvement. Torch peak allocated/reserved
memory was 59.4/130 MiB; CANN/native overhead is outside these figures.

## Outstanding hardware work and isolation

The final inventory found all eight cards occupied by other experiments at about
75 GB HBM/card, so no further NPU work was launched. Do not reset cards or kill
those processes. The remaining scripts are ready:

- `validate_native_optimizations.py --rows 4 --aivs 2 --window 16`: final Graph,
  serial raw replay, error and overlap regression.
- `benchmark_lookup_misses.py --smoke --measure --window 16`, separately for
  `--smoke-rows 1` and `--smoke-rows 4`: matched optimized Lookup chain.
- `benchmark_lookup_groups.py --rows 4 --aivs 2 --window 16`: all-hit fixed
  overhead for independent planning, group reuse and Graph.
- `native_mtp_contract.py --aivs 2 --window 16`: accepted-tail PUT, packed and
  split K/V byte widths; run last because it closes its passive exporter.

Each script needs fresh live endpoint metadata, ABI 4 library/kernel, the matching
Lookup/binding artifacts and the established isolated logical-to-physical mapping.
Never reuse metadata after its exporter exits. Record physical-card occupancy
before each launch. Full GLM Decode/MTP sampling, multi-card/UBG compatibility
and 64-AIV performance require separate acceptance.

## CPU regression and artifacts

106 focused contract tests passed using the installed Triton CPU binder without
loading a device. Another 210 existing offload/connector tests passed using the
repository CPU mock conftest (`TORCH_DEVICE_BACKEND_AUTOLOAD=0`). The broader
attempt without that conftest tried real device initialization and is not counted
as a valid CPU acceptance run. The old prefetch fixture was updated to include
and verify the lifetime of exported miss ranks. `git diff --check` passed.

Local evidence directory: `/Users/william/kvio-validation/opt-20261113/`.
It contains the frozen ABI 3 baseline, ABI 4 low-memory/Graph/window results and
CPU logs. Endpoint metadata and registration credentials are excluded.
Changes remain uncommitted on `kvio-ubc`; no push was performed for this request.

Block-granular PUT follow-up: see [BLOCK_PUT.md](BLOCK_PUT.md) for the new
WRITE length policy, correctness rules and separate pending hardware acceptance.

Node05 follow-up acceptance: the local endpoint must be explicitly set to
`udmac0d0e2`. Stable ABI4 READ/WRITE passed on physical cards4–7, the two-round
4096-IO matrix passed on card4, typed accepted-tail block PUT passed on cards5–7,
and window16 grouped/multi-stream/serial raw Graph replay passed on card5 with
the matching Lookup vendor. See [BLOCK_PUT.md](BLOCK_PUT.md#node05-acceptance-update).
Full Decode and matched optimized Lookup-chain performance remain separate work.

## 64 AIV node05 acceptance (2026-11-13)

The final ABI4 kernel batches SQ publication and CQ consumption, including
split copies at ring wrap. It retains per-request completions, owner checking,
sticky errors and timeout handling. Native data READ/WRITE remains NPU-posted.

On physical card7, 4096 independent 576B requests with 64 AIVs/window16 achieved
READ/WRITE P50 96.111/95.451 us per batch (two rounds, 528 samples per direction).
Payload throughput derived from these medians is 24.548/24.717 GB/s. A separate
100-batch queued NPU Event measurement averaged 82.960/83.281 us, or
28.439/28.329 GB/s. These are different timing scopes; neither is single-IO RTT.
The same-run original two-AIV medians were 3196.522/3216.362 us, while the
original 64-AIV kernel was 136.231/136.876 us.

AIV counts 2/4/8/16/32/64 and windows4/8/16 were swept. Isolated window32/64
candidates were also checked but were slower at 64 AIVs; production retains
window16 as its maximum. Fixed-WQE-template reuse did not improve results and
was not merged. Graph replay passed but had slightly higher latency here.

Final correctness passed guarded payload/whole-segment verification, 0/1/7/65/
2047/4095/4096 request counts, unaligned SQ/CQ wrap, four-row Gather,
BF16/packed accepted-tail block PUT, grouped/multistream/serial raw Graph and
sticky-error isolation. Two native C++ test binaries and 41 CPU contract tests
passed. Only card7 was used; existing workers on cards0–6 were preserved.
Other services coexisted, so this is the best measured configuration in this
sweep, not an exclusive hardware bandwidth ceiling or full Decode result.

New artifacts are at `/opt/kvio-migration/installed-artifacts/aiv64-build/` in
`test`; old `block-put-build` artifacts are retained. Use explicit local endpoint
`udmac0d0e2`, `kvio_urma_aivs=64`, `kvio_urma_window=16` on node05. Nominal
native queues use 192 MiB per 64-AIV context in addition to Torch/runtime memory.

Local raw samples and report:
`/Users/william/kvio-validation/aiv64-20261113/REPORT.md` and
`performance_summary.csv`. Changes remain uncommitted.

## Rolling-window and stalled-CQ follow-up on node05

Two reversed rounds (528 samples/direction/variant) compared refill1/4/8 with
fixed window16 at 64 AIVs. READ/WRITE P50 in us were 153.906/154.501,
101.461/101.701 and 98.021/97.586 versus 96.181/95.741 for the fixed window.
Rolling refill was not adopted.

A separate matched comparison found stalled-head CQ polling better: READ/WRITE
P50 88.261/88.746 us versus 98.185/97.465 us; P95 90.749/91.457 us. After an
unproductive bulk CQ fetch, the kernel polls only the first 64B CQE, then resumes
bulk fetching after progress. Ordinary first fetch remains bulk. ABI4, per-WQE
completions, ownership/error checks, SQ barriers and window16 are retained.

The 100-queued-batch NPU Event scope reached 32.414/32.066 GB/s; Host-synchronized
P50 payload throughput was 26.731/26.585 GB/s. These scopes differ. This is shared
physical card7 on node05 while the eight-card model remained resident; model
health stayed200, but no exclusive-device peak or model Decode gain is claimed.

Head probing passed guarded remote data, partial counts, unaligned ring wrap,
accepted-tail BF16/packed block PUT, grouped/multistream/serial raw Graph and
sticky error isolation. The default source now includes this optimization.
New artifacts: `/opt/kvio-migration/installed-artifacts/aiv64-headprobe-build/`.
Old builds are retained; no model process or launch config was changed.
Full evidence: `/Users/william/kvio-validation/rolling-20261113/REPORT.md`.
