# Online KVIO P/D validation

The online path uses the existing `SfaRemoteD2HConnector` and layerwise proxy.
Prefill sends freshly computed main KV, RoPE, indexer KV and indexer scales;
Decode writes these bytes into its KVIO remote segment and indexer caches.
Every required main and draft layer must finish before Decode reports the
request ready. This path does not restore snapshots or import MemFabric.

The current data plane is a bounded socket mock. The device GET/Wait path uses
the existing device-copy mock. These runs establish functional integration;
their timings do not measure native RDMA or KVIO transport performance.

## Supported scope

- Dedicated P and D servers, PP=PCP=DCP=1; TP1 with independent DP/EP workers.
- Symmetric TP2/TP4/TP8 eager/native FULL validation, with the restrictions below.
- Eager P with chunked prefill; eager or native FULL Decode.
- No MTP, or MTP3 enabled on both servers with real draft-layer weights.
- Sparse offload and `turbo_lookup` on D; both prefetch options default off.
- Asynchronous scheduling and prefix caching disabled.
- Both connector sides explicitly select `transfer_backend=kvio`,
  `kvio_mock=true` and layerwise operation. D sparse-offload configuration
  also selects KVIO mock. Omitting the backend retains MemFabric behavior.

The checkpoint `/data/model/GLM-5.2-w4a8c8-reduced` contains eight real main
layers, with approximately 30.68 GiB of weight files. Its config advertises
one draft layer, but its weight index excludes that layer. Use it without
MTP, or prepare a separate checkpoint with actual draft weights and matching
layer names and quantization metadata before enabling MTP. Keep the original
checkpoint unchanged and record the derived checkpoint's provenance.
Actual peak memory depends on the runtime and must be checked during startup.
A reduced-model pass does not establish full-model acceptance.

The complete 78-layer C8 checkpoint has approximately 377 GiB of weight files.
The TP1/DP16/EP16 configuration needs sixteen cards per server. A separate
TP8/DP1/EP8 P8+D8 configuration has passed eager/native FULL MTP0/BS1 and
eager MTP3/BS2 functional acceptance on sixteen cards; the separate
admission-controlled MTP3/BS2 and BS4 eager/FULL scope is recorded below.

## Component and process tests

CPU tests use the production transport, workers and connector routing:

```bash
python3 -m pytest -q \
  tests/ut/kv_offload/test_kvio_pd_transport.py \
  tests/ut/kv_offload/test_kvio_pd_worker.py \
  tests/ut/kv_offload/test_kvio_pd_connector.py \
  tests/ut/tools/test_kvio_online_pd_benchmark.py
python3 -m tests.e2e.nightly.single_node.ops.singlecard_ops.test_dsa_kvio_online_pd \
  --device cpu
```

The process fixture starts separate P and D processes with actual production
connectors. It checks BF16 and packed-C8 caches, independent physical page IDs,
a 145-token prompt crossing a 128-token page, indexer scales, required draft
layer completion, untouched page tails, cancellation, allocation generations,
stale packets and actual destination readback hashes. It does not emulate
the model's MTP acceptance algorithm; accepted-tail boundaries remain covered
by `test_dsa_kvio_mock_tail.py` and actual model runs.

Run the same fixture on an available NPU with matching native SFA bindings:

```bash
python3 -m tests.e2e.nightly.single_node.ops.singlecard_ops.test_dsa_kvio_online_pd \
  --device npu:0
```

The NPU variant additionally runs GET/Wait and native resident SFA against
fresh-source reference bytes in eager execution and three graph replays.
It validates component graph capture, not vLLM's FULL dispatch.

## Actual model acceptance

The controller prepares three launch scripts and can start their process groups.
It only stops process groups that it starts. Use disjoint available cards and
an existing runtime environment script and matching operator binding directory.
Start with no MTP, eager Decode and one 128-token request:

```bash
python3 benchmarks/sparse_kv_offload/run_online_pd.py \
  --model /data/model/GLM-5.2-w4a8c8-reduced \
  --env /path/to/runtime-env.sh \
  --binding-dir /path/to/matching-torch-extension \
  --prefill-devices 0 --decode-devices 1 \
  --prefill-batch-tokens 1024 \
  --prompt-tokens 4096 --output-tokens 128 --rounds 1 \
  --mtp-tokens 0 --decode-eager \
  --baseline-results /path/to/matching-resident-eager/baseline.json \
  --output /tmp/kvio-online-eager-128 \
  --prepare-only
```

Inspect `config.json` and the generated scripts, then rerun with a new output
directory and without `--prepare-only`. Each run records role logs, process IDs,
raw responses, per-worker audits and `summary.json`. The default P batch is
1024 tokens to bound chunked-prefill workspace.

After the first stage passes, enable `--mtp-tokens 3` on both sides. Next
remove `--decode-eager` to request native FULL Decode; the controller requires
actual `Replaying aclgraph` evidence in `decode.log` and records
`native_replay_observed`. Finally use `--output-tokens 512 --rounds 3`.

Acceptance requires exact generated token IDs, nonzero online payload bytes,
matching producer-send and consumer-readback SHA256 values for every component,
all requests completed, nonzero sparse GET descriptors, and zero MemFabric
modules in worker audits. Mock timing or repeatability alone is insufficient.

Actual execution requires explicit `--baseline-results`; `--prepare-only`
can omit it. The controller sends only the measured prompt IDs through the
online proxy. It does not first generate an ordinary paged-cache reference on
P: that changes the producer cache history, and ordinary paged C8 and resident
C8 attention can follow different token trajectories even in the same eager
mode.

Use a separately acquired reference with matching resident Attention layout,
execution mode, MTP, request order, input/output lengths, checkpoint, seed and
cache dtypes. The accepted MemFabric reference is explicitly labeled
`memfabric_gather_resident`, with the real SFA connector, SDMA transport and
both prefetch options enabled to select Gather + resident SFA. Its provenance
records sparse offload as enabled. This is a comparison artifact; MemFabric
does not participate in the KVIO online process.

The loader also supports the standalone no-offload schema produced by
`run_online_pd_baseline.py` for controlled comparisons. That ordinary paged
reference is not automatically an equivalent resident-path golden. Preserve
the real source type and use strict token equality; do not relabel an offload
reference as standalone or relax a mismatch.

Acquire a new matching reference for every MTP/execution-mode/output-length
stage. Its `baseline.json` stores exact prompt and output token IDs and the
checkpoint configuration digest. FULL references and online FULL runs must
both record actual native replay evidence. Keep the same request order on
fresh P/D instances for the reference and KVIO runs.

Then run online P/D with that measured FULL reference:

```bash
python3 benchmarks/sparse_kv_offload/run_online_pd.py \
  --model /data/model/GLM-5.2-w4a8c8-reduced \
  --env /path/to/runtime-env.sh \
  --binding-dir /path/to/matching-torch-extension \
  --prefill-devices 0 --decode-devices 1 \
  --mtp-tokens 3 --prompt-tokens 4096 --output-tokens 128 --rounds 1 \
  --baseline-results /path/to/matching-resident-full/baseline.json \
  --output /tmp/kvio-online-full-128
```

Preserve the checkpoint identity, runtime, binding versions, launch commands
and raw results alongside each completed acceptance report.

## Multiple requests and client queueing

`--request-scenarios /path/to/requests.json` selects explicit request order and
per-request lengths. It replaces the fixed `--rounds`, `--prompt-tokens` and
`--output-tokens` workload. For example:

```json
{
  "client_concurrency": 2,
  "max_num_seqs": 1,
  "requests": [
    {"request_id": "partial-2177", "prompt_tokens": 2177, "output_tokens": 128, "group": 0},
    {"request_id": "partial-4095", "prompt_tokens": 4095, "output_tokens": 128, "group": 1},
    {"request_id": "queued-4096", "prompt_tokens": 4096, "output_tokens": 128, "group": 2},
    {"request_id": "queued-4225", "prompt_tokens": 4225, "output_tokens": 128, "group": 2}
  ]
}
```

This checks two sequential requests followed by two overlapping clients, with
one device request executing at a time. It does not validate device batching.
With `--max-num-seqs 1`, each concurrent group starts after
Decode becomes idle; the controller observes one running request and zero
waiting requests before submitting its successor, then requires an actual
waiting request while its predecessor remains incomplete. Metrics are updated
from engine outputs, independently of the periodic text-statistics log.
Unobserved overlap is a failure, including when a request finishes too quickly.
`queue-evidence.json` records the observed admission pairs and gauges.

Use the identical scenario file for reference collection and KVIO execution.
The golden includes the normalized scenario and its SHA256, request IDs,
groups, per-request lengths, exact input/output token IDs and queue evidence.
Changing order, grouping, concurrency, token IDs or lengths invalidates it.
An optional `prompt_token_ids` list supplies an exact prompt instead of
tokenizing generated text; its length must match `prompt_tokens`. Each prompt
must exceed TopK and leave context space for its output and draft tokens.

Both the standalone diagnostic tool and the temporary resident reference
wrapper can reuse this scenario format. Acquire the matching resident golden
first, then run:

```bash
python3 benchmarks/sparse_kv_offload/run_online_pd.py \
  --model /path/to/checkpoint --env /path/to/runtime-env.sh \
  --binding-dir /path/to/matching-torch-extension \
  --request-scenarios /path/to/requests.json --max-num-seqs 1 \
  --mtp-tokens 0 --decode-eager \
  --baseline-results /path/to/scenario-reference/baseline.json \
  --output /tmp/kvio-online-scenarios
```

For FULL/MTP3, acquire a separate resident reference with both sides using
MTP3, then pass `--mtp-tokens 3` and omit `--decode-eager`. Exact token matching
and native replay evidence remain mandatory.

`--cancel-probe` runs an independent HTTP disconnect/recovery check after all
formal golden comparisons. It opens a new stream, observes a registered D
request with nonzero received bytes and incomplete KV components, closes the connection, and waits
for cancellation and resource release. A healthy request then checks complete
output length, fresh send/readback hashes, unchanged engine sessions and no
MemFabric imports. This diagnostic has no token-golden claim and does not
change the formal reference request history. Results go to `cancel-probe.json`.

Final validation waits for zero active requests and owned blocks on D, and
zero active requests, sessions, progress entries and active cancellation state
on P. Only completed receipts contribute successful hash pairs; partial
cancelled payloads are never counted as completed transfers.

## Symmetric TP2/TP4/TP8 eager/FULL validation

`--tensor-parallel-size` is independent of the device lists. With
`--prefill-devices 0,1 --decode-devices 2,3 --tensor-parallel-size 2`, each
role has TP2, DP1 and EP2. The device lists do not become two DP replicas.
For TP2/TP4/TP8, each role requires one complete TP group and eager or native
FULL Decode. The initial prefetch stage used MTP0 and capacity 1; MTP3 and
capacity-2/4 model acceptance is limited to the completed scope below.
Either prefetch option can be enabled
independently or together; both default off. Prefill remains eager. The existing
TP1 capacity-2/4, FULL and MTP paths keep their existing settings.

The cold main KV segment is shared inside the D TP group. P rank 0 sends main
KV to D rank 0; each P rank sends its local indexer and scales to the matching
D rank. Every D rank retains its own hot cache and submits its own GETs.
Only TP rank 0 commits main PUTs. Readiness and failure publication must cover
the entire TP group before sampled output becomes visible.

Each worker writes a distinct `worker-dpN-tpM.json` audit. Validation requires
every expected rank, completed request components and released resources,
with rank-local indexer/scale hashes and positive GET work. Main hashes and
positive PUT counters belong to rank 0; non-owner ranks must report zero PUTs.
Hash comparison includes the DP/TP identity so one rank cannot overwrite or
stand in for another. Both roles additionally record actual completed forwards
for every formal response child in `tp-forwards-dpN-tpM.jsonl`.

Every D rank records the actual shared store's `fstat` identity. The group's
`st_dev`, `st_ino` and positive file size must match exactly. A common path or
matching main hash alone does not establish shared physical backing. Each
rank's mapped host/device addresses are recorded but may differ between
processes. The summary retains this physical-backing evidence.

Collect a fresh same-TP resident golden first; a different TP golden is rejected. Golden
provenance includes the exact TP, DP and EP topology, the original mode/MTP/
input checks and completed forward evidence from every TP rank on both roles.
The acceptance environment provides
`/tmp/kvio_resident_tp2_reference.py` for this explicit MemFabric resident
collection. Its actual Gather/resident reference settings remain recorded;
it does not enable prefetch in the KVIO run or add MemFabric to KVIO workers.
The same scenario then runs through KVIO, for example:

```bash
python3 benchmarks/sparse_kv_offload/run_online_pd.py \
  --model /path/to/checkpoint --env /path/to/runtime-env.sh \
  --binding-dir /path/to/matching-torch-extension \
  --prefill-devices 0,1 --decode-devices 2,3 --tensor-parallel-size 2 \
  --request-scenarios /path/to/tp2-eager-scenario.json --max-num-seqs 1 \
  --mtp-tokens 0 --decode-eager \
  --baseline-results /path/to/fresh-tp2-resident/baseline.json \
  --output /tmp/kvio-online-tp2-eager
```

Prepare-only generation and CPU audit tests establish the test setup. Actual
TP2 numerical correctness, shared-mapping visibility and transfer completion
require the corresponding real model run and complete rank evidence.

For native FULL, omit `--decode-eager` and select `--compilation-mode 0`.
This retains `FULL_DECODE_ONLY` capture/replay while disabling the
`torch.compile` frontend. The default mode 3 retains vLLM compilation.
The matching reference must record the same compilation mode; legacy
references without that field are accepted only as mode 3. Every D rank
must record successful native `UpdatableGraph.replay` calls inside completed
forwards for every formal request. Capture-only, eager and warmup calls
cannot establish formal native replay.

On the current PyTorch 2.10 runtime, mode 3 fails before capture in
`ShapeEnv.produce_guards_verbose` with an empty symbol-source list.
Disabling AOT and using a fresh cache do not resolve it. Mode 0 provides an
explicit native FULL validation path; it does not establish correctness or
performance of the unavailable compiled path. The system Torch remains
unchanged. See the [Graph boundary analysis](../../docs/common/multi-stream-analysis/kvio-prefetch-decode.md).

MC2 reserves its active mask rounded up to a TP multiple at initialization,
matching the existing forward padding of hidden states and router logits.
This fixes single-token TP2 profile runs where rank 1 received an empty mask
for a nonempty hidden shard. It adds at most TP−1 boolean entries without
adding per-step allocation, kernels or host readback. Both transfer backends
use this initialization fix; TP1 and already aligned budgets are unchanged.

### Controlled TP4/TP8 expansion

Use `--tensor-parallel-size 4 --prefill-devices 0,1,2,3 --decode-devices 4,5,6,7`
for P4→D4, or TP8 with devices 0–7 and 8–15. Both roles remain DP1, with
EP equal to TP. The same shared cold pool, per-rank indexer/scales and local
hot cache, owner-only PUT and all-rank completion protocol apply. The indexer
cache layout remains the model's existing layout; it is not manually divided
by TP. PP/CP remain 1. This initial expansion used MTP0 and capacity 1; later
MTP/batch acceptance is scoped separately below. Select
`--hidden-state-prefetch`, `--indexshare-prefetch` or both for prefetch validation.
Asymmetric TP and multi-node sharing are outside this expansion.

The acceptance environment's independent
`/tmp/kvio_resident_tp_scale_reference.py --repo-root /path/to/this/repo`
collects a fresh eager or native FULL reference for each TP. FULL additionally
uses `--decode-full --compilation-mode 0`. Run the corresponding KVIO case
with exactly the same topology, request scenarios and compilation mode; TP2
results cannot replace TP4/TP8 evidence. For TP8, reference and KVIO P8/D8
pairs run sequentially on the same sixteen cards.

Every rank's connector port is reserved as `kv_port + rank`. The controller
rejects overlap with any other role's connector range or HTTP/distributed
port, including collisions only at the highest rank and TCP range overflow.

The scale device fixture `test_dsa_kvio_tp_scale.py` selects every nonowner
failure rank independently: 12 TP4 and 28 TP8 cases across BF16/C8 and
eager/FULL. These tests check shared backing, CPU writes, dynamic GET counts,
owner cross-page PUT and sticky group rejection. They supplement real model
HCCL/Lookup/Attention and exact token checks; they do not replace them.
Do not count skipped cases as successful acceptance. Local finalization failure
poisons the group and requires engine reconstruction; it does not roll back
already-cleared local dirty state on other ranks or provide in-place recovery.

## Actual device batches of 2 or 4

`--max-num-seqs 2` or `4` selects a separate device-batch acceptance mode.
Each scenario group is sent as one HTTP completion with a
`prompt: list[list[int]]`; vLLM expands it into independent child requests.
`client_concurrency` must be 1 because a single HTTP request contains the
whole group. At least one group must fill the selected capacity, no group
may exceed it, and children in one group must have the same output limit.
Groups complete in their declared order. For example:

```json
{
  "client_concurrency": 1,
  "max_num_seqs": 2,
  "requests": [
    {"request_id": "batch-child-a", "prompt_tokens": 2177, "output_tokens": 128, "group": 0},
    {"request_id": "batch-child-b", "prompt_tokens": 4095, "output_tokens": 128, "group": 0}
  ]
}
```

TP1 uses one local P card and one separate local D card; symmetric multi-TP
uses one complete TP group per role and requires local batch evidence on every
rank. Increasing DP and summing worker activity does not prove a device batch.
The D token budget covers `max_num_seqs * (MTP width + 1)`, block allocation
covers all requests, and FULL capture sizes cover each active request count.
P remains eager and chunked; D supports eager or native FULL/MTP3 validation.
These settings prepare the test and do not themselves establish acceptance.

A benchmark observer wraps the actual local `NPUModelRunner.execute_model`
without changing scheduling or model computation. It records successful
forwards with exact scheduled child IDs, token counts, input-batch IDs and
CPU request progress. A qualifying step must contain every child from the
same HTTP group on one rank, after each child's prompt has been computed.
The actual response ID and each unique choice index identify the children;
missing, duplicate or unrelated choices fail. Both an incomplete prefill and
`running=1, waiting=1` fail the device-batch gate. Raw observations are in
`decode/batch-steps-dp*.jsonl`; `device-batch-evidence.json` preserves the
matching local step for every group.

Acquire a new **same-batch resident reference** on fresh P/D processes before
running KVIO. The reference must use the same model, mode, MTP configuration,
capacity, HTTP prompt grouping, exact child input order and output lengths,
and must itself record qualifying local decode steps. Existing sequential
or queue-only goldens cannot qualify, even when their prompts happen to match.
The acceptance environment's temporary
`/tmp/kvio_resident_device_batch_reference.py` collects the explicit MemFabric
Gather/resident reference with the same audit helper. Preserve that collector
and its launch configuration with the reference artifacts. Reference collection
uses MemFabric independently; the KVIO runtime retains its existing backend.
Then run the ordinary controller with the new measured baseline:

```bash
python3 benchmarks/sparse_kv_offload/run_online_pd.py \
  --model /path/to/checkpoint --env /path/to/runtime-env.sh \
  --binding-dir /path/to/matching-torch-extension \
  --request-scenarios /path/to/batch2.json --max-num-seqs 2 \
  --mtp-tokens 0 --decode-eager \
  --baseline-results /path/to/same-batch-resident/baseline.json \
  --output /tmp/kvio-online-device-batch2
```

Every child must match its own measured output token IDs exactly. Batched
HTTP submission, capacity flags or a scheduler gauge alone never replace
this check or the same-step execution gate. The existing capacity-1 scenario
normalization and strict golden provenance remain unchanged.

## Descriptor PUT evidence and positive MTP acceptance

Online acceptance additionally requires positive `put_calls`,
`put_descriptors` and `put_bytes` counters from the actual descriptor PUT path.
The tested request lengths and generated tails must exercise writeback.
`summary.put_evidence` preserves these counters. When legacy
`mock_writeback_planes` or `mock_writeback_bytes` aliases are present, they
must agree with the new counters; old direct-copy totals alone cannot satisfy
the gate.

`--require-mtp-acceptance` enables a separate positive-acceptance gate. It
defaults to false and requires `--mtp-tokens 3`. The measured same-mode
reference must itself contain verified positive MTP evidence; a historical
zero-acceptance reference cannot qualify. The flag installs a benchmark-only
sampling observer without changing proposals, rejection sampling or weights.

The observer captures each request's scheduled draft token IDs before
`sample_tokens`, then records its returned CPU request IDs and sampled token
lists. A sampled width of 1 contains only the bonus token and proves no
accepted draft. Every claimed accepted token must equal the corresponding
prefix of that exact request's scheduled draft IDs, with the bonus excluded.
No additional device readback is introduced by this observer.

Actual speculative accepted/drafted metrics are read before and after the
formal requests. The controller waits for the completed-decode request count
to cover exactly those requests, filters sampling observations by actual HTTP
response ID and child choice index, and requires a positive accepted total
that exactly equals the metric delta. This window closes before any separate
cancellation/recovery probe. Warmup, unrelated requests and bonus tokens cannot
satisfy it. Raw metrics and `mtp-acceptance.json` preserve the evidence;
`summary.mtp_acceptance_evidence` records the verified result.

Natural-prompt screening remains exploratory. Even when a real probe observes
positive acceptance, collect a fresh same-mode resident reference on new
engines before the KVIO comparison. The temporary acceptance-environment
collector `/tmp/kvio_resident_positive_mtp_reference.py` installs the same
observer and writes `baseline.json` only after the positive gate passes. A
fresh selected prompt that accepts zero fails this gate; its diagnostic
outputs are retained. An explicit scenario containing the original natural
probe's prompt prefix/order may then be measured on another fresh engine.
Probe outputs from an existing cache history must never be reused as golden
outputs. The ordinary KVIO controller then uses the independently measured
baseline with `--require-mtp-acceptance` and retains exact token matching.

## KVIO prefetch validation

The online controller accepts independent `--hidden-state-prefetch` and
`--indexshare-prefetch` flags. `--prefetch-top-k` controls prediction width in
the range 1–2048 and defaults to 2048. All three preserve the default disabled
behavior unless a prefetch flag is selected. P remains eager with sparse
offload disabled; these options configure D.

Use the same measured resident golden and request order to compare no
prefetch, hidden-state only, IndexShare only, and both options. Prefetch flags
are recorded in `config.json` and `summary.json`; they do not weaken or alter
the model/input/MTP/execution-mode/request-order golden validation. For example,
add the following to an otherwise identical scenario command:

```bash
--hidden-state-prefetch --indexshare-prefetch --prefetch-top-k 256
```

Enabling a flag is insufficient for acceptance. Every enabled pipeline must
submit real device GET descriptors, and a disabled pipeline must submit none.
The final audit records `demand_gather_calls`/`demand_get_descriptors`,
`hidden_state_gather_calls`/`hidden_state_get_descriptors`, and
`indexshare_gather_calls`/`indexshare_get_descriptors`. These counters update
inside the existing Gather finalizer during eager execution and graph replay;
zero-descriptor warmup calls cannot satisfy the gate. The legacy total counters
sum all three purposes. `summary.prefetch_evidence` preserves the values.

Run the independent device tests before interpreting model results:

```bash
python3 -m pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_dsa_kvio_prefetch.py
```

These cases supply explicit predicted token IDs to real native prediction and
reconcile Lookups. They check exact prediction hits, remaining demand misses,
wrong and insufficient predictions, BF16/C8 payloads, caller-private ready
plans, shared-workspace serialization, MTP verification rows, dynamic graph
replay, and pool reuse after draining cancelled prediction work. Independent
reference bytes and native resident SFA outputs must agree exactly. Hidden-state
projection arithmetic is exercised by the actual online model instead of being
simulated in this component fixture.

Actual prefetch descriptor counters plus exact model tokens establish functional
integration. Performance and compute/transfer overlap require separate timeline
profiling after correctness passes. Device-copy mock timing does not measure
native KVIO or RDMA performance, and enabling a transfer stream alone does not
prove overlap.

## Validated results (2026-11-08)

The real eight-main-layer model passed eager online P/D with a 4096-token
prompt and 128 output tokens. An isolated checkpoint adding the original MTP
weights (layer 78 renamed to 8, payload hashes unchanged) then passed native
FULL Decode with MTP3: three requests, each 4096 prompt and 512 output tokens.
All 1536 generated tokens exactly matched a separately measured MemFabric
Gather/resident reference using the same checkpoint and request order.

The FULL run transferred 86,728,704 bytes across 45 request/component pairs,
including actual draft KV and indexer caches. All producer-send and device
readback hashes matched; both worker audits had zero MemFabric modules and
zero transfer failures. Decode recorded actual native replay and 303,245 GET
descriptors. All task NPU processes exited after acceptance.

The reduced model drafted tokens but accepted none. This model run therefore
covers MTP rejection and fallback; accepted-tail boundaries remain covered by
the separate device tests. BF16 and packed-C8 two-process transfer/SFA tests
passed in eager and three graph replays, and 623 combined CPU tests passed.
Scoped CI passed. Full-repository CI retains existing unrelated C++ codespell
and `reproduction.md` whitespace failures.

The local evidence directory is
`benchmarks/sparse_kv_offload/results/kvio_online_20261108`; raw container runs
are under `/tmp/kvio-online-acceptance-20261108`. These results establish the
mock online integration on one card per role. Full 78-layer online P/D,
multiple-card online validation and native RDMA remain unverified.

## Lifecycle and multi-request acceptance (2026-11-08)

Both eager and FULL/MTP3 passed the four-request scenario above on the real
eight-main-layer checkpoint (with actual draft weights added for MTP).
All eight requests, 1024 generated tokens in total, exactly matched separately
measured same-mode resident references. Each mode recorded actual
`running=1, waiting=1` client queue evidence; device `max_num_seqs` remained 1.

The FULL HTTP cancellation probe disconnected after observing 251,904 received
KV bytes while the load was incomplete. Both roles recorded one cancellation,
zero failures and unchanged sessions, then completed a fresh 128-token request.
Its 15 successful component send/readback pairs matched. Final active requests,
D block leases, P sessions, progress and active cancellation state were zero.
The recovery probe checks lifecycle and byte integrity, with no token-golden
claim for its additional request. Eager also verified cancellation before the
first payload, followed by healthy service on the same engines.

The separate two-process NPU fixture passed BF16 and packed C8 with 80 requests
per dtype, interleaved page mappings, partial-transfer cancellation, generation
reuse, stale traffic rejection and bounded 64-entry history. Native SFA eager
and three graph replays matched the existing fresh-source oracle. CPU regression
covers actual ASGI disconnects, upstream stream closure, dispatch joins, lost
ACKs, exact-frame retries, network recovery and receiver restart rejection.
The final combined CPU regression passed 723 tests; scoped CI passed, with
only the previously documented unrelated failures in full-repository CI.

Local evidence is under
`benchmarks/sparse_kv_offload/results/kvio_lifecycle_20261108`; raw model runs are
under `/tmp/kvio-online-scenarios` in the dedicated validation container. All
NPU processes were released. This remains mock validation on one card per role,
with MTP acceptance zero on the reduced model; full-model online P/D, device
batching, native RDMA and MTP acceptance above zero remain outside this evidence.

## Prefetch acceptance (2026-11-08)

Hidden-state only, IndexShare only and dual prefetch each passed the four-request
scenario in both eager/MTP0 and FULL/MTP3. Every configuration generated
4 × 128 tokens exactly matching its separately measured same-mode resident
golden. Prompt lengths were 2177, 4095, 4096 and 4225, with actual client
queueing evidence and device `max_num_seqs=1`. Prediction budget was 256.

This used the real eight-main-layer GLM-5.2 W4A8C8 checkpoint. FULL additionally
loaded the original MTP layer's unchanged payload under layer 8. P and D ran
on independent single cards/processes, each with TP/PP/CP1. All three FULL
configurations recorded actual native replay. Enabled pipelines submitted
nonzero device GET descriptors; disabled pipelines submitted zero. Completed
component send/readback hashes matched, with no transfer failures or
MemFabric modules on either role.

Hidden-state eager and FULL also passed an independent in-flight HTTP
cancellation/recovery probe:

| D mode | Received bytes at disconnect | Recovery tokens | Matching recovery component pairs |
| --- | --- | --- | --- |
| eager/MTP0 | 167936 | 128 | 13 |
| FULL/MTP3 | 251904 | 128 | 15 |

Both roles recorded one cancellation, zero failures, unchanged sessions and
zero final active requests/resources. Recovery results establish lifecycle
and byte integrity, with no additional token-golden claim. The actual MTP
draft ran but accepted zero tokens; acceptance above zero still requires
separate model evidence. Ten NPU prefetch cases and 834 combined CPU tests
passed, including private plans, shared-workspace ordering, prediction
hits/misses, Graph replay and pool reuse.

One unprofiled four-request observation measured mean inter-token latency
from Prometheus delta sum/count (508 intervals): eager off 34.362792 ms versus
dual 37.594059 ms (+9.4034%); FULL off 68.214820 ms, hidden 68.965177 ms
(+1.1000%), IndexShare 64.980492 ms (-4.7414%) and dual 66.186778 ms (-2.9730%).
Eager uses MTP0 and FULL uses MTP3, so their values cannot be compared across
modes. These are single-run mock observations without a statistical speedup
claim. Both prefetch options remain disabled by default.

Separate invasive profiles of off-eager, dual-eager and dual-full passed all
four golden requests, profiling only the first 2177-prompt/128-output request.
Copy interval overlap with selected matmul/prolog kernels on other streams
was 0% of copy union for off-eager, 28.245% for dual-eager and 3.286% for
dual-full. Eager plan/copy calls increased from 1024 to 1152 (+12.5%); native
task count increased from 44814 to 48270. These observations establish
selected cross-stream overlap and extra work, without proving a shorter main
critical path, CPU bound behavior or bandwidth contention. `_copy` includes
zero-work batches and uses the same name for GET/PUT, so valid purpose-specific
GET counts come from the device counters instead. Profile timing is excluded
from the latency comparison, and FULL/MTP3 kernel costs are not compared
against eager/MTP0.

For the complete Plan + Validate + Copy pipeline, the corresponding overlap
ratios were 0%, 2.9317% and 7.9596% of pipeline interval union. Eager dual added
384 pipeline tasks (+12.5%) and 205167.491 µs of pipeline interval union
(+12.36%). These pipeline measurements include planning, validation and
zero-work calls; they establish real concurrency and its extra work rather
than pure-transfer overlap or a wall-clock speedup.

The local evidence archive is
`benchmarks/sparse_kv_offload/results/kvio_prefetch_20261108`; it is not included
in this code commit. See the tracked
[multi-stream analysis](../../docs/common/multi-stream-analysis/kvio-prefetch-decode.md).
Raw container runs are under `/tmp/kvio-prefetch-20261108`.
This validates reduced-model mock integration, without extending the claim to
the full 78-layer model, multi-card P/D or native RDMA.
Task-owned NPU processes were released; final device state is recorded in the
container's `/tmp/kvio-prefetch-20261108/cleanup/npu-smi-final.txt`.

## Failure and ownership

Each request carries an allocation generation and producer/receiver session.
Destination pages remain leased while copies are in flight; payload ACKs occur
after the destination copy completes. Cancelling a request joins its copy and
releases its leases before reuse. Old-generation packets cannot write a new
allocation. A bounded receipt history preserves completed component hashes.

The bounded cancellation handshake identifies the request generation and both
peer sessions. A matching cancellation acknowledgement ends that request on P
without poisoning unrelated requests. D's destination remains protected from
late writes. Completed cleanup and explicit cancellation are tracked
separately; cancelled partial hashes are retained as diagnostic evidence only.

Only an identical most-recent frame for a component can be acknowledged again:
the full header and payload digest must match, without copying or hashing its
bytes twice. Transient communication failures allow at most three attempts,
bounded by the request deadline; remote errors and malformed replies are never
retried. Completed and cancelled generations retain at most 64 terminal records.
A new receiver session cannot resume an old allocation.

An unrecoverable transmission failure, discontinuous component, layout mismatch
or exhausted timeout is fatal for that worker. Polling raises an error requiring engine
rebuild; the implementation does not continue with incomplete KV or rely on
upstream HMA recompute. A stale-generation packet rejected before touching an
active request does not poison the new allocation.

## Functional closure: descriptor PUT and actual device batches (2026-11-08)

Accepted-tail writeback now emits whole-page PUT descriptors into the existing
workspace, executes mock GetPutBatch and SendWait, validates every generation,
and clears dirty state only after the entire batch succeeds. It no longer
copies payloads directly before recording PUT statistics. Invalid or overflowing
batches move no bytes; completion failures retain dirty state and poison the
context. The manager joins the shared KVIO stream, including interrupted
submissions, and checks failures before publishing that step's sampled output.
MemFabric retains its existing tail-copy and TP visibility path.

Real manager caches use `[pages, page_size, 1, token_dim]`; the backend also
accepts compact `[pages, page_size, token_dim]` views. The first B2 startup
exposed a three-dimensional-only validation check. The corrected check preserves
single-head/page-size validation, with BF16/C8 PUT-to-GET regression coverage.

A fresh FULL/MTP3 resident reference for a natural counting prompt accepted one
actual draft token. Its matching KVIO run generated all 128 output tokens
exactly, with accepted-token metrics and the CPU sampling audit both equal to
one. At the positive step, scheduled drafts were `[1122, 18557, 11661]` and
returned samples were `[1122, 5120]`: token `1122` was accepted, while `5120`
was the bonus. No draft weights, proposals or sampling decisions were changed.
The reference was collected on new engines, independently of the exploratory
prompt screening. This model observation is separate from synthetic boundary
coverage; it does not establish positive acceptance at every page boundary.

| Actual online KVIO case | Requests × output tokens | Exact resident comparison | Committed PUT descriptors | PUT bytes |
| --- | --- | --- | --- | --- |
| FULL/MTP3, natural positive acceptance | 1 × 128 | passed | 9 | 755712 |
| FULL/MTP3, device B2 | 2 × 128 | passed | 18 | 1511424 |
| FULL/MTP3, device B4 | 4 × 128 | passed | 36 | 3022848 |
| eager/MTP0, device B4 | 4 × 128 | passed | 32 | 2686976 |

B2's local rank 0, step 3 scheduled four verification tokens for each of two
independent completion children, eight tokens total. B4 FULL recorded four
children with four tokens each at rank 0, step 3, sixteen tokens total. B4 eager
recorded four children with one token each at rank 0, step 2. All eleven formal
requests, 1408 output tokens, matched their independent references. Each child had finished
its own prefill, so this is actual device batching. The separate device fixture
covers BF16/C8, three request pools, unequal query widths, reordered ownership,
pool reuse, synthetic valid sampled widths 0–4 (including the bonus), native
Lookup/GET/SFA readback,
dynamic PUT Graph replay and failed completion without dirty publication.

All four cases enabled hidden-state and IndexShare prefetch with prediction
budget 256; each enabled purpose submitted actual GET descriptors. Successful
P/D component send/readback hashes matched, with zero failures and no retained
request allocations.

The combined CPU regression passed 911 tests, and the final five-file NPU
regression passed all 55 cases on the frozen production sources. Scoped CI passed for all changed
files. Full-repository CI retains seven existing C++ codespell findings in the
SFA operator sources; those unrelated files are outside this change.
Evidence and frozen source hashes are retained locally under
`benchmarks/sparse_kv_offload/results/kvio_closure_20261108`, with raw model runs
under `/tmp/kvio-closure-20261108` in the validation container.

This remains TP1 online P/D with the real eight-main-layer checkpoint, its
actual draft layer for FULL/MTP3, packed C8 model KV, eager P and eager/FULL D. KVIO worker
audits require no MemFabric modules, matching component hashes, real GET/PUT
activity and released request resources. The remote pool is device memory and
the online ingress is a socket mock. Native RDMA, native PUT opcode semantics,
TP greater than one, asynchronous scheduling and full-model online P/D remain
unverified. No new graph-mode performance improvement is claimed here.

## TP2 eager acceptance (2026-11-09)

The symmetric P2→D2 stage passed with the real eight-main-layer GLM C8
checkpoint, TP2/DP1/EP2 per role, MTP0, both prefetch flags disabled and
capacity 1. The cold main KV uses one file-backed CPU mmap per D TP group;
each NPU registers its own mapping. There is no per-rank cold HBM replica.
The shared path is unlinked after all-rank attachment, allowing independent
shutdown while the remaining mappings retain their physical pages.

| Actual TP2 online case | Prompt lengths | Output tokens | Exact same-TP resident comparison | Owner PUT descriptors / bytes |
| --- | --- | --- | --- | --- |
| Single request | 4096 | 128 | passed | 8 / 671744 |
| Four sequential requests | 2177, 4095, 4096, 4225 | 512 | passed | 32 / 2686976 |

All five requests, 640 output tokens, matched fresh TP2 MemFabric Gather/resident
references. Resident selection in that reference uses its existing prefetch
settings; KVIO prefetch remains disabled. This is a functional comparison,
not a timing comparison. The four-request case is sequential BS1 and is not
device batching.

In the four-request case, both D ranks recorded the same physical backing
(`st_dev=64`, `st_ino=156963340`, file size 48369664 bytes), including the
header/alignment. Each rank submitted 97413 GET descriptors. Only rank 0
submitted PUTs: 32 descriptors, 2686976 bytes; rank 1 reported zero PUT calls,
descriptors and bytes. Producer/consumer hashes matched for all 52 owner
components and 20 peer indexer/scale components. All four P/D workers recorded
actual request forwards, no loaded MemFabric modules, zero failures and no
remaining request allocations.

The combined CPU regression passed 1041 tests, including real two-process
Gloo completion/failure cases. The NPU regression passed 55 existing TP1 cases
and two new two-card BF16/C8 manager cases. The latter verify shared physical
backing, CPU/device/peer visibility, owner-only PUT, dirty retention before
group completion, rank-local failure propagation, sticky poison and cleanup.
A separate TP1 FULL/MTP3 dual-prefetch compatibility run matched all 128 output
tokens, accepted one actual draft token and observed native Graph replay.
TP2 FULL was not enabled by that compatibility check.

Scoped CI passed for all 25 changed files. Full-repository CI retains seven
existing C++ codespell findings outside this change. Raw model runs remain in
the validation container under `/tmp/kvio-tp2-closure-20261108`; source snapshots,
tests, probes and audit evidence are retained locally under
`benchmarks/sparse_kv_offload/results/kvio_tp2_20261108` and excluded from the
code commit.

Transport remains mocked, using socket ingress and mapped-host descriptor
GET/PUT. MemFabric remains supported on its existing branch. TP2 FULL,
prefetch/MTP, device batching, larger or asymmetric TP, full-model online P/D
and native RDMA remain separate work. This stage adds no graph performance
claim.

## TP2 native FULL acceptance (2026-11-09)

The symmetric P2→D2 configuration passed with the same eight-main-layer GLM C8
checkpoint, TP2/DP1/EP2 per role, MTP0, prefetch disabled and BS1. P is eager;
D uses `FULL_DECODE_ONLY`, capture size 1 and explicit compilation mode 0.
All 512 output tokens from four sequential requests (prompt lengths
2177/4095/4096/4225, 128 outputs each) exactly matched a fresh same-mode TP2
MemFabric Gather/resident reference. This is not device batching.

Both reference and KVIO recorded 512 actual native Graph replay calls on each
D rank, including 128 calls for each formal request. Warmup and capture events
were excluded. Each KVIO D rank submitted 97413 GET descriptors and shared the
same CPU backing (`st_dev=64`, `st_ino=156963757`, size 48369664 bytes). Only
rank 0 submitted PUTs: 32 descriptors and 2686976 bytes; peer PUT counters
were zero. All 52 owner and 20 peer component hashes matched. Every P/D worker
recorded successful forwards, no loaded MemFabric modules, zero failures and
released request allocations.

A shared MC2 fix rounds reserved boolean-mask capacity up to a TP multiple.
With a token budget of one, TP2 pads hidden states to two rows; the previous
one-row mask left rank 1 with an empty router mask. The fix reserves at most
TP−1 extra booleans, preserves false padding and reuses the same allocation.
It applies to both backends without adding work to each forward.

The final regression passed 1172 CPU tests and 59 NPU tests, including the
new two-card BF16/C8 dynamic replay and failure tests. Independent review
rechecked raw tokens, per-request/per-rank replay, hashes and resource release;
negative golden-mode and incomplete replay evidence were rejected. Scoped CI
passed for all 14 changed files. Full-repository CI retains the seven existing
C++ codespell findings outside this change.

Mode 3 remains blocked before capture by an installed PyTorch 2.10 ShapeEnv
`IndexError` while producing shape guards. Disabling AOT with a fresh cache
did not resolve it. Mode 0 retains native model ACLGraph capture/replay while
disabling the compile frontend; this result does not validate mode 3 or its
performance. No system Torch patch or guard removal was applied.

Raw runs are retained in the validation container at
`/tmp/kvio-tp2-full-20261109`; local evidence and frozen sources are archived
under `benchmarks/sparse_kv_offload/results/kvio_tp2_full_20261109` and excluded
from the code commit. Transport remains socket/mapped-host mock. MemFabric
remains compatible. Larger TP, TP2 prefetch/MTP/batching, full-model P/D,
native RDMA and graph performance are separate acceptance stages.

## TP4/TP8 eager and native FULL acceptance (2026-11-09)

The real eight-main-layer GLM W4A8C8 checkpoint passed symmetric P4→D4 and
P8→D8, each with DP1, EP equal to TP, BS1, MTP0 and prefetch disabled. P
remained eager; D was checked separately in eager and native FULL, both with
explicit compilation mode 0. Each row used fresh reference and KVIO services
with prompts 2177/4095/4096/4225 and 128 output tokens per request.

| Topology / Decode mode | Exact output tokens | GET descriptors per D rank | Native replays per D rank | Owner PUT descriptors / bytes |
| --- | --- | --- | --- | --- |
| TP4 eager | 512 / 512 | 97303 | 0 | 32 / 2686976 |
| TP4 native FULL | 512 / 512 | 97303 | 512 | 32 / 2686976 |
| TP8 eager | 512 / 512 | 97147 | 0 | 32 / 2686976 |
| TP8 native FULL | 512 / 512 | 97147 | 512 | 32 / 2686976 |

All sixteen formal requests, 2048 output tokens, exactly matched their fresh
same-TP/same-mode MemFabric Gather/resident references. Every P rank completed
16 formal forwards and every D rank completed 512. FULL replay was checked
on every D rank for each request, 128 times per request, excluding capture
and warmup. The four-request groups are sequential BS1, not device batching.

Every D group shared one physical 48369664-byte CPU backing. All rank-scoped
P/D hashes matched: 52 owner components and 20 indexer/scale components per
peer. Only TP0 submitted PUT; every peer reported zero PUT calls, descriptors
and bytes. All workers completed four requests without failures, loaded no
MemFabric modules, and released request ownership. All sixteen NPUs had no
remaining acceptance processes after the final pair exited.

The integrated regression passed 1484 CPU tests and 44 multicard NPU cases
with zero skips: four existing TP2 eager/FULL cases plus all 40 TP4/TP8
BF16/C8 eager/FULL nonowner-failure placements. Independent review re-read
raw tokens, original worker audits and every rank's forward/replay JSONL.
Scoped CI passed for 19 changed files. Full-repository CI retained only the
seven existing C++ codespell findings outside this change.

Raw runs remain in the validation container under `/tmp/kvio-tp-scale-20261109`.
Sources, review reports and test logs are retained locally under
`benchmarks/sparse_kv_offload/results/kvio_tp_scale_20261109`, excluded from the
code commit. Native FULL here means mode 0 ACLGraph capture/replay; the separate
mode 3 ShapeEnv limitation remains. These functional results do not establish
performance, native RDMA, full 78-layer acceptance, TP>1 prefetch/MTP/batching,
asymmetric TP or multi-node sharing. MemFabric compatibility remains intact.

## Separate TP4 native FULL performance measurement (2026-11-09)

After functional acceptance, the same KVIO configuration was measured in eager
and native FULL: eight-main-layer GLM W4A8C8, symmetric P4→D4, DP1/EP4 per
role, BS1, MTP0, no prefetch, eager P, mode 0 and capture size 1. The measured
production source is `b5369d44b9f1061d0d6303d47f2f4b0cebf0a44b`. Transport
remained socket/mapped-host mock; this is not a MemFabric versus KVIO benchmark.

Actual service launch order was `eager-h1 → full-h1 → full-h2 → eager-h2`.
Each service pair ran four untimed warmups followed by twelve formal requests,
three rounds of the same four prompts with 128 output tokens each. This gives
six formal samples per mode and prompt length, across two launch pairs.

The table reports medians of client/proxy SSE arrival times. Stable TPOT uses
output tokens 16–112. E2E includes TTFT; these are not device/kernel or
server-only timings. The reduction is relative to eager median TPOT.

| Prompt tokens | Eager stable TPOT (ms/token) | FULL stable TPOT (ms/token) | TPOT reduction | Eager / FULL E2E (ms) |
| --- | --- | --- | --- | --- |
| 2177 | 56.797 | 25.168 | 55.69% | 7852.042 / 3808.056 |
| 4095 | 57.282 | 25.160 | 56.08% | 8273.188 / 4151.246 |
| 4096 | 57.959 | 25.215 | 56.49% | 8338.040 / 4153.622 |
| 4225 | 58.768 | 25.189 | 57.14% | 8563.060 / 4243.074 |

Independent review passed all 48 formal requests and 6144 exact output tokens.
Each FULL D rank recorded 1536 formal forwards and 1536 actual native replays
per variant; eager and P recorded zero replays. Work was equal across all four
variants: each D rank submitted 291343 GET descriptors; only the owner submitted
96 PUT descriptors and 8060928 bytes. All 336 P/D component hash pairs per
variant matched; peer PUT counters were zero. Runtime snapshots before/after
and across the four variants matched within their recorded scope.

Production hash/readback, error checks and group completion remained enabled.
Only benchmark-specific per-step JSON and extra device-counter readbacks were
removed from the timed window; actual replay counts were read at request
boundaries. Small Python observation overhead remains.

All sixteen request occurrences, including warmups, were checked against fresh
same-mode references with identical ordered request history. An initial attempt
using only a four-request reference failed on a repeated input and is excluded:
the resident reference itself changed after its first four requests. Collecting
sixteen-occurrence eager/FULL references restored strict token agreement without
production changes or relaxed acceptance. Raw samples, dispersion, failed-run
diagnostics, timing helpers and independent review are retained locally under
`benchmarks/sparse_kv_offload/results/kvio_graph_performance_20261109`, excluded
from the commit. The timing controller and independent reviewer passed 87 and
21 CPU tests, respectively.

These samples characterize this controlled client workload, not a general
speedup guarantee. Snapshots cover selected source/vendor/binding hashes and
weight identities, not every framework/CANN binary or environment variable.
Native RDMA, full 78-layer performance and mode 3 compilation remain unmeasured.

## Multi-TP prefetch implementation and acceptance

The TP2/4/8 guards now admit hidden-state prediction and IndexShare follower
prefetch independently or together. The cold-store layout, owner-only PUT,
rank-local hot caches and all-rank completion protocol are unchanged. This
stage retains symmetric TP, DP1, PP/CP1, BS1 and MTP0 with mock transport.

Each worker predicts and reconciles its own TopK routes. Existing GLM prediction
coefficients are indexed by TP rank; they were not recalibrated for these TP
sizes. Their prediction quality affects extra GET work. Formal Reconcile and
the remaining demand Gather determine correctness when predictions miss.
IndexShare followers use separate consumer plans and exact historical TopK.
Every Gather purpose shares the worker's serialized KVIO descriptor stream.

Hidden-state capture cleanup now joins only the prediction/transfer streams
actually forked in that capture. An interrupted projection or prediction plan
must not join an unforked transfer stream. Successful capture still joins both;
incomplete predictions retain the existing reset/drain behavior before pool
reuse. MemFabric dispatch uses the same prefetch lifecycle.

The generated multi-TP prefetch benchmark bootstrap enables extra functional
observation. Each Decode rank reports actual configuration, initialized
pipelines, completed prediction/transfer/consume/reconcile launches and zero
pending work. Per-formal-forward device-counter snapshots prove actual GET
calls/descriptors for each enabled purpose and zero work for disabled purposes.
Every formal request on every rank must contribute demand/fallback and enabled
prefetch work. FULL contributions additionally require an actual native replay
in the same completed forward. Capture-only or warmup-only evidence cannot
qualify; BS1 observations containing multiple request IDs are rejected.

These boundary readbacks are acceptance instrumentation and are not used by
the separate performance controller. They do not establish kernel-level overlap
or graph performance. Use fresh same-TP/mode/history resident references and
fresh KVIO services for hidden-only, IndexShare-only and dual comparisons.
Device integration tests use explicit prediction IDs; real model comparisons
are required to cover prediction arithmetic and TP model execution.

### TP2 prefetch acceptance (2026-11-09)

The real eight-main-layer GLM W4A8C8 model passed all six TP2 combinations:
hidden-only, IndexShare-only and dual, each in eager and native FULL mode 0,
using a 256-candidate prediction budget. A separate dual FULL run passed the
default 2048-candidate budget. Each fresh engine received the same four ordered
prompts (2177/4095/4096/4225 tokens), with 128 outputs each and no extra
performance warmup. All 28 requests and 3584 output tokens exactly matched
fresh same-TP/mode/history MemFabric Gather/resident references.

Independent review re-read raw rounds, per-rank forward/replay JSONL and worker
audits. Each FULL variant recorded 512 successful formal native replays per D
rank, 128 per request. Every selected prefetch purpose had positive formal
request/rank device-counter deltas; disabled purposes had zero calls and
descriptors. All 72 component hash pairs per variant matched; only owner TP0
submitted 32 PUT descriptors and 2686976 bytes. Peer PUT was zero, the cold
inode was shared, and requests were released without failures or MemFabric
imports on KVIO workers.

The TP2 device matrix passed all twelve BF16/C8 single/dual-prefetch eager/FULL
cases; TP1's ten existing prefetch cases also passed. The integrated CPU
regression passed 1593 tests. The twelve code/test files passed scoped CI;
full-repository CI retains the seven preexisting C++ codespell findings.
These are functional results; extra acceptance instrumentation is enabled.
TP4/TP8 scale results are recorded separately after their independent gates.

### TP4/TP8 prefetch scale acceptance (2026-11-09)

Both topologies passed hidden-only, IndexShare-only and dual in eager and
native FULL mode 0 at the default 2048-candidate budget. Each fresh variant
used four ordered requests and a fresh same-TP/mode/history resident reference.

| Topology | Prediction budget | Variants | Exact output tokens | Formal native replays per D rank per FULL variant |
| --- | --- | --- | --- | --- |
| TP2 | 256 | 6 | 3072 / 3072 | 512 |
| TP2 dual FULL supplement | 2048 | 1 | 512 / 512 | 512 |
| TP4 | 2048 | 6 | 3072 / 3072 | 512 |
| TP8 | 2048 | 6 | 3072 / 3072 | 512 |

All 76 requests and 9728 output tokens passed exact comparison. Independent
review reconstructed raw requests, reference tokens, every formal rank/forward
and purpose-counter delta, native replay, component hashes and worker cleanup.
Each FULL request had 128 actual native replays on every D rank; capture and
warmup did not qualify. Every selected purpose had formal request/rank device
work; disabled purposes stayed at zero. Only owner TP0 submitted PUTs.

The remaining 24 TP4/TP8 device cases passed with zero skips or failures,
bringing this stage to 36 new multicard cases plus 10 existing TP1 cases.
After the final model pair exited, all eight dual-chip boards, sixteen compute
devices, had no running processes. Evidence, source snapshots, helpers and
review reports are retained locally under
`benchmarks/sparse_kv_offload/results/kvio_tp_prefetch_20261109`, excluded from
the commit. The initial binding-loader smoke failure is retained as a diagnostic;
matching bindings were loaded before all formal device acceptance runs.

This closes multi-TP prefetch functionality for the eight-layer W4A8C8,
BS1/MTP0, symmetric DP1/EP=TP mock configuration. It does not measure prefetch
speedup or validate native RDMA, compiled mode 3, MTP/batching or all 78 layers.

## Multi-TP MTP/batch and full-model validation

The published multi-TP prefetch implementation is
`72ec661ade13100274da29b3aa4445412ebcad44`. MTP/batch integration supports
symmetric TP2/4/8, MTP3 and capacity 2/4; model acceptance is limited to the
completed configurations below. Fresh resident and KVIO runs must match model,
topology, mode, MTP, HTTP child grouping and complete request history.

Each formal child joins its raw response, round, completed batch forward and
sample. Device work and physical native replays count once per rank/step, not
once per child. Natural acceptance counts only the draft prefix, excludes
bonus/padding, and matches canonical TP0 metrics once. Every formal MTP group
must show positive natural acceptance. TP0 owns main PUT; all-rank generation
checks precede publication. Prompt hashes do not replace accepted-tail readback.

### Planner specialization fix

The mock `_plan` kernel passes `HOST_K`, `HOST_V`, `KEY_MR`, `VALUE_MR` as
explicit int64 runtime scalars with `do_not_specialize`. Shape and geometry
remain constexpr. Public interfaces, GET/PUT/Wait and dynamic device `io_nums`
are unchanged; Graph nodes retain their own layer's stable scalar arguments.
The focused fix and its two tests were published in `b81ddd4f1`.

Before the fix, a full-model BS2 attempt generated 150 complete planner binaries
and 151 IR artifacts over about 562 seconds, embedding per-layer offsets/MRs,
before the unchanged HTTP 600-second deadline. This proves continued per-layer
compilation, not a deadlock. After the fix, fresh eager acceptance completed
within the same deadline. Its closed eager window contained four binaries and
four IR artifacts, one per ROWS 1/2/4/8, with four dynamic i64 arguments each.
These window-specific cache counts establish specialization behavior; they are
not a latency benchmark or measured speedup.

### Completed model scope

Fourteen fresh reference/KVIO pairs passed independent raw review:

| Model | TP | MTP | Capacity | Decode | KVIO prefetch | KV-ready barrier | Exact output tokens per pair | Natural accepted drafts per pair |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reduced target | 2 | 0 | 2 | eager / FULL | off | off | 256 / 256 | not applicable |
| reduced target | 2 | 0 | 4 | eager / FULL | dual | off | 512 / 512 | not applicable |
| reduced target + real draft | 2 | 3 | 1 | eager / FULL | off | off | 128 / 128 | 1 / 1 |
| original78 | 8 | 0 | 1 | eager / FULL | off | off | 512 / 512 | not applicable |
| original78 + real draft78 | 8 | 3 | 2 | eager | off | off | 256 | 182 |
| reduced target | 4 | 0 | 4 | eager | dual | off | 512 | not applicable |
| original78 + real draft78 | 8 | 3 | 2 | eager / FULL | off | acceptance only | 256 / 256 | 182 / 182 |
| original78 + real draft78 | 8 | 3 | 4 | eager / FULL | dual | acceptance only | 512 / 512 | 365 / 365 |

All 40 requests and 5120 output IDs matched their own fresh references. This
table covers the MTP/batch/full-model follow-up, separately from the preceding
BS1 prefetch stage. Original78 uses P8+D8, EP8/DP1; its MTP0 FULL mode 0 recorded
512 formal native replays per D rank. Four requests matched 460 owner component
hash pairs and 148 per peer. The original78 MTP3 BS2 eager pair matched 234 owner
pairs and 76 per peer, including the real draft layer. Weight payload identity
uses stat metadata rather than full hashing. Historical and fixed source epochs
remain separate; old passes are not relabeled as newest-source passes.

The original78+real-draft78 BS2/off admission-controlled eager and FULL variants
are two additional fresh pairs, each with 256 exact output tokens and 182
naturally accepted drafts. Every D rank recorded actual batch execution and
true-ready group release; FULL additionally recorded successful native replay
inside the completed batch forwards. The earlier eager pair without the barrier
remains a separate result. These controlled pairs do not establish natural
online batching or performance.

Original78+real-draft78 BS4/dual also passed two fresh admission-controlled
pairs, eager and FULL: four requests and 512 exact output tokens per pair,
365 naturally accepted drafts per pair. All eight ranks had actual whole-batch
execution, completed KV-ready group release and positive demand, hidden-state
and IndexShare GET work; FULL recorded native replay in completed batch
forwards. Descriptor and replay work shared by children is counted once per
rank/step. These controlled BS4 results have the same scheduling/performance
limits as the controlled BS2 results.

Postfix CPU checks passed 1751 integrated tests plus two scalar-binding tests.
Existing 27 NPU cases and six added scalar/cache/Graph cases passed; the first
run's six int16-arange fixture failures remain recorded. The final-source
transport matrix passed 24 cases with 112 unique rank reports and zero skips.
Independent review matched every tuple/JUnit identity, before/after source
freeze, original rank hashes, shared backing, rank-local GET and owner-only PUT.

The later integrated admission benchmark snapshot (`admission-1`, 662 selected
source files) passed 1813 CPU tests, with zero failures, errors or skips. This
is a new source epoch. The fourteen model pairs and the 24-case/112-rank device
result keep their actual earlier source/runtime bindings; they were not rerun
on this newer snapshot.

A separate six-case temporary plan-diagnostic observer passed eager/native
capture checks. It observes device valid/hit/miss/invalid, IO/error and ready/slot
evidence without changing production operators or their interfaces. These
temporary observer checks are separate from the production test matrix and do
not qualify an unobserved model case. Their first PATH setup failure is retained;
the corrected setup passed all six cases.

A separate fixed-window TP4 FULL model diagnostic reached a maximum observed
batch of three, captured zero rows4 plan snapshots and produced no complete
device-batch evidence file. That attempt failed and retains
`model_acceptance=false`; it does not increment the primary model-pair count.
Any later diagnostic rerun needs its own source/runtime binding and remains
separate from primary acceptance.

On the integrated `admission-1` snapshot, a fresh acceptance-controlled TP4 FULL
BS4/dual diagnostic completed 512 exact output tokens. Its four D ranks each
recorded 128 physical completed forwards with native whole-batch replay. The
original positive-GET gate also passed independent recomputation. Plan proof
qualified only the predeclared steps 96–127; observed pure-decode execution
outside that window does not extend the plan-proof domain. The report remains
`model_acceptance=false` and is separate from the fourteen primary pairs.
The reported rank-local GET counts were 48463–48549 demand, 1001–1119 hidden
and 47988 IndexShare. The fixed 32-step window exported 128 actual device-plan
records across four ranks; no complete plan proof is claimed outside it.

### Queueing, controlled admission and coverage limits

An HTTP prompt array and `max_num_seqs` do not guarantee simultaneous Decode
execution. Natural online queueing may finish one child's KV receive before
another, so complete HTTP outputs alone do not prove an actual device batch.
The normal service keeps its natural scheduling. Acceptance still needs a
completed forward containing every group child on every rank after prompt KV
is ready, plus the matching mode, replay and transfer evidence.

An opt-in, acceptance-only bootstrap can hold **actual completed KV receive
notifications** until all children of one HTTP parent are ready, then release
the group together. It runs on both the fresh resident reference and KVIO
target. It never invents completion, changes tokens or forces draft acceptance.
Partial groups, cancellation, identity conflicts and timeout fail the run.
Per-rank received/released logs must match the exact response children and the
independent actual-batch audit. This controls functional coverage; it does not
establish natural service batching, throughput, latency or prefetch speedup.

The benchmark option `--batch-admission-barrier` defaults off. Enable it on
both `run_online_pd_resident.py` and `run_online_pd.py` for controlled tests;
it requires complete capacity-sized BS2/BS4 groups, one HTTP client and DP1
per role. It cannot be combined with `--cancel-probe`. Baseline loading requires
the same explicit admission mode and
revalidates each rank's received/released history. A historical baseline without
that mode field is treated as ordinary scheduling and cannot qualify a
barrier-enabled target.

The earlier TP4 FULL BS4 dual and TP8 eager BS4 dual runs did not pass their
required hidden-state pure-decode transfer coverage gate. Their original
unqualified outcomes remain separate from the later controlled diagnostic. TP8 returned 512 output tokens, but zero
qualified hidden GET work is insufficient evidence for that gate. Admission
GETs and whole-run totals do not replace pure-decode miss evidence. Zero GET
can reflect all hits; it does not alone prove a calculation or transport fault.
An all-hit claim needs the matching device valid/hit/miss/invalid, IO/error and
ready/slot evidence; missing evidence remains unqualified. All-hit coverage also
does not replace a separate positive-miss/GET/Wait case.

Default-scheduling original78+draft78 BS2 FULL or BS4 dual, remaining reduced
TP4/TP8 batch/prefetch combinations and TP2 MTP3 BS4 remain outside the primary
acceptance table; the later TP4 diagnostic is recorded separately above. The
admission-controlled BS2/off and BS4/dual pairs do not qualify other combinations. The earlier full-model FULL-only attempt failed reference
batch-audit collection and is retained without a model-pass claim. Fresh reduced
MTP3 BS2/BS4 references with zero natural acceptance and screen-positive followed
by fresh-zero attempts remain recorded. Screening and constructed acceptance
widths never count as natural model acceptance.

All transport remains socket/device-copy mock. KVIO workers do not load
MemFabric; the independent resident reference uses it. Native RDMA, general
prefetch performance, profiler-proven overlap, draft Graph and compiled mode 3
remain outside this acceptance scope.
