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

- Dedicated P and D servers, TP=PP=PCP=DCP=1; independent DP/EP workers.
- Eager P with chunked prefill; eager or native FULL Decode.
- No MTP, or MTP3 enabled on both servers with real draft-layer weights.
- Sparse offload and `turbo_lookup` on D; both prefetch options disabled.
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
The established TP1/DP16/EP16 configuration needs sixteen cards per server;
a simultaneous full-model P/D pair therefore needs two sixteen-card groups.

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

## Failure and ownership

Each request carries an allocation generation and producer/receiver session.
Destination pages remain leased while copies are in flight; payload ACKs occur
after the destination copy completes. Cancelling a request joins its copy and
releases its leases before reuse. Old-generation packets cannot write a new
allocation. A bounded receipt history preserves completed component hashes.

There is no cross-peer cancellation handshake in this first mock. If D cancels
while P is still sending, D rejects subsequent frames and P fails closed,
requiring its engine to be rebuilt. D's destination remains protected from
late writes. Completion-time cleanup does not trigger this failure path.

An active transmission failure, discontinuous component, layout mismatch or
timeout is fatal for that worker. Polling raises an error requiring engine
rebuild; the implementation does not continue with incomplete KV or rely on
upstream HMA recompute. A stale-generation packet rejected before touching an
active request does not poison the new allocation.
