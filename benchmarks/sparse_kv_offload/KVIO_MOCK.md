# KVIO mock backend

KVIO is an explicit alternative to the existing MemFabric sparse KV backend.
Omitting `transfer_backend` continues to select MemFabric. Its mapped Host
allocation, native Gather and prefetch paths remain available.

## Supported configuration

```json
{
  "sparse_kv_offload_config": {
    "enabled": true,
    "transfer_backend": "kvio",
    "kvio_mock": true,
    "lookup_backend": "turbo_lookup",
    "keep_device_kv_cache": false,
    "prefetch_indexshare_kv": false,
    "enable_prefetch_with_hidden_states": false
  }
}
```

Use TP1 and `--enforce-eager`. The initial implementation supports a decode
consumer restored from an offline snapshot. FULL Graph, prefetch, TP greater
than one and local prefill are rejected by configuration or runtime checks.
The benchmark also disables asynchronous scheduling. The snapshot connector is
a benchmark fixture; it does not implement online P/D.

## Execution and storage

The path is Lookup → private Gather plan → descriptor GET → Wait → resident SFA.
KVIO does not initialize MemFabric or pass CPU staging addresses to device
kernels. Each worker owns one contiguous device byte allocation as its mock
remote segment and stable MR IDs for its local cache planes. The planner creates
a dense descriptor prefix; GET reads the device `io_nums` and copies real bytes
from the segment to registered local cache slots. Failed or overflowing batches
are rejected before attention consumes the private plan.

The Gather positional interface and GET/Wait argument ordering follow the
provided interface document. This implementation uses Triton device kernels;
it does not invoke the unavailable new CANN Plan/GetPutBatch/SendWait binaries.
GET uses `0x46`. Descriptor PUT tests use `0x45` as a mock convention, pending
confirmation of the native runtime opcode. Wait marks completion of same-stream
device copies; it does not exercise URMA drain semantics.

Tail initialization and completed-page writeback reuse the existing tail
algorithm with views into the mock remote segment. MTP acceptance determines
when a full page can be committed. This is an equivalent mock PUT; the model
writeback path does not submit GetPutBatch PUT descriptors. Remote payload
readback and primitive descriptor PUT/GET tests validate these separately.

The mock remote segment consumes additional HBM, included in the memory budget.
CPU pools remain snapshot staging. Error checks and writeback counters synchronize
in eager mode, so timings from this mock do not measure KVIO transport performance.

## Validation

CPU correctness and compatibility:

```bash
python3 -m pytest -q \
  tests/ut/distributed/kv_transfer/sparse_kv_offload/ \
  tests/ut/attention/test_sfa_kv_offload.py \
  tests/ut/test_ascend_config.py \
  tests/ut/tools/test_sparse_kv_offload_benchmark.py \
  tests/ut/tools/test_compare_backend_outputs.py
```

On an available NPU with the matching native Lookup/SFA operators installed:

```bash
python3 -m pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_dsa_kvio_mock.py \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_dsa_kvio_mock_tail.py
```

The primitive Graph cases test dynamic descriptor counts independently. They do
not establish support for FULL Graph in the integrated KVIO backend.

Prepare the full-model acceptance launch without starting it:

```bash
python3 benchmarks/sparse_kv_offload/run_decode.py \
  --transfer-backend kvio --kvio-mock --enforce-eager \
  --local-bs 1 --no-profile \
  --model /path/to/GLM-5.2-w4a8c8 \
  --input /path/to/64k-input \
  --snapshot /path/to/snapshot/rank0 \
  --env /path/to/runtime-env.sh \
  --binding-dir /path/to/matching-torch-extension \
  --output /path/to/new-kvio-result \
  --port 8898 --kv-port 44050 --prepare-only
```

Remove `--prepare-only` when all sixteen cards are available: the full checkpoint
requires TP1/DP16/EP16. Acceptance requires snapshot readback, nonzero GET and
completed-page writeback counters in `kvio-mock-dp*.json`, three repeatable
512-token rounds, and comparison with the MemFabric Gather/resident-SFA token
trajectory. Repeatability alone does not establish baseline equivalence.
Do not use the fused SFA-Offload-Opt trajectory as the resident-path golden.

Compare completed runs with the strict output checker:

```bash
python3 benchmarks/sparse_kv_offload/compare_backend_outputs.py \
  /path/to/memfabric-resident-result /path/to/new-kvio-result \
  --output /path/to/backend-comparison.json
```

The checker requires three complete rounds, sixteen ranks and 512 tokens per
request. It reports the first differing token for each mismatching rank/round.
Successful KVIO runs also require an empty `memfabric_modules` list in every
worker audit, proving that the benchmark path did not load MemFabric.

Eager acceptance passed 15 single-NPU cases and three complete full-model
rounds, each with sixteen ranks producing 512 tokens. Every token matched a
fresh eager MemFabric Gather/resident-SFA baseline. Primitive Graph cases
passed separately; integrated FULL Graph and online P/D are not covered.
