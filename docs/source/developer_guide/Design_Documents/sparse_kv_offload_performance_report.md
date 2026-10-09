# Sparse KV Offload Performance Evaluation

This report records the full-model evaluation used to select demand-loaded
Sparse KV Offload as the stable implementation. It also preserves the results
of the experimental IndexShare follower prefetch implementation for later
optimization.

## Test Configuration

| Item | Value |
|---|---|
| Model | `/data/model/GLM-5.2-w4a8c8` |
| Hardware | 16 Ascend A3 devices |
| Parallelism | TP1, DP16, EP16 |
| Request batch size | Requests per DP rank/card |
| Context | Saved real 64K KV; 65,536 prompt tokens verified per request |
| Main and indexer KV | Packed C8 |
| Speculative decoding | MTP3; draft model in eager mode |
| Main model graph | `FULL_DECODE_ONLY` |
| Output | 512 tokens with EOS ignored |
| Stable TPOT window | Output tokens 64 through 448 |
| Offload capacity | 12 requests/card |
| Host KV | MemFabric SDMA through `SfaRemoteD2HConnector` |

The saved KV restore completes before request timing begins. Every request has
independently allocated KV blocks. The client verifies the 65,536-token prompt,
the requested completion length, and the streamed token count.

The offload service uses these relevant options:

```text
--max-model-len 67584
--max-num-seqs 12
--max-num-batched-tokens 48
--gpu-memory-utilization 0.96
--kv-cache-dtype int8
--attention-config '{"indexer_kv_dtype": "int8"}'
--speculative-config '{"num_speculative_tokens": 3,
  "method": "deepseek_mtp", "enforce_eager": true}'
--additional-config '{"enable_fused_mc2": 0,
  "sparse_kv_offload_config": {"enabled": true,
  "lookup_backend": "turbo_lookup", "async_maintain": true,
  "keep_device_kv_cache": false, "dram_size_per_dp_GB": 48,
  "topk_buffer_size": 4096}}'
--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY",
  "cudagraph_capture_sizes": [4, 8, 12, 24, 36, 48]}'
```

For each batch size, one warmup round is excluded and the reported TPOT and
TPS are the mean of three measured rounds. Exact graph buckets contain
`4 * BS` input tokens for MTP3. The model service is started once per route,
and model weight file pages remain in the OS page cache between rounds.

One DP0 profile is retained at the maximum successful batch size for each
route. Profiling covers at least ten complete 78-layer model iterations.

## End-to-End Results

TPS is the aggregate output throughput across 16 DP ranks. HBM supports at
most BS3 with this 64K allocation; BS4 fails KV memory allocation.

| BS/card | Full HBM TPOT (ms/token) | Offload TPOT, no prefetch | Offload TPOT, prefetch | Prefetch delta | Full HBM TPS | No-prefetch TPS | Prefetch TPS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 19.085 | 19.742 | 19.331 | -2.08% | 1676.8 | 1621.1 | 1655.6 |
| 3 | 19.516 | 21.002 | 20.567 | -2.07% | 2460.4 | 2285.6 | 2334.7 |
| 6 | unavailable | 24.502 | 25.006 | +2.06% | unavailable | 3928.9 | 3847.3 |
| 9 | unavailable | 27.647 | 30.106 | +8.90% | unavailable | 5242.7 | 4807.1 |
| 12 | unavailable | 30.569 | 31.656 | +3.56% | unavailable | 6328.8 | 6161.6 |

At BS2, demand-loaded offload is 0.657 ms/token, or 3.44%, slower than full
HBM. At BS3, the difference is 1.486 ms/token, or 7.61%. Offload increases
capacity from three to twelve requests per card in the tested configuration.

Prefetch improves BS2 and BS3 by about 2%, then loses performance as batch
size increases. The BS12 prefetch rounds are 34.080, 26.864, and
34.025 ms/token, so the 31.656 ms/token mean has high variance.

### MTP acceptance and output checks

| BS/card | No-prefetch acceptance | Prefetch acceptance | No-prefetch tokens/step | Prefetch tokens/step |
|---:|---:|---:|---:|---:|
| 2 | 81.111% | 81.111% | 3.433333 | 3.433333 |
| 3 | 81.111% | 81.111% | 3.433333 | 3.433333 |
| 6 | 77.359% | 77.359% | 3.320775 | 3.320775 |
| 9 | 79.057% | 79.057% | 3.371720 | 3.371720 |
| 12 | 81.330% | 81.330% | 3.439911 | 3.439911 |

For each offload batch size, all three measured rounds complete 512 output
tokens and reach the requested local batch size on all DP ranks. No-prefetch
and prefetch produce identical per-DP output multisets for all 48 DP-round
comparisons at each batch size. Full HBM and both offload routes also match at
BS2 and BS3. These checks establish repeatability for this input; they are not
a general model accuracy certification.

## 128K Offload Scaling

A separate 128K run measures offload capacity and TPOT at BS1, BS2, BS3,
BS4, BS8, and BS12 per card. It uses the same model, 16 A3 devices,
TP1/DP16/EP16, packed C8 KV, MTP3, and `turbo_lookup` path as the 64K run.
The 128K-specific service options are:

```text
--max-model-len 135000
--max-num-seqs 12
--max-num-batched-tokens 48
--gpu-memory-utilization 0.96
--kv-cache-dtype int8
--attention-config '{"indexer_kv_dtype": "int8"}'
--additional-config '{"enable_fused_mc2": 0,
  "sparse_kv_offload_config": {"enabled": true,
  "lookup_backend": "turbo_lookup", "async_maintain": true,
  "keep_device_kv_cache": false, "dram_size_per_dp_GB": 16,
  "topk_buffer_size": 4096}}'
--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY",
  "cudagraph_capture_sizes": [1, 2, 3, 4, 8, 12, 16, 32, 48]}'
```

Each request has 131,072 prompt tokens and generates 512 tokens with EOS
ignored. The restore sequence first loads the shared variant-0 prefix on all
16 DP ranks, then loads each request's variant tail. Every batch size uses the
same fixed request distribution: variants 8 and 9 are each 12.5%, and variants
10 and 11 are each 37.5%. This keeps the MTP acceptance workload close to 80%
without selecting a different prompt mix for each batch size.

The 128K TPOT is the vLLM server-side
`request_time_per_output_token_seconds` metric. This avoids a client-side
measurement artifact at BS12, where the HTTP frontend can deliver many output
token IDs in one SSE event. The server TPOT differs from decode time divided by
generated tokens by less than 0.1 ms/token in every measured round. Aggregate
TPS is the total completion throughput across all 16 DP ranks. Per-card TPS is
aggregate TPS divided by 16.

One warmup round is excluded at each batch size. The following values are the
three measured rounds and their mean:

| BS/card | TPOT rounds (ms/token) | Mean TPOT (ms/token) | Aggregate TPS | Per-card TPS | MTP acceptance |
|---:|---|---:|---:|---:|---:|
| 1 | 21.581 / 21.409 / 21.330 | 21.440 | 581.3 | 36.3 | 81.859% |
| 2 | 23.198 / 22.796 / 23.352 | 23.115 | 1033.3 | 64.6 | 79.902% |
| 3 | 24.844 / 24.299 / 24.652 | 24.598 | 1406.3 | 87.9 | 79.992% |
| 4 | 25.155 / 25.607 / 26.062 | 25.608 | 1658.0 | 103.6 | 78.937% |
| 8 | 33.396 / 34.294 / 34.321 | 34.003 | 2483.2 | 155.2 | 79.025% |
| 12 | 40.545 / 39.910 / 40.130 | 40.195 | 3035.4 | 189.7 | 82.778% |

All 18 measured rounds complete 512 output tokens per request, and all 16 DP
ranks reach the requested local batch size. Mean MTP acceptance across the six
batch sizes is 80.58%. The largest within-batch TPOT range is 0.925 ms/token.
Full HBM is not measured at 128K because this configuration is intended to
validate the offload capacity curve.

## Operator Breakdown

The HBM profile is BS3 with Graph12. Both offload profiles are BS12 with
Graph48. The tables therefore show each route's dominant operators and cannot
attribute same-BS overhead directly.

`ms/token` is the operator kernel sum per iteration divided by the measured
accepted tokens per model step: 3.433333 for HBM BS3 and 3.439911 for offload
BS12. Profile-cycle share is the operator kernel sum divided by the mean
profile cycle. Kernels execute on multiple streams and overlap, so rows and
shares must not be added to derive TPOT.

### Full HBM BS3 top 10

Mean profile cycle: 69.774 ms.

| Rank | Operator | ms/iteration | ms/token estimate | Profile-cycle share |
|---:|---|---:|---:|---:|
| 1 | `QuantBatchMatmulV3` | 11.688 | 3.404 | 16.75% |
| 2 | `KvQuantSparseFlashAttention` | 8.230 | 2.397 | 11.79% |
| 3 | `MatMulV2` | 7.110 | 2.071 | 10.19% |
| 4 | `MoeDistributeCombineV2` | 6.497 | 1.892 | 9.31% |
| 5 | `GroupedMatmulSwigluQuantV2` | 6.295 | 1.834 | 9.02% |
| 6 | `MlaPrologV3` | 6.098 | 1.776 | 8.74% |
| 7 | `MoeDistributeDispatchV2` | 4.153 | 1.210 | 5.95% |
| 8 | `GroupedMatmul` | 3.978 | 1.159 | 5.70% |
| 9 | `batch_matmul_transpose_0` | 1.834 | 0.534 | 2.63% |
| 10 | `LightningIndexerQuant` | 1.375 | 0.400 | 1.97% |

### Demand-loaded offload BS12 top 10

Mean profile cycle: 122.763 ms.

| Rank | Operator | ms/iteration | ms/token estimate | Profile-cycle share |
|---:|---|---:|---:|---:|
| 1 | `MoeDistributeCombineV2` | 21.261 | 6.181 | 17.32% |
| 2 | `KvQuantSparseFlashAttention` | 20.493 | 5.957 | 16.69% |
| 3 | `DsaMaintain` | 18.990 | 5.521 | 15.47% |
| 4 | `QuantBatchMatmulV3` | 11.806 | 3.432 | 9.62% |
| 5 | `MoeDistributeDispatchV2` | 10.609 | 3.084 | 8.64% |
| 6 | `MlaPrologV3` | 8.926 | 2.595 | 7.27% |
| 7 | `GroupedMatmulSwigluQuantV2` | 8.667 | 2.520 | 7.06% |
| 8 | `MatMulV2` | 7.627 | 2.217 | 6.21% |
| 9 | `GroupedMatmul` | 5.710 | 1.660 | 4.65% |
| 10 | `LightningIndexerQuant` | 3.165 | 0.920 | 2.58% |

### Prefetch offload BS12 top 10

Mean profile cycle: 134.864 ms.

| Rank | Operator | ms/iteration | ms/token estimate | Profile-cycle share |
|---:|---|---:|---:|---:|
| 1 | `_gather_followers` | 28.505 | 8.287 | 21.14% |
| 2 | `MoeDistributeCombineV2` | 25.586 | 7.438 | 18.97% |
| 3 | `DsaMaintain` | 18.213 | 5.295 | 13.50% |
| 4 | `KvQuantSparseFlashAttention` | 17.794 | 5.173 | 13.19% |
| 5 | `GroupedMatmulSwigluQuantV2` | 14.673 | 4.266 | 10.88% |
| 6 | `QuantBatchMatmulV3` | 11.960 | 3.477 | 8.87% |
| 7 | `MlaPrologV3` | 9.975 | 2.900 | 7.40% |
| 8 | `MoeDistributeDispatchV2` | 9.502 | 2.762 | 7.05% |
| 9 | `GroupedMatmul` | 9.020 | 2.622 | 6.69% |
| 10 | `MatMulV2` | 7.656 | 2.226 | 5.68% |

### Prefetch timeline analysis

The three follower Gather kernels total 28.505 ms per iteration. About 99.2%
of this execution overlaps main-stream work, and every Gather completes before
its follower SFA, with a minimum observed margin of 353.5 microseconds. The
trace does not show an exposed Gather completion wait.

The primary cost is resource contention while Gather overlaps main-stream
compute and communication:

- `GroupedMatmulSwigluQuantV2`: 8.667 to 14.673 ms/iteration.
- `GroupedMatmul`: 5.710 to 9.020 ms/iteration.
- `MoeDistributeCombineV2`: 21.261 to 25.586 ms/iteration.
- `MlaPrologV3`: 8.926 to 9.975 ms/iteration.

`DsaMaintain` totals about 18 to 19 ms per iteration on its auxiliary stream,
but finishes before the last main-graph work in the inspected iterations. Its
kernel sum therefore does not represent an equivalent serial TPOT cost.

## Reduced-Model Gather Tuning

Gather resource tuning used a 6+1 layer model, BS32, MTP3, real 64K C8 KV,
TP1/DP1/EP1. The 12-program configuration was retained for the prefetch
prototype.

| Configuration | Unprofiled TPOT (ms/token) | Profile step (ms) |
|---|---:|---:|
| Original R25 | unavailable | 34.341 |
| 24 programs | 29.404 / 29.427 | 30.800 |
| 12 programs | 29.310 / 29.308 | 30.766 |
| 8 programs | 29.374 / 29.393 | 30.694 |

A one-follower look-ahead window measures 29.316 and 29.301 ms/token, which is
equivalent to submitting all three follower transfers with 12 programs. It was
not retained.

## Artifacts

- Matrix report: `/tmp/dsa-exact-matrix-results-20261006/exact-matrix-comparison.md`
- Profile analysis: `/tmp/dsa-exact-matrix-results-20261006/profiling-optimization-analysis.md`
- Overlap detail: `/tmp/dsa-exact-matrix-results-20261006/profiling-overlap-detail.json`
- HBM BS3 profile: `/tmp/dsa-dp16-bs-matrix-20261006/hbm-cap-bs3/bs3-profile/profile/dp0_3150159_20261006040029995_ascend_pt/ASCEND_PROFILER_OUTPUT`
- No-prefetch BS12 profile: `/tmp/dsa-dp16-bs-matrix-20261006/turbo-no-prefetch-exact/bs12-profile/profile/dp0_3399309_20261006124406407_ascend_pt/ASCEND_PROFILER_OUTPUT`
- Prefetch BS12 profile: `/tmp/dsa-dp16-bs-matrix-20261006/turbo-prefetch-exact/bs12-profile/profile/dp0_3413054_20261006131915608_ascend_pt/ASCEND_PROFILER_OUTPUT`
- Reduced-model profiles: `/tmp/dsa-r25-reduced-profile`,
  `/tmp/dsa-gather24-reduced-profile`, `/tmp/dsa-gather12-reduced-profile`,
  and `/tmp/dsa-gather8-reduced-profile`.
- 128K formal summary:
  `/tmp/dsa-128k-weighted-v8-v11-formal-summary.json`.

## Selection and Validation Status

Demand-loaded offload is the stable branch implementation because it scales
more consistently at BS6 through BS12 and has less scheduling and stream state.
The prefetch prototype is preserved in branch
`dsa-offload-prefetch-backup-20261007`, commit `c85b03d16`.

The final demand-loaded source passed the following checks:

- 163 focused sparse-offload Python tests.
- A3 package build for Lookup, fused Lookup/Update, Maintain, quantized offload
  SFA, and BF16 fused overlap SFA.
- Direct compilation of the changed Torch Meta translation unit.
- Ruff, clang-format, codespell, typos, markdownlint, and repository-specific
  Python and symbolic-Meta checks.

The reported end-to-end measurements were collected immediately before the
final prefetch cleanup with prefetch disabled. The cleanup removes the unused
prefetch branch and leaves the measured demand-loaded routing unchanged.
