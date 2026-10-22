# GLM-5.2 C8 sparse offload: reproducible 64K decode

This benchmark restores saved real KV into independent request blocks and measures
decode without running prefill. It uses the full `/data/model/GLM-5.2-w4a8c8`
checkpoint: 78 main layers, TP1/DP16/EP16 on 16 A3 devices, C8 main KV and indexer KV,
MTP3, main-model FULL Graph, and eager draft execution. The Lookup backend is
`turbo_lookup`; Maintain is asynchronous and follower prefetch is disabled.
CPU Lookup and shared-pool experiments are outside this benchmark.

## Prerequisites and external data

- All 16 devices must be available. Run inside the configured inference container.
- Install matching CANN operator packages and the Torch extension built from the
  framework source being measured. An old Lookup tiling package is incompatible
  with the compact plan ABI.
- The validated environment uses vLLM commit
  `84030bbe3d74d99bad477a3d2e37a973ccd8865c`, PyTorch `2.10.0+cpu`,
  torch-npu `2.10.0.post4`, and Transformers `5.14.1`.
- MemFabric, its Python dependencies, `numactl`, and sufficient Host memory for
  sixteen 48 GiB offload pools are required. Keep the configured runtime paths in
  `PYTHONPATH`. Build and dependency installation are separate from this script.
- Provide an input directory containing `request.json` (chat request),
  `tokenize.json` (`tokens`, exactly 65,536 IDs), and `capture_summary.json`.
  The capture summary must contain `status= captured_rank_consistency_passed`,
  `request_sha256`, and `snapshot` (used if `--snapshot` is omitted).
- Provide the matching TP1, rank-0 snapshot: `manifest.json` and 79 layer payloads
  saved by the real-KV capture workflow. Each manifest layer records `layer`,
  `file`, `file_sha256`, and `components`. Component entries include
  `external_block_size`, `scale`, `shape`, and `dtype`; the manifest also records
  `prompt_tokens=65536` and `tp_rank=0`. Payloads are Torch tensor dictionaries.

Weights, KV snapshots, prompts, responses, and raw profiling data stay outside Git.
The current machine stores these inputs under `/data/wangpeng/KVData/glm52-64k`.
The original main KV is converted to packed C8 on restore when necessary. Each
payload hash is checked, and the first restored request on every rank is read back
and compared byte for byte. Weight file caches are preserved. All DP ranks finish restoring the selected local
BS before any rank releases its requests for decode; this gate is polled during
restore and does not add a collective to the decode loop.
Requests share prompt content but have separate KV
blocks; prefix caching is disabled.

## Run

From the repository root, in an initialized inference environment:

```bash
python3 benchmarks/sparse_kv_offload/run_decode.py \
  --model /data/model/GLM-5.2-w4a8c8 \
  --input /path/to/input \
  --snapshot /path/to/rank0 \
  --output /path/to/new-result-directory \
  --local-bs 10
```

`--output` must not already exist. `--env` sources an external runtime shell
fragment before starting the service; `--binding-dir` selects a matching Torch
extension directory when it is not installed in the package. `--prepare-only`
validates inputs and writes the launch command without starting the model.
`--memory-utilization` defaults to 0.95; `--num-gpu-blocks` overrides the default
`max(529, 517 × local_bs + 8)`. Graph captures `4 × local_bs` input tokens for MTP3.
`--profile-ranks 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15` captures all ranks;
`--no-profile` skips the separate profiling round. `--kv-port` selects the connector
port. `--opp` prepends matching custom operator vendor package paths (colon separated)
to the CANN operator and library search paths.
Other BS values can be selected with `--local-bs`; their capacity and performance
must be measured separately. Reduced checkpoints are rejected by this replay.

Known working paths in `dsa-offload-develop` on the current machine:

```bash
python3 benchmarks/sparse_kv_offload/run_decode.py \
  --model /data/model/GLM-5.2-w4a8c8 \
  --input /data/wangpeng/KVData/glm52-64k/reproduce/input \
  --snapshot /data/wangpeng/KVData/glm52-64k/rank0 \
  --env /data/wangpeng/KVData/glm52-64k/reproduce/runtime-env.sh \
  --binding-dir /tmp/dsa-compact-full-binding \
  --output /data/wangpeng/KVData/glm52-64k/results/bs10-replay \
  --local-bs 10
```

These environment and binary paths are local build artifacts. On another machine,
replace them with packages built from the measured source. The controller records
Git HEAD, tracked source changes, script hashes, environment-fragment hash, binding
hashes, and the exact CLI. It stops only the process group it starts.

## Measurement and output

One warmup round verifies DP0's actual BS and Graph bucket. Three timing rounds
then submit `16 × local_bs` requests, routed explicitly to DP ranks, each with 512
output tokens and EOS ignored. Running-request metrics must confirm the selected
BS on all ranks. Restoration and startup are outside the measurement window.

TPOT uses streamed token-ID counts: elapsed time divided by the number of tokens
between the first and last SSE events whose cumulative output is within 80–464.
An accepted MTP step can return multiple tokens in one event. Samples are also clipped to the common full-batch SSE lifetime across all requests;
a round fails if less than half the stable token window remains. Round TPOT is the
mean over requests; reported TPOT is the mean of three rounds. Aggregate TPS is
the sum of per-request stable rates, averaged over those rounds. MTP acceptance
and tokens per step use whole-round draft/accepted counter deltas, rather than
only the stable token window.

A separate profiling round (DP0 by default) collects 12 eligible iterations, yielding at least
10 complete rejection-to-rejection MTP steps. Warmup and profiling are excluded
from reported TPOT/TPS. Output includes:

- `summary.json`, exact launch/config, source and binary provenance;
- per-request raw SSE, token chunks, stream audits, and timing results;
- restore readback and C8 checks, actual BS metrics, and Graph audit;
- `repeatability.json`: per-DP token-sequence multisets across three rounds;
- parsed `kernel_details.csv`, `profile-analysis.json`, `profiling_analysis.md`,
  and `model_architecture_report_bs*.md`.

Kernel sums overlap across streams and cannot be added to obtain TPOT. Maintain
uncovered time alone does not prove a dependency stall. Layer windows describe
main-model attention-aligned proxies, not draft layers or precise Python calls.
The trace does not separately expose Host transfer inside SFA. This is an offload
benchmark; it does not establish a full-HBM comparison or model accuracy.

## Validated full-model result

The 2026-10-09 BS10 run used the same configuration and source as implementation
commit `8cc587898`, with the original replay scripts before this packaging:

| Metric | Result |
| --- | --- |
| Three TPOT rounds (ms/token) | 27.540785, 27.383630, 27.153690 |
| Mean TPOT (ms/token) | 27.359368 |
| Aggregate TPS (tokens/s, 16 cards) | 5873.5976 |
| MTP acceptance | 80.216622% |
| Tokens per step per request | 3.406499 |
| Local / global BS | 10 / 160 |
| FULL Graph bucket | 40 tokens |

All 16 ranks passed first-request KV readback; the three per-DP output multisets
matched. Raw evidence is in
`/data/wangpeng/KVData/glm52-64k/results/bs10-full-20261009-r2`.
This historical run used the previous 64–448 timing window. The current replay
uses 80–464 and a common full-batch interval, so its timings should be compared
only with runs using the same measurement protocol. The packaged scripts are
checked against saved SSE timings and profiling data; these checks are separate from a new full-model run.

## Script checks

```bash
python3 -m pytest -q tests/ut/tools/test_sparse_kv_offload_benchmark.py
```

The unit tests use synthetic inputs and mocked worker modules. They cover CLI
geometry, input failures, generated paths and shell quoting, C8 worker control
loading, streamed MTP timing, strict SSE failures, and overlapping time intervals.
They do not start an inference service or allocate NPU memory.

## Current BS3 block-writeback reproduction

Use the repository entry point with the matching extension and operator package:

```bash
python3 benchmarks/sparse_kv_offload/run_decode.py \
  --model /data/model/GLM-5.2-w4a8c8 \
  --input /data/wangpeng/KVData/glm52-64k/input \
  --snapshot /data/wangpeng/KVData/glm52-64k/rank0 \
  --env /path/to/runtime-env.sh \
  --binding-dir /path/to/matching-torch-extension \
  --opp /path/to/matching-operator/packages/vendors/vendor-name \
  --output /path/to/new-bs3-result \
  --local-bs 3 --memory-utilization 0.96 --num-gpu-blocks 1559 \
  --port 8897 --kv-port 44040 \
  --profile-ranks 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
```

Both prefetch options are disabled unless explicitly selected. Main Graph captures
12 input tokens; draft execution remains eager. The measured implementation must
include the complete-block tail layout in Lookup and the framework, with matching
binaries. Operator installation is separate from replay.

The 2026-10-22 full-model run of this code used the same launch and 80–464/full-batch
protocol through the external experiment controller:

| Metric | Offload result |
| --- | --- |
| Three TPOT rounds (ms/token) | 21.232199, 21.578994, 21.502003 |
| Mean TPOT (ms/token) | 21.437732 |
| Aggregate TPS (tokens/s, 16 cards) | 2239.4420 |
| MTP acceptance | 81.111111% |
| Tokens per step per request | 3.433333 |
| Local / global BS | 3 / 48 |
| FULL Graph bucket | 12 tokens |

Warmup and profiling are excluded from these values. Raw KV and trace files are
external artifacts; these numbers do not claim that tail bookkeeping fusion alone
improves TPOT. The standalone packaged entry point is checked separately from the
external controller. Repeat runs are expected to vary.
