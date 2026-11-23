# Fused Gather over a remote URMA pool

Branch `dsa-offload-develop-kvio-ubc-fuse` starts at the local DRAM branch
`3af8c14f7`. It does not import the old UBC model/runtime adapter chain.

The mapped ACLNN `dsa_kv_gather` and native URMA kernel instantiate the same
`dsa_kv_gather_impl.h`. Miss compaction, page-table lookup and destination slots
remain inside Gather. URMA generates WQEs directly into bounded per-AIV SQ
windows and drains each published window before publishing its ready routes.
There are no intermediate GM descriptor arrays or separate device miss planner
in this path. Zero misses issue no WQEs. A second stream-ordered kernel joins
per-AIV status, latches failures, and invalidates the whole ready plan on failure.
No cross-AIV spin barrier is used. READs exceeding 256 MiB are split; queues
retain their sequence/owner generation across calls and Graph replays.

The deployed A5 and Host endpoints reported a 256 MiB one-sided READ limit.
Packed 656-byte rows now use one READ WQE. Rebuild the native kernel after
this change and rerun the hardware validation below. Earlier hardware results
used 576-byte chunks. Revalidate endpoint capabilities on other platforms.

The RA/HCCP registration, queue ownership, endpoint parsing and standalone
GET/PUT support are selectively reused from `65ba1fa7e:csrc/kvio_urma`. They do
not use NIDS handles or HCOMM endpoint handshakes. The old logical Gather entry
is retained for standalone transport consumers; the new fused entry does not
call it. `UrmaGatherPool` owns persistent regions, fixed queues, stream events,
and a constant-size workspace. The Torch extension retains their storage.

## Build and call

Build against the deployed CANN, PyTorch and torch_npu versions:

```bash
bash csrc/kvio_urma/build.sh "$ASCEND_HOME_PATH" /private/run/native
SOC_VERSION=ascend950dt_9582 MAX_JOBS=2 python setup.py build_ext \
  --build-lib /private/run/python --build-temp /private/run/build
```

Use the freshly built `vllm_ascend_C` with this source tree. Verify
`torch.ops._C_ascend.dsa_kv_gather.urma` is registered before validation.
The legacy companion import now loads the main extension. It no longer
registers a second copy of the transport classes. Initialize once outside capture:

```python
from vllm_ascend.ops.urma_gather import RemotePlane, UrmaGatherPool

pool = UrmaGatherPool(
    [key, value], library=library, kernel=kernel, endpoint=endpoint,
    device_name=device_name, remote_bytes=remote_bytes, aivs=8, window=16,
)
remote_key = RemotePlane(key_offset, remote_pages)
remote_value = RemotePlane(value_offset, remote_pages)
pool(query, membership, prefix, table, key, value,
     remote_key, remote_value, ready, page_size, control, cores)
```

For packed KV, register only `key`, pass the existing empty NPU value tensor,
and use `remote_value=None`. Remote planes are explicit byte offsets/page counts,
not Host pointers or shape-based backend detection. `cores` must be positive;
queue count is fixed by `aivs` at initialization. Region views must exactly
match the registered logical regions. Mapped Host callers keep using the
existing `torch.ops._C_ascend.dsa_kv_gather` interface.

Warm up on the capture stream, capture the same call with `torch.npu.graph`,
then use `pool.replay(graph)` for event-ordered queue/workspace ownership.
Call `pool.check()` at a host boundary. Reset/retire all captured graphs before
`pool.close()`. Keep the pool, endpoint exporter and registrations alive for all
submitted work. A timeout does not cancel NIC DMA: a failed pool must remain
quarantined pending a documented provider recovery procedure.

## Reproduce operator validation

Use a **new dedicated** 32 MiB exporter; this test overwrites its entire pool.
Never use a model's live endpoint. Exporter source is `host_server.c` here and
comes from the previously validated node05 experiment.

```bash
gcc -O2 -Wall -Wextra -Werror -I/usr/include/ub/umdk/urma \
  benchmarks/ubc_fuse/host_server.c -lurma -o /private/run/host_server
/private/run/host_server HOST_UDMA HOST_IP PORT /private/run/endpoint.yaml 33554432
python benchmarks/ubc_fuse/validate.py \
  --server HOST_IP --port PORT --endpoint /private/run/endpoint.yaml \
  --library /private/run/native/libkvio_urma.so \
  --kernel /private/run/native/kernel.o --urma-device NPU_UDMA \
  --output /private/run/validation.json
```

The exporter exits after QUIT or client disconnect. Restart it and use a fresh
endpoint before a new run. Host and NPU UDMA names are different namespaces:
node05 physical card 7 used NPU `udmac0d0e2`, Host `udmac0d1e2`.

The test uploads patterned KV through real native PUT, then compares fused
Gather to a CPU byte oracle, including untouched local allocations, ready
routes and CRC of the complete remote pool. Cases cover 655/656B packed KV,
576/64B and 1024/128B planes, 1/3 query rows, scattered pages, 0/1/17/255/2048
misses, Eager, dynamic Graph replay and 40 consecutive replays crossing SQ/CQ
ring boundaries. Pre-existing sticky-error injection checks no new DMA and
whole-plan invalidation. It does not inject link failure or outstanding DMA.

These are operator and lifecycle-contract tests. They do not establish complete
model Decode correctness or model performance.

## Colocated model integration

Set `transfer_backend="urma_fused"`, `attention_backend="gather_sfa"`,
`lookup_backend="turbo_lookup"` and `keep_device_kv_cache=true` in
`sparse_kv_offload_config`. Supply `urma_config` with `library`, `kernel`,
`endpoint`, and an explicit physical-device-to-UDMA `device_names` mapping.
The mapped MemFabric backend remains the default.

`UrmaModelStorage` shares one remote arena across TP ranks. DP replicas use
disjoint byte arenas; `urma_config.remote_base_offset` can explicitly select
an instance-private base. Each rank registers its hot buffers once. Only rank 0
registers Prefill source caches and issues main-KV PUT. All ranks validate the
shared layout at startup. An ordered TP error agreement at the sampler boundary follows owner PUT
completion before dependent Decode reads. Prefill submits asynchronously so
MTP and shared-expert event producers can finish enqueueing. Real colocated Prefill
uploads paged cache rows through native PUT; Decode loads partial historical
tails through native GET and writes accepted complete pages back through native
PUT. Historical Gather misses use the fused kernel directly. Empty V planes
are omitted for packed C8 KV, including FP8 byte layouts. Tail generations and
TP error agreement gate dirty-page retirement. Graph capture and replay retain
the pool's queue, workspace, and registration ownership.

`validate_model.py` uses a dedicated 32 MiB exporter and metadata-only Host
planes to verify native Prefill PUT, partial-tail GET, accepted-page PUT and
remote byte readback in Eager and Graph modes. Run it with the same library,
kernel, endpoint, server and port arguments as the operator validation, plus
`--output`. It does not run an LLM. The earlier model layout, offload, C8 and configuration suite recorded 334
passes. Those results precede the shared-arena and integrated-binding changes.

Complete 10-layer model Decode and matching HBM/MemFabric/URMA timing are still
being validated. The current comparison retains shared-expert multistream
execution, uses TP8, 65,536 input tokens, 128 output tokens, main-model Decode
Graph and three eager MTP draft steps. Both KV prefetch flags are false in this
comparison; overlap for those flags has not been validated with URMA Graphs.
PD snapshot ingress is not connected. Existing mapped DRAM prefetch options are
preserved.

The [TP16 integration design](TP16_DESIGN.zh.md) covers shared main-KV
ownership, P/D ingress, and the model-level acceptance criteria for this branch.

## Integrated binding validation status

The A5 main extension and native library/kernel build successfully with CANN
9.1.0, PyTorch 2.10.0 and torch_npu 2.10.0.post4. On node05, 203 CPU regressions,
78 dedicated-pool Gather hardware cases, and the Eager/Graph storage fixtures
pass. The node05 TP8 ten-main-layer HBM baseline with MTP3 and main-model
FULL_DECODE_ONLY Graph completes two 4096-input/128-output requests with
identical token IDs.

The corresponding URMA model reaches Graph readiness but stalls in MTP
Prefill. Worker stacks include a per-layer pool completion wait. Prefill
submission now defers its TP agreement and host completion check to the existing
sampler boundary. On node02 the adjustment passes all 203 affected CPU
regressions, 78 Gather hardware cases, both storage modes, and an eight-rank
shared-pool smoke test with two payload generations. Rank 0 alone writes;
all eight ranks read back identical bytes, including 83,968-byte READs.
The test uses auto-assigned HCCL NPU/Host socket ports to coexist with the
resident service. Full MTP/shared-expert model retesting remains pending;
node02 has insufficient free HBM for the ten-layer TP8 model.

The shared test tree is
`/mnt/sfs_turbo/kvio/experiments/ubc-fuse-integrated-20261118`.
Model logs, token IDs and rank audits are under `results/node05/`. Registration
audits show all eight TP ranks use the same 32,327,680-byte logical arena;
only rank 0 registers the eleven Prefill source planes. These results cover
TP8. TP16 model token parity remains pending.

The node02 six-main-layer no-MTP control subsequently completes two HBM
4096-input/128-output requests with identical token IDs and actual Graph replay.
The corresponding URMA request still times out after successful Graph capture.
With MTP3 enabled, both the URMA and HBM variants exhibit waits. The recorded
matrix and stacks are in `summary.md` and `results/node02-six*/` in the shared
experiment directory. These results do not establish model-level URMA parity.

### Six-layer Graph hang fixed on node04 and node05

The earlier six-layer URMA request timeout is resolved for TP8 without MTP.
The custom `OpCommand` handlers no longer retain temporary tensor argument
containers. Registered buffers remain owned by the persistent context; callbacks
retain that context and scalar launch arguments. This avoids releasing temporary
inputs on the host task-queue thread while the caller allocates device memory.

With `TASK_QUEUE_ENABLE=1`, both node04 and node05 complete two 4096-input,
128-output requests with actual Graph replay. Repeated token IDs and the node05
HBM baseline match exactly. The HBM reference used on node04 was generated on
node05. Disabling the task queue also succeeds with the old binary, but is only
a diagnostic workaround. `validate.py` now includes 64 submissions with temporary
inputs interleaved with device allocations per geometry.

Evidence is under `results/node{04,05}-six-hostqueue-fix/` in the shared test
root. Ten-layer model parity remains pending. See `summary.md`
for the reproduction matrix and the limits of this validation. See the later
TP16 results below for the subsequent MTP3 and two-node validation.

### Streaming HBM/URMA latency comparison

Run `measure_latency.py` against each already validated server with identical
model, TP, MTP, graph, KV capacity and request settings. It runs sequentially
at concurrency one, discards two warmup requests and records five samples:

```bash
python benchmarks/ubc_fuse/measure_latency.py \
  --url http://127.0.0.1:29663 --request /path/to/request.json \
  --output /path/to/performance.json
```

TTFT measures arrival of the first streamed token; TPOT is the interval from
first to last token divided by output length minus one, including grouped MTP
tokens. End-to-end latency includes request upload and Prefill. Decode token/s
and output token/s including Prefill are reported separately. JSON retains each
sample, token IDs and arrival events; server metrics are saved alongside it.
Model cold compilation and per-step diagnostic logging must be excluded from
both measured paths. This client does not measure physical WQEs or CQ wait time.

### TP16 and MTP3 validation at 64K

TP8 MTP3 at 4096/128 and TP16 with and without MTP3 at 65536/128 complete
Graph capture and actual replay. HBM and URMA token IDs match, including the
warmup and measured streaming requests. GLM draft execution remains Eager;
the target model uses FULL_DECODE_ONLY Graphs.

TP16 median results after two warmups and five samples:

| TP16 配置 | 后端 | TTFT 中位数 (s) | TPOT 中位数 (ms) | 端到端中位数 (s) | Decode token/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 无 MTP | HBM | 3.342 | 3.688 | 3.806 | 271.15 |
| 无 MTP | URMA | 4.140 | 5.631 | 4.863 | 177.59 |
| MTP3 | HBM | 7.294 | 19.318 | 9.744 | 51.77 |
| MTP3 | URMA | 7.817 | 26.410 | 11.184 | 37.86 |

The six-layer model has very low draft acceptance (9 of 3402 draft tokens
across nine requests per backend); these results do not predict MTP speedup
for the full model. Device KV remains allocated for Prefill. Per-step URMA
diagnostic wrappers are disabled during measurement. Cross-layer prefetch and
shared-expert overlap are disabled. See `summary.md` and the shared
`results/graph64k-comparison.json` for configuration, evidence and limitations.

### IndexShare prefetch with URMA Graphs

`prefetch_indexshare_kv=true` now binds a second persistent URMA queue/workspace
owner to the existing prefetch stream. Both owners share the remote arena and
hot payload tensors; the prefetch owner registers no PUT sources. Graph
capture/replay scopes retain both owners, and consumer event waits propagate
prefetch failures into the main sticky latch and TP writeback agreement.

TP16 MTP3 with 65536-input/128-output requests passes token parity against HBM
with prefetch both enabled and disabled. Same-version median TPOT is
25.660 ms off versus 25.131 ms on (2.06% lower); mean improvement is 0.97% and
sample ranges overlap. The default remains off. Profiling shows the three
MTP Eager Gather calls dominate remote-read time; IndexShare follower prefetch
only overlaps part of the main model's reads. See the latest `summary.md`
section for per-operator timing, the stable 14-step profiling window, CPU
barriers and limitations. Hidden-state prediction prefetch is still untested
and its W4A8/W8A8 coefficients do not support this W4A4 test model.
