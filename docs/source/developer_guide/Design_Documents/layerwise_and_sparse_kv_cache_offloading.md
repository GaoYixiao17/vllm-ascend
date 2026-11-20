# Layerwise and Sparse KV Cache Offloading Design

This document explains why Prefill and Decode use different KV cache offload
strategies, how the two strategies work, and how they preserve correctness when
used together.

For installation and configuration, see
[Layerwise and Sparse KV Cache Offloading Guide](../../user_guide/feature_guide/layerwise_and_sparse_kv_cache_offloading.md).

The design is based on
[RFC #48203](https://github.com/vllm-project/vllm/issues/48203).

## 1. Motivation

KV cache is a major NPU memory cost in long-sequence inference. Moving it to
host memory increases capacity, but Prefill and Decode cannot use the same
transfer strategy efficiently.

| Stage | Compute pattern | Offload strategy | NPU-resident data |
| :--- | :--- | :--- | :--- |
| Prefill | High computation per layer | Transfer complete layers and overlap transfer with computation | A few reusable layer buffers |
| Decode | Low computation per token | Keep full KV in host memory and load only selected entries | Indexer cache and per-layer hot top-k buffers |

Loading a complete layer during every Decode step would add transfer latency
that cannot be hidden by Decode computation. Sparse Decode Offload avoids that
cost by moving only the entries selected by sparse attention.

The following conceptual diagrams illustrate the difference. In Prefill, a
small number of complete-layer buffers are reused over time. In Decode, the
full main-KV history stays in host memory, while the full indexer cache and
sparse main-KV selections remain on the NPU. Device memory in the RFC figures
corresponds to NPU HBM in this implementation.

![Layerwise Prefill KV cache offload concept](../../assets/layerwise_kv_offload_concept.png)

*Layerwise Prefill Offload. Source: [RFC #48203](https://github.com/vllm-project/vllm/issues/48203).*

![Sparse Decode KV cache offload concept](../../assets/sparse_kv_offload_concept.png)

*Sparse Decode Offload. Source: [RFC #48203](https://github.com/vllm-project/vllm/issues/48203).*

## 2. System Overview

The production design targets disaggregated Prefill/Decode deployment. Hybrid
KV cache layouts are not currently supported. P/D colocation is limited to a
debug path and is not part of the supported production workflow.

The combined design has four storage regions:

- reusable layer buffers in Prefill NPU memory;
- the Memcache-backed Prefill host KV pool;
- the full main KV cache in Decode host memory; and
- the indexer cache and per-layer hot top-k buffers in Decode NPU memory.

```mermaid
flowchart LR
    PHost["Prefill host KV pool<br/>Memcache"]
    PNPU["Prefill NPU<br/>reusable layer buffers"]
    DHost["Decode host<br/>full main KV cache"]
    DNPU["Decode NPU<br/>indexer + per-layer hot top-k buffers"]

    PHost <-->|"Layerwise load / save"| PNPU
    PNPU -->|"Remote D2H pull<br/>main KV"| DHost
    PNPU -->|"Remote pull<br/>indexer / LIC8 scale"| DNPU
    DNPU -->|"New-token D2H"| DHost
    DHost -->|"Top-k miss H2D"| DNPU
```

`AscendStoreConnector` manages Layerwise Prefill Offload through Memcache.
`SfaRemoteD2HConnector` exposes Prefill NPU buffers and lets Decode pull main KV
into Decode-owned host memory and indexer data into rank-local NPU memory
through MemFabric. Optional LIC8 scale data follows the indexer destination.

The MemFabric data path is selected at launch through
`kv_connector_extra_config["memfabric_transfer_protocol"]` instead of hardware
detection: `sdma` (default) and `device_rdma` target A3 series nodes, while
`device_urma` targets 950PR&950DT Products nodes. Prefill and Decode must use the same
protocol.

### Transfer granularity

The data path uses different transfer granularities according to when the
required addresses become known:

| Path | Granularity | Purpose |
| :--- | :--- | :--- |
| Prefill NPU to Decode host | Layer/block ranges | Populate Decode's full main KV history |
| Prefill NPU to Decode NPU | Block ranges within indexer/scale tensors | Populate rank-local indexer and optional LIC8 scale data |
| Decode current KV to Decode host | Token rows (CPU) or complete blocks (NPU) | Append newly generated KV without a full NPU main cache |
| Decode host to Decode NPU | Top-k miss rows | Populate only missing entries in the per-layer hot buffer |

The Prefill transfers are known after each layer finishes and can be issued in
larger ranges. Decode miss addresses are known only after top-k selection and
residency lookup, so they use sparse token-row copies.

## 3. Layerwise Prefill Offload

### Buffer planning

Layerwise Prefill Offload maps many logical cache-bearing layers onto fewer
physical NPU buffers. Some layers can keep dedicated buffers; the remaining
compatible layers share a reusable buffer pool.

For a uniform cache layout:

```text
N = number of cache-bearing layers
I = number of independent layers
R = N - I
B = configured shared-buffer count

physical buffers = I + min(B, R)

main-KV NPU footprint ratio ~= physical buffers / N
```

The footprint ratio assumes a uniform cache layout with equal-size layer
buffers. It describes only main-KV storage and does not include the indexer or
other fixed NPU allocations.

Reusable layers are assigned to the shared buffers in round-robin order.
Layers with incompatible main KV specifications do not share a physical
buffer. MTP layers participate in the same planning. Optional indexer caches
follow their main buffer assignment and are allocated only where needed.

Before tensor descriptors are merged, the planner validates cache
specifications, tensor sizes, and optional indexer layouts. An incompatible
layout fails initialization instead of sharing incorrectly sized storage.

### Execution pipeline

For each layer:

1. load the cached prefix from Memcache when required;
2. wait until the target physical buffer is safe to overwrite;
3. run attention and update KV;
4. save the updated KV to host memory; and
5. prefetch a later layer while computation continues.

Multiple physical buffers let transfer and computation overlap. Prefill has
enough per-layer computation to hide much of the load and save latency, which
is why full-layer transfer is suitable for this stage.

### Reuse invariant

A physical buffer cannot be reused until every consumer of its previous
contents has finished. Its Memcache save must complete before reuse. In the
joint deployment, the Decode-side remote read must also complete.

The implementation tracks completion by physical storage slot rather than only
by logical layer name. This matters because several logical layers can refer to
the same NPU address.

## 4. Sparse Decode Offload

### Memory layout

Sparse Decode Offload keeps the full main KV cache in a pinned Decode host
pool. Decode NPU memory contains:

- the rank-local indexer cache used to select important tokens; and
- per-layer K/V hot buffers containing recently selected main-KV entries for
  active Decode rows.

Each Decode DP rank owns a separate main host pool. Within one DP rank, its TP
ranks share that pool, while every TP rank owns the indexer data required by its
local attention computation. Control-plane ports are assigned as
`kv_port + dp_rank * d_tp_size + tp_rank`, keeping DP and TP endpoints disjoint.

### Code ownership

The sparse offload package separates KV storage from DSA residency metadata:

- `sparse_kv_offload_manager.py` owns Host and NPU KV buffers, memory budgets,
  current-KV writes, and transfer resources. Its existing attention and metadata
  builder entry points delegate plan operations to `DsaPlanBackend`.
- `dsa_plan_backend.py` owns Lookup state, request-to-pool assignment,
  IndexShare plans, Prolog slot mappings, and Maintain dependencies for both
  `turbo_lookup` and `fused_lookup_update`. Cache references are passed explicitly;
  the backend does not allocate or own the manager's KV storage.
- `sfa_kv_offload.py` adapts the manager's six-tensor registration to the
  device-only attention inputs. The common SFA implementation composes main
  and indexer caches without importing the offload manager.
- `ops/triton/sparse_offload_plan.py` owns offload Prolog slot preparation,
  including its fused RoPE gather. Common RoPE exposes table and persistent
  output selection without depending on offload layouts.

Maintain completion and KV payload readiness are separate dependencies. Pool
reuse waits for outstanding dependencies before resetting its metadata. A
fused Lookup plan retains the group dependency until the last layer finishes
writing its payload; Graph replay preserves the captured stream ordering.

### KVIO transfer adapter

`utils/kvio_transfer_engine.py` provides the optional `KVIOTransferEngine` for
block-key PUT and sparse-token GET. Register contiguous paged cache planes
before capture, then finalize registration once. Packed C8 rows, including
scales, are transferred as bytes; separate K/V planes share one storage key
with distinct byte offsets.

The caller supplies stable storage IDs and valid descriptor bounds.
`submit_batch` accepts device-produced byte descriptors directly; the
`put_blocks` and `get_tokens` helpers construct descriptors from block and
slot indices. All submissions must use the same persistent NPU stream,
including eager warmup and Graph capture. Completion is ordered by
`npu_send_wait` before a task ID is incremented. Consumers on another stream
must join that stream before reading transferred KV.

The adapter lazily loads `rdma_kv_ops` at registration and requires its
`aiv_init`, `npu_get_put_batch`, and `npu_send_wait` capabilities. It does not
supply MemFabric shared Host addresses or select a new manager data path.
The current sparse manager continues to use MemFabric. Real KVIO transport
and manager integration require separate validation with the KVIO runtime.

### Decode step

For each CPU-backend Decode step:

1. Decode generates the new-token K/V without writing it to a full NPU paged
   main cache;
2. the new K/V rows are copied to their logical slots in the shared host pool;
3. the indexer selects logical top-k token positions;
4. the per-layer LRU residency table identifies hits, assigns physical hot
   buffer slots to misses, and selects eviction slots when necessary;
5. only miss rows are copied from host memory to the NPU;
6. logical top-k positions are remapped to physical hot-buffer slots; and
7. sparse attention consumes the resident K/V while residency metadata is
   retained for the next step.

With tensor parallelism, Decode-produced K/V is replicated. TP rank 0 allocates
the shared host pool and writes the new-token rows. All TP ranks access that
allocation through the broadcast global virtual addresses provided by the
MemFabric offload path.

The full history remains available in host memory, but transfer volume is
proportional to top-k misses rather than total sequence length. This makes
offload practical for the low-compute Decode stage.

### Complete-block writeback for NPU Decode

The NPU backends keep the existing MemFabric Host pool. `sfa_offload` continues
loading historical misses directly from Host while computing attention. It no
longer writes each current token back to Host.

Each request has two alternating tail pages and a separate padding sink outside
the Lookup-managed slots. Turbo retains `8192 + Q * 2048` Lookup slots, where
`Q = mtp + 1`; both layouts add three physical pages. KV generation writes the
tail page selected by the actual token position. Initial admission loads the
valid Host suffix after the connector's per-layer completion fence. A new page
without Host payload performs no Host read.

After sampling and draft generation, one device kernel commits full blocks
across all layers using the sampler's device-side acceptance result. This also
commits the last full page when a request ends without another Decode step.
A block must be both accepted and fully materialized in that layer. Draft KV has
its own materialization state; generating speculative KV does not confirm it. Tail
rotation touches only pages required by the current query span, so draft
lookahead followed by formal verification cannot reclaim an unnecessary page.

TP0 performs the Host stores. TP>1 joins one device collective per formal step
after those stores, before peers read Host in the next step. The first main
layer publishes a private device route in its existing tail admission kernel. Writeback uses that route, so input preparation can recycle
its request IDs and page tables without waiting for Host stores. Steady Decode
stays on device with no Host acceptance reads. Request admission and pool reuse
drain the previous owner before clearing tail state. The CPU backend, Lookup/Maintain slot budgets,
public RoPE operators, and existing IndexShare/prediction scheduling are retained.

## 5. Joint Prefill and Decode Design

### Connector composition

Prefill uses `MultiConnector` to compose the Remote D2H completion provider and
`AscendStoreConnector`. `AscendMultiConnector` invokes the completion provider
first regardless of their order in the connector configuration. For every
layer buffer:

- AscendStore saves the layer to the Prefill host KV pool; and
- Remote D2H publishes source metadata and waits for Decode acknowledgements.

The buffer-reuse gate opens only after both paths finish. This prevents Prefill
from overwriting a shared physical buffer while Decode is still reading it.

### Request flow

1. Decode allocates its main host destination and rank-local indexer
   destination.
2. Decode advertises its endpoint and parallel topology through the proxy
   metaserver.
3. Prefill computes the request layer by layer.
4. After each layer's KV write completes, Prefill starts the Memcache save and
   publishes Remote D2H readiness.
5. Decode pulls the layer into its destinations and acknowledges completion.
6. Prefill releases the physical buffer for reuse after all required
   completions arrive.
7. Decode schedules the request only after the full request reaches a terminal
   transfer state across all required ranks.

Physical-buffer completion and request completion are separate:

- physical-buffer completion protects Prefill memory reuse; and
- request completion controls when Decode may begin inference.

## 6. Unequal Tensor Parallelism

The supported joint topology is:

```text
p_tp_size >= d_tp_size
p_tp_size % d_tp_size == 0
ratio = p_tp_size // d_tp_size
```

For Prefill rank `p_rank`:

```text
d_rank = p_rank // ratio
group_member_idx = p_rank % ratio
```

The Prefill ranks mapped to one Decode rank form a contributor group.

- Main KV is replicated on Prefill, so only contributor member `0` transfers
  the main share owned by that Decode rank.
- Contributors transfer disjoint indexer ranges whose union forms the complete
  rank-local Decode indexer.
- A contributor with no blocks still acknowledges the layer so completion
  cannot deadlock.

## 7. Validation and Failure Handling

Before a Remote D2H read, Decode validates main tensor count and sizes, indexer
presence and sizes, optional LIC8 scale layout, and destination block ranges.
A mismatch fails the layer instead of leaving partially valid destination
data.

After Decode processes a readiness notification, it replies with `READ_DONE` or
`READ_FAILED`. A reported MemFabric read failure invalidates the Decode
destination and releases the Prefill-side waiter with an error, preventing
silent corruption. Prefill bounds its wait for each read acknowledgement with
`kv_connector_extra_config["pd_read_timeout_s"]` (default: 60 seconds; a finite,
positive number). A missing acknowledgement, a stopped send thread, or a
reported read failure makes the producer fail instead of permitting KV buffer
reuse with an uncertain remote read still outstanding.

This is a service failure, not an in-place request retry. Stop the affected
services, confirm their workers have exited, and restart with a fresh producer
session before retrying failed requests. Late acknowledgements cannot clear
the producer's recorded failure. Do not manually reopen the storage completion
gates to recover a failed session.

## 8. Current Boundaries

- Layerwise shared-buffer offload requires the Memcache backend and eager mode.
- Sparse Decode Offload requires Model Runner V1 and an SFA/MLA sparse-attention
  model. Main KV supports BF16 or packed INT8 on A3. Packed INT8 requires
  `--kv-cache-dtype int8`, `indexer_kv_dtype="int8"`, an NPU Lookup backend,
  `keep_device_kv_cache=false` on the Decode
  consumer. Prefill uses the regular C8 attention backend.
- The packed C8 layout stores INT8 latent KV, BF16 RoPE, and one FP32 scale
  per 128 latent elements in each row. For latent dimension 512 and RoPE
  dimension 64, both Host and hot caches use 656 bytes per token. Gather
  copies the complete packed row, including scales. Every IndexShare layer
  consumes its own misses inside quantized SFA. C8 does not
  invoke the BF16 fused-overlap kernel. `async_maintain=true` schedules metadata
  updates on an auxiliary stream and requires `lookup_backend="turbo_lookup"`.
  Both NPU Lookup backends publish the current logical token and local hot
  slot in the external plan. Complete-block writeback commits accepted,
  materialized tail pages before they become Host history. C8 copies the
  complete packed page, including scales; C16 copies both KV and RoPE planes.
  Producer and consumer must use the same packed layout.
- Hybrid KV cache layouts are not supported.
- Sparse Decode Offload supports DP and TP; CP and PP are not supported.
- Joint deployment requires Prefill TP to be greater than or equal to, and
  divisible by, Decode TP.
- MemFabric is the only supported Remote D2H transfer backend.
- Layerwise buffer reuse cannot currently be combined with
  `MooncakeLayerwiseConnector` because it does not provide a per-buffer transfer
  completion gate. Support is planned in a follow-up update.
- Connector-level data-read retry is not implemented.

## 9. Lookup Backend Migration Contract

The public `sparse_kv_offload_config.lookup_backend` selects `cpu`,
`turbo_lookup`, or `fused_lookup_update`, and defaults to `turbo_lookup`.
A5 manager initialization accepts both NPU Lookup backends. `turbo_lookup` uses the existing
A3 `dsa_lookup_prepare_plan` and `dsa_maintain` Torch ABI on both A3 and A5.
The A3 Lookup path uses its vector kernel; the `ascend950` build uses a SIMT
Lookup path after the shared input-preparation stage. Both paths produce the
same nine Lookup outputs and mutate the same state aliases. The 10K fused path
uses one Torch ABI and one manager plan on A3 and A5. A3 uses a vector kernel;
A5 uses a SIMT kernel. A5 end-to-end behavior still requires hardware validation.
Selection happens before allocating lookup state or hot KV. A request, layer
group, or Graph replay must never switch between the two NPU layouts in place.

### Current KV Host writeback

Both NPU Lookup plans keep their output shapes and disable per-token Host
writeback. Prolog or RMSNorm/RoPE writes the two HBM tail pages. After sampling
and draft generation, the complete-block writer copies accepted, materialized
pages to the existing Host pool. Packed C8 copies all 656 bytes per token,
including RoPE and scales; C16 copies its KV and RoPE planes separately.
Prefetch and Maintain do not own current Host writeback. CPU planning and Host
writeback remain unchanged.

### State and physical cache

Let `P` be the stable request-pool capacity, `Q = mtp + 1` with
`0 <= mtp <= 3`, `K = 2048`, and `B` the KV block size. All lookup-state
tensors contain contiguous `int32` values; `-1` denotes an empty index or
reverse-map entry.

| Backend | Index | Reverse map | Free slots | Free head | Persistent slots per request | Update owner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `turbo_lookup` | `[P, 131072]` | `[P, 8192 + Q*K]` | `[P, Q*K]` | `[P, Q*32]` | `8192 + Q*K` | Separate Maintain |
| `fused_lookup_update` | `[P, C]`, with `C >= max_model_len` | `[P, 10240]` | `[P, 2048]` | `[P, 16]` | `10240` | Fused Lookup/Update |

For MTP3, `turbo_lookup` has exactly 16384 persistent slots per request.
Its `Q` query rows share one index and each owns 2048 free slots. The 10K
fused layout shares a single 2048-slot replacement region across query rows.
Neither state nor hot KV from one backend may be passed to the other.

The persistent slot range starts at zero and ends before any transient tail,
padding, or fallback storage. The existing A3 `turbo_lookup` cache stride is
`ceil((8192 + Q*K + 2*Q) / B) * B`; at `Q=4, B=128` this is 16512 slots.
The older A5 flatten reference source used three additional blocks after
the persistent range, giving 16768 slots at `Q=4, B=128`. The unified SIMT
Lookup uses the A3 geometry above. A3's validated layout and manager
allocation remain unchanged during migration.
For the 10K fused layout, the replacement region starts at 8192 and the
physical row reserves three more blocks for two rotating tail blocks and a
fallback block. Its stride is `ceil(8192/B)*B + ceil(2048/B)*B + 3*B`, or
10624 slots when `B=128`. The fused output must use this physical layout.

### Common plan at the manager boundary

The manager passes the same raw TopK `[T, 2048]`, request IDs, lengths,
cumulative query lengths, block table, MTP width, cache stride, and invalidate
flag on both SoCs. Lookup prepares at most `P_step*Q` query rows inside the
same operator call; padding rows must be inactive and must not mutate request
state. Within an IndexShare group, the first layer computes TopK and the other three layers
reuse that TopK; each layer still has its own KV payload and hot-cache writes.

Every NPU backend adapter must supply the following immutable consumption
plan, using the selected layer's physical cache layout:

| Plan field | Meaning |
| :--- | :--- |
| Attention slots `[T, 2048]` | Final slot addresses for SFA, including hit, miss, dense, and tail cases; inactive entries use `-1`. |
| Miss route `[T, 2048]` | Valid miss mask and corresponding Host token positions and physical destination slots for Gather. Duplicate TopK positions must resolve to one valid payload per destination. |
| Current KV slots `[T]` | Physical destinations for newly produced KV; the same payload is written to the existing Host KV pool. |
| Row metadata | Pool row, active/dense mode, visible boundary, and block-table mapping needed by Gather and SFA. |
| State completion | Event or stream dependency that prevents state reuse until mutation completes and prior readers release reclaimed slots. |

The A3 `dsa_lookup_prepare_plan` already packages membership, resident
indices, block table, lengths, status, and prepared metadata for External
Plan SFA. The A5 SIMT implementation fills the same nine outputs in one
operator call, with identical shapes and packed offsets. The imported A5
flatten Lookup, which returns only three outputs from expanded rows, is an
implementation reference rather than a second manager ABI. The A5 fused
10K kernel remains a separate backend. The original A3 fused reference
returned raw slots; the imported A3 kernel maps them to final attention
slots.
The public `torch.ops._C_ascend.dsa_lookup_update` entry returns eight
tensors: mapped slots, misses, membership, attention indices, physical block
tables, query metadata, Host block tables and query count. It prepares these
outputs inside the same launch; the legacy two-output Torch entry is removed.
The manager shares this immutable plan with every
IndexShare layer's offload SFA.
In the direct plan, membership entries `[0:14336]` are reserved and are not
initialized or consumed. Routing occupies `[14336:16384]`; control words
occupy `[16384:16400]`. Cross-platform comparisons use these defined regions.
Its reverse map has three states: a nonnegative token owns the slot, `-1`
means an empty slot not yet in the free list, and `-2` means a listed free
slot. `free_head[3]` holds the number of listed slots. The common path consumes
these slots directly; only a shortage scans 10K slots, taking empty slots
before evicting unprotected residents. All MTP rows of one request protect
their current hits before a refill can evict any slot. A repeated token within
one row resolves to its first slot on both architectures.
For this backend, `miss_mask=1` means the current transaction must read that
token from Host. It includes a later query row that hits a slot allocated by
an earlier row in the same transaction. This prevents concurrent SFA cores
from reading the slot before its first Host-to-hot-cache fill completes.
Every layer reads its historical misses through offload SFA and writes its
current tail KV. Both NPU Lookup backends use the same attention consumer on every layer:
packed C8 uses quantized offload SFA, and BF16 uses fused overlap SFA.
A valid request with at
most four TopK rows of width 2048 has enough 10K slots to assign every distinct
historical token a private slot; historical fallback must remain zero. The fallback
sentinel is reserved for invalid or corrupt state. An invalid free-list count
or failed allocation sets the persistent `free_head[0]` marker. The existing
Lookup copies this marker into membership control word 9 and writes
`0x5A46` to word 10. Both A3 quantized offload SFA and A3/A5 BF16 fused
overlap SFA check the marker and trap before consuming the plan. The magic
word keeps older plan formats from being interpreted as error plans. This
check also runs during Graph replay, where a CPU-side check would synchronize
the step. The A5 quantized SFA source now accepts the same Host offload plan:
misses load their packed C8 row from Host, publish it to the assigned hot slot,
and feed the current SFA tile; a zero membership entry reads Host without
publishing a shared fallback slot. The fused Lookup Torch ABI is shared by A3
and A5; the custom operator selects its vector or SIMT implementation for the
target SoC. A5 C8 uses the same offload SFA call as A3. Ascend950 kernel
compilation and Lookup simulator comparisons cover the available A5 checks;
hardware Graph, Host KV, and full-model output validation remain outstanding.

For both NPU backends, current KV stays in the alternating HBM tail pages.
The plan's current-row descriptor is retained, with per-token Host writes
disabled. The manager commits complete accepted pages as described above.
Graph padding uses the independent sink and inactive request ID zero.

### Mutation and stream order

Tail-page preparation also reserves the generated token range in the valid/dirty
metadata. The mask records writes scheduled in the current step; payload readiness
comes from stream ordering. Full-block writeback must remain after all KV producers
and their stream joins, including MTP generation.

For `turbo_lookup`, Lookup reserves slots but does not publish new forward
index entries. Gather must finish writing missed KV before the corresponding
SFA reader uses it. Maintain publishes index/reverse-map updates and rebuilds
free lists. The shared metadata-only mode 3 may start after plan formation
and overlap Gather/SFA because these readers use an immutable plan. In that
case the next Lookup must wait for Gather/SFA readers and Maintain before it
can reuse a reclaimed slot. The shared A3 Maintain implementation is also
registered for `ascend950`, including mode 3; its AICPU runtime and Graph
behavior still require A5 hardware validation. Request row reset must also
wait for Maintain.

For `fused_lookup_update`, the kernel changes lookup state in place. There is
no separate Maintain call. Its next invocation and any row reuse must wait
for earlier SFA/Gather readers that could still use evicted slots. Both
backends retain the current Host KV pool and MemFabric ownership; migration
must not create a second Host KV owner.

The migration is ready for manager integration only when each hardware
adapter demonstrates matching attention addresses, miss destinations, tail
handling, state transitions, and Graph replay dependencies for MTP 0 through
3. A5 cross-compilation or AI Core simulation cannot establish AICPU Maintain,
Host Gather, HCCL, or end-to-end Graph correctness; those require A5 hardware.
