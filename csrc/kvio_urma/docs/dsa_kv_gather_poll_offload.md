# dsa_kv_gather CQ poll de-occupancy: feasibility analysis

Status: design note, 2026-02. Records why the fused Gather wait kernel
occupies AIV cores and three incremental schemes that remove or hide that
occupancy. No code has changed for any scheme yet; Phase 1 is the
recommended first landing.

## 1. Where the core burn actually is

One fused Gather is three back-to-back launches on the same stream
(`runtime.cpp`, `kvio_urma_fused`):

| kernel | blocks | work | lifetime |
|---|---|---|---|
| `dsa_kv_gather_urma_v2` | `lanes` | route, SQE build, SQ doorbell; drains only under capacity pressure | short |
| `dsa_kv_gather_urma_wait_v2` | `lanes` | spins on the CQ until every checkpoint CQE retires | **the whole transfer** |
| `dsa_kv_gather_urma_finish_v2` | 1 | aggregates lane errors, poisons `ready` on failure | short |

The wait kernel is the burn: each block pins one AIV and loops
`DataCopy(batch of CQEs) + PipeBarrier + word test` (`urma_transport.h`,
`WaitGatherQueue`) until its lane's checkpoints are all retired or the
100 000-idle-poll timeout fires (-55). With `lanes` up to 64, the wait
kernel can occupy a large fraction of the vector cores for a duration set
by the network, not by compute: READ RTT plus bandwidth time, hundreds of
microseconds to milliseconds. AIV spinning is not an implementation
accident; it is the only thing an AIV *can* do while waiting — see §2.

## 2. Hard constraints

1. **An AIV cannot be woken.** AscendC `WaitFlag<HardEvent>` is intra-core
   pipe synchronization (MTE2/MTE3/Scalar), not sleep; there is no
   interrupt and no memory-conditional-wait that suspends a running AIV
   kernel. External agents (AICPU, host) can never unblock an in-flight
   AIV. So the literal ask "event notifies the AIV" has no mechanism; the
   fix is to change *who* waits, or to eliminate the wait.
2. **Stream order is the only barrier downstream kernels see.** Attention
   CANN kernels do not know whether Gather data has landed; they rely on
   stream sequence. Whatever waits must sit on the stream, unless the
   issue itself is moved earlier (scheme 3).
3. **ACL Graph compatibility is a requirement.** The codebase already
   rejects a host-side duplicate CQ poller and CPU `.item()` for exactly
   this reason (`urma_context.cpp`, `send_wait`). Host callbacks
   (torch_npu host task / `aclrtLaunchHostFunc`-style) cannot be captured
   into a graph, so any host-based waiting can only ever serve the eager
   path, never the graph path.

## 3. Scheme 1 — fold wait into finish, one block, serial sweep

Observation: CQE harvesting needs no parallelism. The per-batch work is a
64-entry copy plus bit tests, nanoseconds; and since the hardware advances
all lanes' READs concurrently, a single serial sweeper sees finished lanes
retire instantly, and total wall time stays governed by the slowest lane —
identical to the parallel version.

Change (~50 lines):

- `kvio_urma_fused` drops the separate wait launch; the finish kernel
  gains a 4 KiB CQE staging buffer and first performs the
  `WaitGatherQueue` loop for each queue in turn (`for i in 0..lanes`),
  short-circuiting on `kQueueError`, then does its existing aggregation.
- `dsa_kv_gather_urma_wait_v2` is deleted; the launch count goes 3 → 2.

Properties: occupancy drops from `lanes × RTT` to `1 × RTT` on one AIV;
timeout (-55), checkpoint validation, error poisoning and the SQ/CQ
protocol are unchanged; the server side is unaware; graph capture keeps
working. Residual cost: one AIV spins for the transfer, plus sweep
granularity when all lanes are idle (tens of µs per full sweep of 64
lanes; negligible against RTT, and a "hot queue first" hint can shave it
if it ever matters).

## 4. Scheme 2 — stream-ordered AICPU wait operator (sleep-poll)

The AICPU *can* sleep. In-tree proof: hccp's rdma_service
(`rs_socket.c`, `rs_epoll.c`) is a resident AICPU service using eventfd,
epoll, pthreads and `usleep` to drive the whole RaSocket state machine,
and it reads HBM (the CQ rings are HBM; AICPU VA space covers GM) without
crossing PCIe.

Design: a C custom AICPU operator `dsa_kv_gather_urma_wait_aicpu` whose
loop is: test CQE ownership bits → if none new, `usleep(20–50)` → harvest
when they arrive; launched stream-ordered where the AIV wait kernel sat.
CANN supports stream-ordered AICPU custom operators; HCCL itself uses
AICPU for stream-ordered waiting work.

Properties: AIV occupancy **zero**; one AICPU core is spent instead — the
AICPU mostly hosts resident services (tpsa/hccp) and has headroom;
graph-capturable (it is an ordinary stream kernel); power-friendly.

Risks: AICPU operator toolchain (aicpu_kfc family — the same deep CANN
tree `hccp.h` lives in; completeness of the container's toolkit decides
feasibility), more build complexity than the bisheng AIV path, and tens
of µs added detection latency from the sleep quantum (tunable).

Variant 2b (end-state, heavier): a resident AICPU completion service owns
the CQ, blocks on an event, and writes a latch in HBM on completion; a
tiny gate kernel (or consumer prologue) waits only on the latch. This is
the device-side mirror of the NIDS production server's task-dispatch
model. Only worth building if multiple streams/multiplexed queues must
share the waiter; otherwise scheme 2 suffices.

## 5. Scheme 3 — issue early, let the wait evaporate

All schemes above optimize *how* to wait; this one shrinks the wait
itself. The wait's duration equals (issue time → data-arrival time). Move
the `dsa_kv_gather` issue from "right before attention" to "while the
previous layer computes" (issue decode layer N's Gather at the end of
layer N−1), and the network RTT hides completely under the preceding
matmul. This is a vLLM scheduling-layer change (Python; model runner /
scheduler timing), touching no kernel or ABI, and it composes with
schemes 1 and 2. The production kv staged design (server-side prefetch
upon CONN arrival) is the same idea applied at the server.

## 6. Non-recommended: host-side waiting

- torch_npu host task (`OpCommand::SetCustomHandler`, already used in
  `urma_context.cpp`) is a stream-ordered host callback: eager-only (not
  graph-capturable), and it blocks a shared host task thread, throttling
  other streams. At most a smoke-test side channel.
- UMDK jfc completion events (eventfd to host): the event reaches the
  host, but no primitive unblocks an already-enqueued NPU stream from the
  host — the consumer kernel would have to be deferred until after the
  host looks, which is eager-only again. Dead end; do not invest.

## 7. Recommendation

| phase | action | AIV occupancy | effort | risk |
|---|---|---|---|---|
| current | wait × lanes spin | ~all cores × RTT | — | — |
| **1** | fold wait into finish, 1-block serial sweep | **1 core × RTT** | ~50 lines, days | very low (semantics unchanged) |
| 2 | AICPU sleep-poll wait operator | **0** (+1 AICPU core) | toolchain + prototype | medium |
| 3 | inter-layer early issue | wait → ~0 | Python scheduling | low, but changes vLLM timing |

Land Phase 1 immediately (compatible with everything later); schedule
Phase 3 in parallel (highest ceiling, pure scheduling); prototype Phase 2
as the graph-mode end state replacing the single spinning AIV.

Two checks to run in the build container to derisk Phase 2:

```bash
grep -rn "Notify\|WaitValue\|LaunchHostFunc" "$ASCEND_HOME_PATH/include/runtime/" | head
ls "$ASCEND_HOME_PATH/aarch64-linux/asc/impl/adv_api/detail/hccl/cc/src/aicpu_kfc/"
```

The first searches for any stream-wait-on-memory primitive; the second
checks the AICPU development pieces (the same deep CANN tree `hccp.h`
lives in) are present.
