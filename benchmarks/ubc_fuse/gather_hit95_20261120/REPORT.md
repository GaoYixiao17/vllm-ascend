# BS16 MTP3 95%-hit eight-NPU Gather benchmark

All8 NPUs run concurrently on node05, two ranks per Host pool. These are synthetic64-row Gather graph measurements, not whole-model TPOT or acceptance measurements. Readiness and returned miss bytes were validated on every rank. Raw per-jetty counters independently validate timed READ/CQE totals.

| Mode | Device-max reference P50/P95 us per call | Host commonspan P50/P95 us per call | Host active-window MREAD/s | Host payload GB/s | Device reference MREAD/s |
|---|---:|---:|---:|---:|---:|
| single | 461.084/508.995 | 611.159/705.462 | 84.086 | 55.160 | 115.340 |
| sustained | 432.221/435.259 | 432.913/435.946 | 121.101 | 79.442 | 121.299 |

Each rank issues6554 READ and4,299,424 payload bytes/call; all8 issue52,432 READ and34,395,392 bytes. Actual hit ratio is94.9996948%. Sustained means24 rounds, each256 Gather calls; its per-call latency is amortized, whereas single uses40 rounds of one call.

## Per-rank device elapsed

| Mode | Rank | Host | P50 us/call | P95 us/call | Actual READ | Actual CQE | CQE/call |
|---|---:|---|---:|---:|---:|---:|---:|
| single | 0 | node04 | 355.362 | 383.406 | 262,160 | 16,760 | 419.000 |
| single | 1 | node04 | 309.213 | 372.521 | 262,160 | 16,760 | 419.000 |
| single | 2 | node03 | 312.036 | 388.307 | 262,160 | 16,760 | 419.000 |
| single | 3 | node03 | 300.233 | 396.038 | 262,160 | 16,760 | 419.000 |
| single | 4 | node05 | 424.316 | 508.201 | 262,160 | 16,760 | 419.000 |
| single | 5 | node05 | 420.122 | 502.141 | 262,160 | 16,760 | 419.000 |
| single | 6 | node07 | 314.274 | 387.563 | 262,160 | 16,760 | 419.000 |
| single | 7 | node07 | 324.214 | 388.567 | 262,160 | 16,760 | 419.000 |
| sustained | 0 | node04 | 325.534 | 332.006 | 40,267,776 | 2,574,336 | 419.000 |
| sustained | 1 | node04 | 325.289 | 332.292 | 40,267,776 | 2,574,336 | 419.000 |
| sustained | 2 | node03 | 323.841 | 341.226 | 40,267,776 | 2,574,336 | 419.000 |
| sustained | 3 | node03 | 323.887 | 341.158 | 40,267,776 | 2,574,336 | 419.000 |
| sustained | 4 | node05 | 432.006 | 435.080 | 40,267,776 | 2,574,336 | 419.000 |
| sustained | 5 | node05 | 431.882 | 435.145 | 40,267,776 | 2,574,336 | 419.000 |
| sustained | 6 | node07 | 322.036 | 338.464 | 40,267,776 | 2,574,336 | 419.000 |
| sustained | 7 | node07 | 321.836 | 338.329 | 40,267,776 | 2,574,336 | 419.000 |

Host commonspan uses the same-round first launch through last completion observation. It excludes the barrier; the device-max reference assumes near-aligned starts and excludes host launch skew. Both are reported because an operating-system scheduling outlier can enlarge host span. These payload rates exclude transport headers and local-hit HBM traffic. Individual or Host-pair rates are not summed into aggregate bandwidth. See summary.json for all raw-derived trial rates, launch skew, per-Host summaries and per-jetty deltas.

## Aggregate totals and weighted active-window throughput

| Mode | Total READ across8 ranks | Total payload bytes | Sum concurrent host spans (s) | Total READ / total span (MREAD/s) | Payload GB/s | Payload GiB/s |
|---|---:|---:|---:|---:|---:|---:|
| single | 2,097,280 | 1,375,815,680 | 0.024942053 | 84.086101 | 55.160483 | 51.372203 |
| sustained | 322,142,208 | 211,325,288,448 | 2.660110161 | 121.101078 | 79.442307 | 73.986414 |

These are weighted operation rates (total operations divided by total active time), not the median of per-round rates. Inter-round barrier idle time is excluded. Host-observed span includes launch and completion-observation overhead. The sustained8-rank average active span is approximately433us per call, while each actual batch contains256 calls. Sustained P95 is the P95 of batch-amortized durations; it is not an isolated Gather-call P95.

## Concurrent Host pairs

| Mode | Host | NPU ranks | Pair host-span P50/P95 us/call | Weighted pair MREAD/s | Pair payload GB/s |
|---|---|---|---:|---:|---:|
| single | node04 | 0,1 | 484.138/525.060 | 27.001 | 17.712 |
| single | node03 | 2,3 | 530.578/648.705 | 24.394 | 16.002 |
| single | node05 | 4,5 | 585.399/630.428 | 22.160 | 14.537 |
| single | node07 | 6,7 | 469.913/561.699 | 27.217 | 17.854 |
| sustained | node04 | 0,1 | 326.249/332.869 | 40.179 | 26.357 |
| sustained | node03 | 2,3 | 325.281/342.721 | 40.111 | 26.313 |
| sustained | node05 | 4,5 | 432.882/435.815 | 30.284 | 19.866 |
| sustained | node07 | 6,7 | 322.821/338.961 | 40.389 | 26.495 |

Pair figures describe each pair during the shared concurrent benchmark. Remote ranks complete their work sooner while loopback ranks4–5 continue. Summing these pair or individual rates assumes different completion windows and overstates synchronized8-rank throughput. The aggregate uses the last rank completion of each common batch. Loopback is slower in this test; the experiment does not isolate its cause, so no causal claim about loopback, memory locality or NIC contention is made.

## Synchronization and validation

The8 ranks use one node05 monotonic clock and a fresh directory of per-round barriers. Device timers cover the complete Gather graph (submit, CQ wait, finish and ready publication). Each rank has16jetty/AIV, window64, CQinterval16, inflight2048, max_io4096. SQ/CQ counts were recomputed from all16 raw eight-word records using per-lane unsigned32bit deltas; every boundary has zero error/pending and producer=retired. The timed windows exclude initial PUT upload. Each rank measures262,160 READ in single mode and40,267,776 READ in sustained mode, exactly rounds×calls×6554. Actual completion checkpoints are419 per call on every rank in both modes, distinct from6554 READ. Initial returned miss bytes and full ready routing were validated by the device harness. Raw queue snapshots remain in rank0.json through rank7.json.

Synthetic metadata represent64 rows:16 requests times(one target+three draft rows). The64×2048 slots have6554 misses. This does not measure whole-model MTP acceptance, cross-call reuse, model TPOT, physical Host DRAM bandwidth or wire packet rate. The reported bytes are656B READ payload only; local HBM hit data and protocol overhead are excluded.
