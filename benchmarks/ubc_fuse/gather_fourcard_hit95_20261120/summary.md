# BS16 MTP3 95%-hit four-NPU Gather benchmark

All4 NPUs run concurrently on node05, one rank per Host pool. These are synthetic64-row Gather graph measurements, not whole-model TPOT or acceptance measurements. Readiness and returned miss bytes were validated on every rank. Raw per-jetty counters independently validate timed READ/CQE totals.

| Mode | Device-max reference P50/P95 us per call | Host commonspan P50/P95 us per call | Host active-window MREAD/s | Host payload GB/s | Device reference MREAD/s |
|---|---:|---:|---:|---:|---:|
| single | 267.471/299.279 | 421.408/472.506 | 62.474 | 40.983 | 95.983 |
| sustained | 227.223/229.847 | 227.746/230.417 | 115.009 | 75.446 | 115.269 |

Each rank issues6554 READ and4,299,424 payload bytes/call; all4 issue26,216 READ and17,197,696 bytes. Actual hit ratio is94.9996948%. Sustained means24 rounds, each256 Gather calls; its per-call latency is amortized, whereas single uses40 rounds of one call.

## Per-rank device elapsed

| Mode | Rank | Host | P50 us/call | P95 us/call | Actual READ | Actual CQE | CQE/call |
|---|---:|---|---:|---:|---:|---:|---:|
| single | 0 | node04 | 213.194 | 234.100 | 262,160 | 16,760 | 419.000 |
| single | 1 | node03 | 209.009 | 230.918 | 262,160 | 16,760 | 419.000 |
| single | 2 | node05 | 265.743 | 298.691 | 262,160 | 16,760 | 419.000 |
| single | 3 | node07 | 210.800 | 267.450 | 262,160 | 16,760 | 419.000 |
| sustained | 0 | node04 | 164.562 | 165.246 | 40,267,776 | 2,574,336 | 419.000 |
| sustained | 1 | node03 | 163.269 | 165.254 | 40,267,776 | 2,574,336 | 419.000 |
| sustained | 2 | node05 | 227.223 | 229.847 | 40,267,776 | 2,574,336 | 419.000 |
| sustained | 3 | node07 | 162.805 | 164.049 | 40,267,776 | 2,574,336 | 419.000 |

Host commonspan uses the same-round first launch through last completion observation. It excludes the barrier; the device-max reference assumes near-aligned starts and excludes host launch skew. Both are reported because an operating-system scheduling outlier can enlarge host span. These payload rates exclude transport headers and local-hit HBM traffic. Individual or Host-pair rates are not summed into aggregate bandwidth. See summary.json for all raw-derived trial rates, launch skew, per-Host summaries and per-jetty deltas.
