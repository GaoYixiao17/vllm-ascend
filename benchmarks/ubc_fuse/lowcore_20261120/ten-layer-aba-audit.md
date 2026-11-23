# Ten-layer same-card persistent-pool ABA audit

CPU-only analysis. Cases use NPU0–1 and the controller reuses the same two Host exporters. Model services are sequential. No running source, process or memory pool was changed. Trace intervals and queue-counter windows are distinct, so they must not be combined into measured IOPS.

| Case | TPOT repeats ms/token | Mean | Profile step ms | Main SFA envelope sum ms | Rank0 READ / 8 steps | Rank1 READ / 8 steps |
|---|---|---:|---:|---:|---:|---:|
| aba-off-a | 25.184156, 24.702241, 24.959382 | 24.948593 | 31.051300 | 1.582024 | 895,837 | 900,595 |
| aba-p4 | 26.116276, 25.474307, 25.413614 | 25.668066 | 32.007499 | 2.808586 | 892,544 | 901,817 |
| aba-off-b | 27.515475, 26.889176, 26.777656 | 27.060769 | 33.574841 | 1.581570 | 886,458 | 912,008 |

Off-to-off drift is +2.112176 ms/token. P4 relative to off-a: +2.884%; relative to off-b: -5.147%. The mean of the two off controls is 26.004681; P4 differs by -0.336615 ms/token (-1.294%). The midpoint is a descriptive reference, not proof of linear drift. Three repeats are sequential batches within one service, not three independent service restarts.

The ABA does not demonstrate stable net benefit. P4 lies between both off controls; the 2.112ms off drift exceeds its 0.337ms apparent gain against their midpoint. Keep this candidate inactive in production and archive the experiment documentation and patch for further work.

## SFA envelope / AIC core / AIV core mean (us)

| Layer | Off-a | P4 | Off-b |
|---|---:|---:|---:|
| 0 | 156.1 / 155.7 / 155.7 | 158.8 / 158.4 / 158.4 | 155.2 / 154.9 / 155.0 |
| 1 | 156.9 / 156.5 / 156.5 | 159.2 / 158.8 / 158.9 | 158.2 / 157.9 / 157.9 |
| 2 | 156.0 / 155.6 / 155.6 | 289.5 / 159.5 / 159.5 | 155.7 / 155.4 / 155.4 |
| 3 | 154.9 / 154.5 / 154.6 | 305.5 / 158.2 / 158.2 | 155.3 / 155.0 / 155.0 |
| 4 | 155.6 / 155.2 / 155.2 | 318.3 / 157.7 / 157.8 | 156.2 / 155.9 / 155.9 |
| 5 | 155.4 / 155.0 / 155.0 | 156.9 / 156.6 / 156.6 | 156.2 / 155.9 / 155.9 |
| 6 | 159.2 / 158.8 / 158.9 | 403.2 / 164.1 / 164.1 | 159.6 / 159.3 / 159.3 |
| 7 | 164.3 / 164.0 / 164.0 | 428.5 / 158.2 / 158.3 | 162.8 / 162.5 / 162.5 |
| 8 | 162.8 / 162.5 / 162.5 | 427.7 / 159.0 / 159.0 | 161.9 / 161.6 / 161.6 |
| 9 | 160.9 / 160.6 / 160.6 | 161.0 / 160.6 / 160.7 | 160.4 / 160.0 / 160.1 |

All three measure rounds per case were independently compared against the 32 new ten-layer HBM outputs. Main and prefetch SQ/CQ deltas were recomputed per jetty from synchronized raw snapshots, with unsigned counter wrap, zero error/pending and producer=retired. PUT is subtracted from combined WQE counts. Actual READ variation remains visible; it is not silently normalized away.

SFA Duration is a kernel envelope containing scheduling effects. Stable per-core time/cycles alongside envelope expansion supports delayed block scheduling, not slower SFA arithmetic. Inspect end-to-end warm TPOT and the off controls before deciding whether prefetch has net value. Main context combines target and MTP READ; it cannot assign exact MTP or per-layer miss counts.

P4 moves109,395 READ on rank0 and107,766 READ on rank1 to the prefetch context over eight sampled steps; PUT remains zero. For P4, rank0 totalREAD892,544 and rank1 totalREAD901,817. The raw queue-derived READ/CQ values for both owners and ranks are retained in the JSON.
