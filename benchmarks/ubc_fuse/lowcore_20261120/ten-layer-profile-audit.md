# Ten-layer prefetch screening audit

CPU-only derived analysis. Original traces, source and processes were not modified. Each profile uses five trimmed target-first-SFA intervals; queue counters cover eight complete sampled steps. TPOT comes from a separate unprofiled warm batch. Off/p1/p4 use cards 0–1 and p2/p8 use cards 2–3. Cross-pair timing cannot establish causal gain.

| Case | Cards | TPOT ms/token | Profile step ms | Target SFA envelope sum ms | Target Matmul union ms | READ / 8 steps | Pref READ share |
|---|---|---:|---:|---:|---:|---:|---:|
| off | 0,1 | 26.5205 | 33.4687 | 1.5953 | 5.2478 | 896,011 | 0.00% |
| p1 | 0,1 | 27.4315 | 32.4392 | 6.0370 | 5.2540 | 913,842 | 11.97% |
| p2 | 2,3 | 27.7220 | 35.5035 | 4.0119 | 5.1974 | 885,423 | 12.36% |
| p4 | 0,1 | 25.0709 | 32.1200 | 2.8065 | 5.1826 | 889,497 | 12.30% |
| p8 | 2,3 | 27.9294 | 34.9514 | 2.2033 | 5.2020 | 891,165 | 12.28% |

## Per-layer SFA: envelope / AIC core / AIV core time (us)

The actual ten-layer configuration is full/full/full/shared/shared/shared/full/shared/shared/shared. Eligible next-layer prefetch overlaps SFA at zero-based layers 2/3/4/6/7/8. Each cell is the mean of five calls. All target SFA launches have MIX_AIC Block Num 32 and Mix Block Num 64.

| Layer | off | p1 | p2 | p4 | p8 |
|---|---:|---:|---:|---:|---:|
| 0 | 156.9 / 156.6 / 156.6 | 161.0 / 160.7 / 160.7 | 159.9 / 159.6 / 159.6 | 157.7 / 157.3 / 157.4 | 160.0 / 159.7 / 159.7 |
| 1 | 157.3 / 156.9 / 156.9 | 156.6 / 156.3 / 156.3 | 159.2 / 158.8 / 158.8 | 158.9 / 158.6 / 158.6 | 163.1 / 162.7 / 162.8 |
| 2 | 155.7 / 155.3 / 155.3 | 633.9 / 160.0 / 160.1 | 419.0 / 160.2 / 160.2 | 290.1 / 160.3 / 160.3 | 226.0 / 160.2 / 160.3 |
| 3 | 155.9 / 155.5 / 155.5 | 683.0 / 157.8 / 157.9 | 452.6 / 157.1 / 157.1 | 308.1 / 159.2 / 159.2 | 235.3 / 160.6 / 160.6 |
| 4 | 162.5 / 162.1 / 162.1 | 703.7 / 156.9 / 157.0 | 472.1 / 158.7 / 158.7 | 315.4 / 155.4 / 155.4 | 234.7 / 155.8 / 155.8 |
| 5 | 156.4 / 156.0 / 156.0 | 155.6 / 155.3 / 155.3 | 156.7 / 156.4 / 156.4 | 158.9 / 158.6 / 158.6 | 155.9 / 155.6 / 155.6 |
| 6 | 163.3 / 163.0 / 163.0 | 1071.8 / 157.4 / 157.4 | 639.1 / 156.4 / 156.4 | 402.2 / 163.5 / 163.5 | 283.5 / 163.5 / 163.5 |
| 7 | 162.7 / 162.3 / 162.4 | 1157.8 / 158.0 / 158.0 | 697.1 / 158.3 / 158.3 | 428.0 / 157.8 / 157.8 | 291.7 / 156.8 / 156.8 |
| 8 | 159.7 / 159.3 / 159.4 | 1157.3 / 156.9 / 156.9 | 698.1 / 157.6 / 157.6 | 427.3 / 158.1 / 158.1 | 293.0 / 158.8 / 158.9 |
| 9 | 165.1 / 164.7 / 164.8 | 156.4 / 156.1 / 156.2 | 158.2 / 157.9 / 157.9 | 159.9 / 159.5 / 159.6 | 160.1 / 159.7 / 159.7 |

## Matched prefetch stages (us per call)

| Case | Submit | Wait | Finish | SFA envelope | SFA start − submit start | SFA end − wait end |
|---|---:|---:|---:|---:|---:|---:|
| p1 | 757.15 | 157.33 | 10.76 | 901.23 | 13.92 | 0.65 |
| p2 | 418.64 | 159.60 | 14.43 | 562.98 | 13.88 | -1.41 |
| p4 | 216.38 | 158.11 | 12.43 | 361.85 | 13.74 | 1.08 |
| p8 | 115.14 | 157.90 | 11.47 | 260.71 | 13.93 | 1.58 |

Core execution metrics and launch dimensions must be distinguished from kernel envelope Duration, which includes delayed scheduling. Stable per-core time/cycles with an expanded envelope supports resource scheduling contention, not slower SFA arithmetic. Almost complete temporal overlap does not prove prefetch is hidden. Check both submit and wait: submit may already occupy vector cores and wait internally for CQ pressure. The independent wait measures only the work remaining after submit.

Actual context I/O counts combine target leaders and MTP on the main context. They do not separately identify MTP READ or explain MTP miss causes. CQ counts are checkpoint completions rather than READ count; PUT is subtracted. Do not divide eight-step counts by five-step or unprofiled timing to claim measured IOPS.

Ten layers increase follower-prefetch coverage to six calls, compared with three in the six-layer experiment. Results still require same-card repeat controls, stable Host-pool placement, actual I/O and end-to-end output correctness before merging a performance change.

## Gather migration and layer groups

| Case | Target-main Gather sum ms (calls) | Pref Gather sum ms (calls) | MTP Gather sum ms (calls) |
|---|---:|---:|---:|
| off | 0.7781 (10) | 0.0000 (0) | 1.7468 (3) |
| p1 | 0.2883 (4) | 5.5515 (6) | 1.7900 (3) |
| p2 | 0.2891 (4) | 3.5561 (6) | 1.6557 (3) |
| p4 | 0.2891 (4) | 2.3215 (6) | 1.6929 (3) |
| p8 | 0.2890 (4) | 1.7071 (6) | 1.7112 (3) |

Gather call counts divide the three submit/wait/finish stages. Off has 10 target + 3 MTP calls. Prefetch moves six target followers to stream24, leaving four target + three MTP on the main owner.

| Case | L2 submit us | L3 | L4 | L6 | L7 | L8 |
|---|---:|---:|---:|---:|---:|---:|
| p1 | 488.1 | 538.7 | 560.2 | 928.4 | 1013.4 | 1014.1 |
| p2 | 273.1 | 308.7 | 326.9 | 496.6 | 552.4 | 554.0 |
| p4 | 143.8 | 162.0 | 173.6 | 252.8 | 283.8 | 282.4 |
| p8 | 79.8 | 88.1 | 92.8 | 133.9 | 148.5 | 147.8 |

Later-group submission takes longer than the first group in every measured budget. Its SFA envelope grows correspondingly while its own core execution remains near158us. These durations do not give a per-layer READ count; per-layer misses were not captured by these context totals.

P4 has the best observed unprofiled TPOT (25.0709ms/token), 1.4496ms/5.47% below the earlier off result on the same card pair. This is a promising screening candidate, not established causal improvement: only one sequential warm measure is available, and the six-layer same-card ABA already showed substantial time drift. Prioritize a same-card persistent-pool off→p4→off repeat before merging. P1 has the longest SFA envelope yet a shorter profiled step than off, further showing that profiling gaps and warm phase measurements must not be conflated.
