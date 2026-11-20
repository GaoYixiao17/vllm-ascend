# Six-layer same-card persistent-pool ABA audit

Read-only CPU analysis; see `aba-profile-audit.json` for per-stream details and raw phase summaries. All cases use cards 0–1. The controller reuses the same live node04/node05 pool pair. This audit does not alter processes or source.

| Case | No-profiler TPOT repeats ms/token | Mean | Profile step ms | Main SFA envelope sum ms | Actual READ / 8 steps | Pref READ |
|---|---|---:|---:|---:|---:|---:|
| aba-off-a | 26.302041, 26.267654, 26.488640 | 26.352778 | 32.889859 | 0.946237 | 815,258 | 0 |
| aba-p1 | 25.357131, 25.285989, 25.058722 | 25.233947 | 32.132522 | 2.496727 | 821,215 | 22,506 |
| aba-off-b | 24.449206, 24.532735, 24.485533 | 24.489158 | 31.481532 | 0.944463 | 827,384 | 0 |

The two off controls drift by 1.863621 ms/token. P1 lies between the two off means. Interpolating a linear time drift would give an off reference of 25.420968 and a nominal P1 reduction of 0.187021 ms/token (0.736%), but the linear drift assumption is not independently established. This result does not establish a reproducible P1 speedup; it is insufficient evidence to merge a performance change.

Profile steps also get progressively shorter, while READ counts increase across the sequence. Fewer READ therefore cannot explain the faster second off run. Profile and unprofiled phases are distinct; do not convert their combination into IOPS. The P1 SFA envelope inflation repeats with the same cards and persistent pools, supporting the contention observation in `screening-profile-audit.md`, not necessarily a causal total-step regression.

The new ten-layer model should be evaluated separately: it changes the fraction of target layers eligible for follower prefetch. Preserve actual indexer types, READ/CQ counts, warmup, pool placement and source identity; avoid transferring the six-layer apparent TPOT ranking to ten layers.
