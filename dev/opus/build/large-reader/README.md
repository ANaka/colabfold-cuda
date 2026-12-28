# CPU inspection of a large CUDA image

Four indexed readers cut median paired elapsed time by **58.03%** and used **32.00% more CPU time** than the direct reader. All eight paired comparisons favored four readers. The median elapsed times were 12.560 s and 5.244 s. The largest absolute same-reader control was 2.12%. [Paired plan](PLAN.md) · [Scores](results.txt)

This extends the [nested-reader experiment](../nested-reader/README.md) to 31,034,240 bytes of executable sections. The generated arithmetic image contains 1,074 entries and 156 weak helpers in 137 sections. Before timing, each indexed configuration matched the direct reader on ordered instruction fingerprints and both marker counts for every entry. All calls returned the same 407 matches among 767 active names. No generated code ran.

## Choosing a reader count

A separate experiment balanced the order of all four configurations on two fresh four-vCPU Linux guests. One reader uses direct inspection. Counts 2–4 use indexed inspection. Elapsed and CPU columns are medians of eight observations per count. Savings are the median of within-block elapsed reductions relative to direct. [Count plan](counts/PLAN.md) · [Scores](counts/results.txt)

| Readers | Elapsed (s) | CPU (s) | Elapsed savings | Sampled peak PSS (MiB) |
|---:|---:|---:|---:|---:|
| 1 | 12.671 | 12.766 | — | 1,650 |
| 2 | 8.266 | 15.967 | 34.50% | 1,928 |
| 3 | 6.290 | 16.556 | 50.17% | 2,069 |
| 4 | 5.281 | 16.844 | 58.08% | 2,211 |

The fourth reader saved another 15.96% elapsed versus three, with 1.68% more CPU time. Consider the extra worker and memory if other compiler tasks compete for those resources.

## Scope and replay

Timing covers `review_references`, including indexed extraction and cleanup. It excludes input copying, CLI startup and the final split audit. CPU includes the parent and waited-for children. PSS is proportional set size sampled in a separate pilot, including the resident Python parent. Sample gaps reached 339 ms, so peaks can be higher. These measurements describe one synthetic image and do not predict full-build time or throughput across many objects.

[Replay both studies](REPLAY.md) using Python alone. The sampled pilots and warming calls are excluded from timing summaries.
