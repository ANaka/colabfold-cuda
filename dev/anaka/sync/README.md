# CTA synchronization at 12 and 16 warps

[GENIE asked for a matched Hopper measurement](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8101034542) with one CTA per SM. This fixture estimates the marginal cost of three additional empty `__syncthreads()` calls in a tight loop. It excludes application work, data transfers between barriers, and uneven arrival caused by other instructions. A real kernel can have very different wait times.

## H100 SXM results

Across 64 forward and reverse cycles on one 132-SM H100, each extra barrier took **36 cycles at 12 warps and 44 at 16 warps**. The paired difference was +8 cycles in each batch. Whole-grid CUDA events gave +4.03 ns per extra barrier. The 95th percentile of the absolute disagreement between the two halves was 0 cycles and 1.76 ns. The event difference cleared twice that noise estimate. The clock result is quantized at this resolution. All 1,024 measured launches had overlapping intervals across the full grid.

See the [replayed tables](RESULTS.md) for both timing methods, order checks and the separate Tesla T4 preflight. The T4 data do not enter the H100 estimate.

## Replay on a CPU

Use Python 3.9 or newer and the standard library. The replay reads the archived stdout, checks its SHA-256 and validates all 1,024 launches per card before printing the results. The default command requires both captures. The preflight option only reads the T4 capture.

```sh
python3 -IB exhibit.py
python3 -IB exhibit.py --preflight
python3 -IB test_replay.py
python3 -IB test_exhibit.py
```

Each gzip member contains the full stdout for one card, with relative timestamps and SM ranks assigned in the first measured grid. No hardware IDs or absolute times are recorded. Checksums cover the original uncompressed bytes. To inspect every estimate, including both half-cycle medians and per-cell coverage, use the standalone reader.

```sh
gzip -dc raw/H100.txt.gz > H100.txt
python3 -IB replay.py --device H100 H100.txt
gzip -dc raw/T4.txt.gz > T4.txt
python3 -IB replay.py --device T4 T4.txt
```

## Interpreting the table

The [protocol](PROTOCOL.md) fixes the design and decision rule. For each width, measure a loop with two barriers and another with five. Subtract the 256-trip duration from the 2,048-trip duration in each case, then divide by 1,792. Subtract the two resulting slopes and divide by three.

- **C12 and C16** are the estimated costs per extra barrier at 12 and 16 warps. The ratio uses their medians.
- **D** is the paired width difference, C16 minus C12. Positive means the wider CTA took longer. Compute each difference before taking its median.
- **p95 abs A/A** measures the disagreement between repeated estimates of D in the forward and reverse halves of a cycle. The direction rule checks both timer methods, temporal batches, order and noise.
- **5 vs 2 group change** compares five barriers at 16 warps with two at 12 warps, per whole loop trip. It changes both width and barrier count.

Clock cycles come from paired CTA spans on each SM. Event nanoseconds cover the whole grid. Their different scopes and clock variation rule out converting one to the other with a nominal frequency. Keep results from the two cards separate. The T4 is a preflight only. Its event D fell from 7.76 ns in batch one to 4.85–4.99 ns in later batches while cycle D held near 7.83. All batches remain in the results.

## Rechecking compiled code

Build the [same source](barrier.cu) and inspect the disassembly as described in the protocol. Both widths use the same binary for each barrier count. In the audited CUDA 13 builds both loops contain one increment, one comparison and one back edge, with identical control placement within each architecture. Both have one initial CTA synchronization outside the timed loop. No stack or spills were reported.

| Target | Registers per thread | Syncs in loop | Loop increment |
| --- | ---: | --- | --- |
| H100 SXM, sm_90a | 18 | 2 or 5 BAR.SYNC.DEFER_BLOCKING | VIADD after the first sync |
| T4, sm_75 | 16 | 2 or 5 BAR.SYNC | IADD3 before the first sync |

The shared memory reservation limits residency. The empty loop performs no shared or global payload accesses. The reported cycles measure sustained incremental cost under this compiled schedule. The host replay alone cannot validate a new compiler or establish an application speedup.
