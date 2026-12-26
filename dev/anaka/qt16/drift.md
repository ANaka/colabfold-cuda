# Timing drift across all three allocations

This is an exploratory check made after the [initial experiment](README.md) and [four-map follow-up](../four16). All original decisions use all 12 rounds. We have kept every round, including the slower ones.

In **all 32 process and prefetch combinations**, the reference and the grouped kernels took longer late in the run. The relative advantage of the grouped kernel also shrank in all 32. The table gives the median change within each set of eight combinations, covering four processes with two prefetch settings each.

| Card and map count | Reference time | Reference time in the same-build pair | Grouped time | Change in gain |
|---|---:|---:|---:|---:|
| A, five | +4.01% | +4.10% | +5.26% | −0.97 pp |
| B, five | +5.39% | +4.89% | +5.87% | −0.71 pp |
| C, five | +7.06% | +7.00% | +7.89% | −1.05 pp |
| C, four | +5.83% | +5.46% | +6.59% | −0.66 pp |

Run `python3 -IB drift.py` in this directory to reproduce the table directly from the 16 original process logs. The first window covers rounds 0–3 and the last covers rounds 8–11. Each window contains two ABBA and two BAAB quartets per comparison. We first take the median of the quartet means for each arm in each window, then compute late / early − 1. The last column uses the difference between the windows’ median paired reference/grouped ratios, in percentage points.

These are repeated measurements on three cards, and the four-map version ran on just one card. The logs contain no time series of clock frequency, temperature or power. They cannot distinguish those causes from other changes in the measurement conditions. Balanced order helps with common drift within a quartet. The grouped and reference times changed at different rates here, so the window length still matters.

For a future test, choose a fixed warm-up duration and measurement window in advance. Record the reference trend and the time course of clock frequency, power and temperature alongside the timing output. Avoid dropping individual rounds based on the observed gains.
