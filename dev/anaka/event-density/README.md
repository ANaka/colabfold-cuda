# Does recording more CUDA events change a short benchmark?

**Inconclusive on this T4 run.** The first-half BAAB control gave a timing ratio of **1.01184117** even though both labels used identical instrumentation. It crossed the predeclared 1.01 limit. The treatment ratios ranged from 1.47 to 1.65, but this run did not meet the rule for attributing the difference to extra events.

## Replay on CPU

Run `python3 -IB replay.py t4-01.txt` here with standard Python 3. The file contains the unsigned-integer benchmark's original stdout. Replay checks the schedule, timestamps, counts and final output confirmation. Process exit status must be checked separately.

| Half | Order | Control event | Control host | Treatment event | Treatment host |
|---|---|---|---|---|---|
| 1 | ABBA | 1.00323792 | 1.00354313 | 1.62137746 | 1.61039489 |
| 1 | BAAB | 1.01184117 | 1.01294175 | 1.65213699 | 1.63849243 |
| 2 | ABBA | 0.99908114 | 0.99832562 | 1.48745671 | 1.47787293 |
| 2 | BAAB | 0.99450099 | 0.99527658 | 1.46856502 | 1.45972852 |

## What changed

Each batch launches the same unsigned integer update 128 times on one stream. Two timing events bracket every batch. In control groups (S), both labels use just those endpoints. In treatment groups (T), B also records an event at each of the 127 interior boundaries. Only the endpoints are queried. The program checks every word in every batch's separate output slice after timing.

Each group runs ABBA then BAAB. After 32 warm-up batches, the program repeats STTS 32 times for 1,024 measured batches. Each ratio divides total B time by total A time over 32 quartets, 64 batches per label. Event times are in milliseconds. Host times span submission through synchronization in nanoseconds and are secondary.

## Decision rule

All four control event ratios must satisfy **100/101 < B/A < 101/100**. Otherwise replay returns `inconclusive_sham`. If the controls pass, a detectable change requires all four treatment event ratios ≥ 101/100 or all four ≤ 100/101. A mixed result gives no clear counterexample. Comparisons use exact fractions before display rounding. All rows share one session. The timings can include submission gaps and cannot isolate a per-event cost.

## Repeat on a T4

Use a new output file. This capture used CUDA 13.0.88 and a single Tesla T4 with 40 SMs. The program exited successfully with empty stderr. Other timing and profiling sessions were separate.

```sh
nvcc -std=c++17 -O3 -lineinfo -arch=sm_75 density.cu -o density &&
./density > fresh.txt &&
python3 -IB replay.py fresh.txt
```
