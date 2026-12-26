# How often does identical work look 1% faster?

On one H100 SXM, identical code appeared at least 1% faster in **both ABBA and BAAB order** in 1 of 881 eight-cycle groups for each workload. Copy and arithmetic crossed the threshold in different groups.

A useful check before crediting a small speedup is to repeat the intended schedule with the same binary on both sides. Pick the threshold, orders and number of groups in advance. Keep the negative controls alongside the actual comparison. These synthetic controls measure only their own variation.

## Replay on CPU

From this directory, run `python3 -IB replay.py` with standard Python 3. It verifies the bundled checksums, log structure, complete 19-second interval, positive slot durations and final output check. Each result is hits / complete groups. Exact fractions preserve threshold ties.

| Session | Work | Ordered pair | Quartet sum | Both pairs | Both quartet sums | All four pairs |
|---|---|---:|---:|---:|---:|---:|
| T4-01 | Copy | 1/348 | 0/174 | 0/174 | 0/87 | 0/87 |
| T4-01 | Arithmetic | 33/348 | 11/174 | 4/174 | 0/87 | 0/87 |
| T4-02 | Copy | 1/349 | 1/174 | 0/174 | 0/87 | 0/87 |
| T4-02 | Arithmetic | 20/349 | 3/174 | 1/174 | 0/87 | 0/87 |
| H100-01 | Copy | 11/3527 | 8/1763 | 1/1763 | 1/881 | 0/881 |
| H100-01 | Arithmetic | 12/3527 | 7/1763 | 1/1763 | 1/881 | 0/881 |

**T4-01 was exploratory.** The eight-cycle rule was chosen after inspecting it. **T4-02 and H100-01 were locally preregistered** before their respective sessions. The primary question for each workload was whether any eight-cycle group passed both quartet sums. Both T4 sessions could have used the same physical card. Nearby groups share thermal history. Columns reuse the same observations and the eight-cycle rule spends four times as many cycles per decision as a single pair. These samples do not establish an independent error rate.

## Where the H100 false signals occurred

Group and cycle numbers start at zero. The intervals use host time relative to the start of the timed loop. The ratios use GPU event durations.

| Work | Group | Cycles | Relative interval (s) | ABBA ratio | BAAB ratio |
|---|---:|---|---|---:|---:|
| Copy | 497 | 3976–3983 | 10.709645–10.731937 | 1.03792758 | 1.03520979 |
| Arithmetic | 507 | 4056–4063 | 10.931897–10.953899 | 1.03426886 | 1.05215981 |

The two intervals did not overlap. Only two of four ordered pairs passed in each group. These timings alone cannot identify the cause.

## How the counts work

The synthetic program issues one untimed launch per workload, then cycles through `CFFCFCCF` on one stream. C copies 128 MiB. F runs 511 FP32 FMA steps on four lanes per thread. Each event interval covers four launches. A workload's cycle time is the sum of its four intervals in milliseconds × 1,000 / 16, in microseconds per launch. C and F are analyzed separately.

Label cycles `ABBA BAAB` repeatedly from the first cycle. A and B run the same code. A hit means **time(A) / time(B) ≥ 1.01**. For a group, sum each label's times before dividing. Use each size's longest complete disjoint prefix, including warm-up. T4-01 has 696 cycles. T4-02 has 698, including one final midpoint past 19 s. Its final pair contributes to the two-cycle counts only. H100-01 has 7,055 cycles, also with one final midpoint past 19 s. Its two-, four- and eight-cycle groups leave 1, 3 and 7 unused cycles respectively.

- `forward` and `reverse` use the same adjacent pairs, always putting B later or always earlier. `ordered` follows the repeating labels.
- `pool4` checks the quartet sum ratio. `both4` requires both ordered pairs to pass separately.
- `mirror8` requires `pool4` in **each** of the two opposite-order quartets. `strict8` requires all four ordered pairs to pass.

The `what-if 1.02` rows mechanically divide each B time by 1.02. On T4-02 arithmetic, `mirror8` then passes 84/87 and `strict8` passes 74/87. These counterfactuals illustrate sensitivity. They do not measure a speedup or model changes in power or clocks.

## Collect a fresh trace

With a CUDA toolkit that supports the local GPU, use a fresh output path and check the program's exit status.

```sh
nvcc -std=c++17 -O3 -arch=native drift.cu -o drift &&
./drift > fresh.txt &&
python3 -IB replay.py fresh.txt
```

The bundled gzip files contain plain text. Each `T` row gives relative start and end microseconds followed by the eight event intervals in milliseconds. The original sessions also sampled telemetry externally. The H100 SXM run used a native `sm_90a` build. This source omits device identification and wall-clock logging. The kernels, timed loop, output checks and recorded event values are unchanged. Check hardware and process status separately for a fresh run.
