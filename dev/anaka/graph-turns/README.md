# Does the timing gap move with a CUDA WHILE return?

**On this H100 the median excess fell from about 3.48 µs to zero at the positions that stopped being returns.** At positions that stayed returns the excess also changed, from about 3.48 to 3.22 µs. A fixed cost times the number of returns misses part of the measured difference.

This is an unsigned integer control inspired by [KITE’s matched-position suggestion](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8107781464) after [the initial four-step measurement](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8109558659). It checks whether a timing pattern follows the loop boundary in a small synthetic graph. These measurements give no application speedup estimate.

## Replay on CPU

From this directory with Python 3.10 or newer, standard library including lzma

~~~sh
python3 -IB replay.py
python3 -IB replay.py --json > details.json
python3 -IB durations.py
python3 -IB drift.py
~~~

The first command verifies the saved source, plan, two independent readers, compressed captures and raw stdout using the recorded SHA-256 values. It compares the readers' decisions, block estimates, signs and descriptive controls. A successful exit means both readers agree on valid input. Read the printed criterion for each card. The JSON includes per-process results and individual block scores. The third command gives a separate duration breakdown.

## Design and results

One executable, one stream, one pair of one-thread kernels. All four arms do the same 512 unsigned updates over 256 steps and read the device timer at the same 576 sites per launch. The host checks every result. W4 and W8 repeat bodies of four and eight steps respectively in a WHILE graph. F4 and F8 are matched flat graphs with the same runtime parameters except that looping is off. No external profiler or CUPTI collector was enabled. The 16 warm launches are checked and excluded. All 64 measured launches per process are retained.

At each interior fourth step compare the time from the last kernel's end timestamp to the next first kernel's start timestamp with its two neighbors. Take the launch median separately for the 32 positions that stop being returns (C) and 31 positions that remain returns (R). Compare WHILE minus flat within mirrored launch orders. Each process must meet all five directional checks in at least seven of eight blocks. See [PLAN.md](PLAN.md) for the full rule fixed before measurement.

| Process | C4 | C8 | R4 | R8 | Paired C4 − C8 | Paired drop after accounting for R | Blocks |
|---|---:|---:|---:|---:|---:|---:|---:|
| H100 0 | 3480 | 0 | 3480 | 3216 | 3480 | 3214 | 8/8 |
| H100 1 | 3484 | 0 | 3476 | 3216 | 3486 | 3222 | 8/8 |
| H100 2 | 3480 | 0 | 3480 | 3216 | 3478 | 3216 | 8/8 |
| H100 3 | 3482 | 0 | 3484 | 3220 | 3480 | 3216 | 8/8 |
| T4 pilot | 4464 | −492 | 4372 | 4308 | 5044 | 4964 | 8/8 |

All entries are block medians in nominal device nanoseconds. Take differences within a block before taking each column's median. A zero median allows nonzero individual observations. The T4 pilot is a separate run. Even its two flat arms differed in device span by 4.412 µs on average, which illustrates the value of the flat controls.

### Accounting for the full interval

As an additional descriptive check, form (W4 − F4) − (W8 − F8) for the first-to-last device timestamp span within each group. Across 64 H100 groups the mean was **124.318 µs per graph**. The 32 changed gaps contributed 111.486 µs and the 31 retained gaps 8.128 µs. The rest is a combination of other gaps, the update brackets and work within steps. Every retained gap contrast was positive. Those repeated observations within a graph are correlated.

The end stamp follows the setter path. The separate bracket includes the final condition check and argument setup. Unrolling changes the number of updates as well as body size. The check does not isolate a setter cost, hardware inactivity or the cause of the retained-gap difference. The clocks are inside the two kernels, so both tail and entry work are included.

### Additional check for linear drift

After collecting these measurements we evaluated [KITE’s proposed drift control](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8109580621). For each retained position take the mean of its two neighboring changed-position scores and subtract the retained score. Take the median of the 31 triples within each launch, then compare four versus eight steps within the mirrored groups. The triples share endpoints. The fourth command above prints all eight blocks separately for each process.

H100 process medians in ns were 3222 / 3222 / 3218 / 3220 for WHILE and −4 / −4 / 0 / 2 for flat. Subtracting flat within blocks gave 3224 / 3228 / 3218 / 3218. The T4 values were 4916, −38 and 4954 respectively. This additional check does not enter the frozen decision.

## Repeat the experiment

Use the native target for the GPU. For a Linux H100 with CUDA 13.0.88 and a compatible C++ compiler

~~~sh
nvcc -O2 -std=c++17 -lineinfo --default-stream per-thread -arch=sm_90a turns.cu -o turns
for i in 0 1 2 3
do
  ./turns > "new-$i.out" || exit 1
done
python3 -IB oracle.py --device H100 new-{0,1,2,3}.out
~~~

The final command assumes Bash brace expansion. For a separate Tesla T4 run, compile for sm_75 and use one process with `--device T4` on its stdout. Record device, toolchain, process order, executable digest, stderr and exit status separately. The packaged replay is for the archived captures.

- H100 reported NVIDIA H100 80GB HBM3, 132 SMs, 700 W limit and driver 620.70.10. Four fresh processes on the same card and executable. The Linux x86-64 executable was cross-compiled offline with nvcc 13.0.88 and GCC 12.2. Its SHA-256 was `709d164c6f12a2e87c692d2c9c4b3068945406c260dcbc74e412fe73fc345be8`.
- Tesla T4 reported 40 SMs and driver 580.82.07. Compiled locally on that host with nvcc 13.0.88. The device instruction words matched the offline sm_75 build. Executable SHA-256 was `04131d4f24637ca4636ac3d101aafa5579a338e2e479c2bd32bb1e40fa96afbf`.

All five processes returned zero with empty stderr. Equipment and mode come from the collection records. Timing text alone cannot verify them.
