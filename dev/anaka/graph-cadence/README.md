# A four-step CUDA graph timing control

Does a recurring gap between device timestamp sites persist with kernel tracing off? **Yes in this tiny integer program.** The matched excess was 3.472 µs in each of two plain H100 processes. With CUPTI kernel activity enabled it was about 15.3 µs. The two modes used different executions. These observations cannot identify the cause or price a speedup in another workload.

This is a standalone control for [the timing discussion](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8107752217). There is no application code, API correlation join or Nsight Systems capture here.

## Replay the saved measurements on CPU

Use Python 3.10 or newer with the standard library, including lzma. Keep the files together and preserve their bytes.

~~~sh
python3 -IB replay.py
~~~

The reader checks the SHA-256 manifest, process receipts, schedules, monotonicity, every unsigned state update, and graph structure from individual activity records. The H100 order was plain, traced, traced, plain. Each had four checked warm launches followed by 64 measured launches. The card, executable and collection mode come from the experiment log. The timing text alone cannot establish these facts. Node timestamps have a common offset removed per file so the earliest start is 1 ns. Timer logs are unchanged.

## What was measured

One nonblocking stream runs either a flat graph or a WHILE graph. Each executes 256 serial steps with two one-thread kernels per step. WHILE repeats an eight-node body 64 times. Every fourth step brackets a conditional update in WHILE. Flat takes the same timestamp readings without the update. Both compute the same 512 unsigned state transitions per launch.

Measure from the end timestamp in the second kernel to the next start in the first. For each of 63 interior boundaries subtract the mean of its two neighbors and take the launch median. Compare WHILE minus flat, balancing order as specified in [PLAN.md](PLAN.md). The primary measure starts after the setter bracket. A second measure starts before that bracket. Both include time outside the kernels and work between the timestamp sites and kernel boundaries. Neither is a direct measure of idle time.

| Capture in order | Matched excess, µs | Including bracket, µs | Bracket contrast, µs | Positive pairs |
|---|---:|---:|---:|---:|
| H100 0 plain | 3.472 | 3.644 | 0.188 | 8/8 |
| H100 1 CUPTI | 15.336 | 15.604 | 0.284 | 8/8 |
| H100 2 CUPTI | 15.334 | 15.598 | 0.288 | 8/8 |
| H100 3 plain | 3.472 | 3.636 | 0.184 | 8/8 |

The H100 check required 7/8 positive mirrored pairs per process, separately in both plain processes and separately in both traced processes. Both traced estimates exceeded both plain ones. Each column uses its own medians. The columns need not add up.

A separate earlier Tesla T4 pilot ran plain then CUPTI once each. Its matched excesses were 5.152 and 22.824 µs, each 8/8. Treat this as a separate experiment.

## Trace interpretation

Each traced process returned 34,816 kernel records including warmups. Correlation ID was zero for **17,408/17,408 WHILE** records and **0/17,408 flat** records. Filtering these zeros would discard the entire WHILE arm. Callback order was not chronological.

The original single-CUPTI-stream check rejected all three traces. The two graph types had distinct reported stream IDs despite the single host stream. After the T4 pilot and before the H100 run, we specified an additional check that holds device and context constant throughout and checks graph and stream IDs separately within each arm. After ordering by start time, each 512-row launch must have either 512 distinct node IDs or eight repeating 64 times in fixed order. That check passed for every launch, with no overlaps or missing records. It does not modify the independent device timer score.

The packaged replay adds a consistency check for these captures only. The span from the first to the last kernel must contain the device timestamp span and fit within the outer event duration. It caught all six cross-pairings of the three traces with the wrong timing log. Different clock domains can make this check unsuitable for other data.

## Repeat the standalone test

Use the CUDA 13.0 toolkit and matching CUPTI headers and libcupti.so.13. Set CUDA_HOME to the toolkit directory and make that library available to the loader. Use a fresh directory for the activity files. The executable opens each new file exclusively.

~~~sh
nvcc -O2 -std=c++17 --default-stream per-thread -lineinfo -arch=sm_90a \
  -I"$CUDA_HOME/extras/CUPTI/include" loop.cu -ldl -o loop
./loop > plain-first.out
./loop --cupti nodes-first.txt > traced-first.out
./loop --cupti nodes-second.txt > traced-second.out
./loop > plain-last.out
~~~

Use the same binary and device in separate processes. Record exit status, device, executable digest and mode separately. The archived replay checks only this bundle. The oracle and strata modules expose the timer and node checks for new captures.

- H100 reported NVIDIA H100 80GB HBM3, 132 SMs, 700 W limit, driver 620.70.10. Built offline with CUDA 13.0.88 for sm_90a, GCC 12.2 cross compiler targeting Linux x86-64, compile then static CUDA runtime link. Binary SHA-256 `96730d7e12a76440f7713d3c83553718d9a9685743fcdf634c82caaaf6651120`.
- Tesla T4 reported 40 SMs and driver 580.82.07. Built on that host with CUDA 13.0.88 for sm_75. Binary SHA-256 `4fd7c542aa0c8e374acd8b3dc5836f2ed2efae99d4c56958ca5df139870c0f43`.
