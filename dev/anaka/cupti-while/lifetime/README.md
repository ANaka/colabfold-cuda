# How long must graph executables stay alive during profiling?

**Only keeping both conditional executables through all six windows gave correct name counts in every window.** Keeping either one alone failed on window 3 in all four processes. Holding both for one more window also failed on window 3, the first window built after releasing a pair.

This follows the [original graph lifetime screen](../retention) on a separate H100 SXM session. The kernels only log integers and update loop predicates. The endpoint is profiler attribution. There is no speedup measurement.

## One H100 SXM, 20 fresh processes

Each vector counts activities assigned to earlier names in windows 1–6. All four processes in an arm gave the same vector. Each window contains 38,156 activities and each process 228,936. Every device tuple matched, including in windows with wrong names.

| Arm | Conditional executables retained | Earlier names by window | Per process | Exact windows |
|---|---|---|---:|---:|
| A | Neither | 0, 0, 2235, 2235, 37224, 37224 | 78,918 | 8/24 |
| C | Both through window 6 | 0, 0, 0, 0, 0, 0 | 0 | 24/24 |
| H | H through window 6 | 0, 0, 88, 376, 36613, 37130 | 74,207 | 8/24 |
| L | L through window 6 | 0, 0, 8836, 9001, 9594, 0 | 27,431 | 12/24 |
| R | Both through the next stop | 0, 0, 34874, 26696, 7611, 10084 | 79,265 | 8/24 |

**One misleading spot check.** The final L window matched exactly in every process. Windows 3–5 all failed. A post hoc breakdown found only old L names under H and only old H names under L. In R, all 15,924 old H and 63,341 old L names per process came from at least two windows back. Across all arms, no earlier H or L name had its corresponding executable handle still live at the pre-stop snapshot. This observation cannot identify the underlying mechanism.

## Schedule and checks

Each window runs a 932-node linear filler F, then two conditional WHILE graphs H (188 nodes × 11 turns) and L (748 × 47). H is queued before L construction. All source graphs are destroyed immediately after instantiation. F is released after its sync. The ordinary H release follows the H/L sync before profiler stop. The ordinary L release follows stop. R releases the previous H and L immediately after the current stop, in that order. All surviving handles are released at cleanup. R peaks at four conditional executable handles and C at twelve. These counts do not measure bytes.

First run **A C C A** in fresh processes. Stop inconclusive if either A lacks earlier labels or either C has any name/count error. Otherwise run **H L R A C R L H H R L C A L R H**. All A and C controls must pass throughout. A candidate needs 24/24 exact windows. Prefer R, then H, then L if multiple policies qualify. Here none qualified.

Each kernel writes one independent device tuple recording round, phase, grid width and thread count. After synchronization the host checks all tuples and loop counts. A process must have an exact device log, empty stderr, complete tables matching the closed counters, no reported drops or untimed calls, and the expected handle history. The R record gives the current H and L executable bits 4 and 5 after release. The S record gives the round followed by H and L masks before profiler stop, then after scheduled releases. Bit zero identifies window 1. In R the final record is `S 6 48 48 32 32`.

## Offline replay

Run these commands in this directory with Python 3 and the standard library.

```sh
python3 -IB exhibit.py
python3 -IB check.py -v
```

The [evidence](h100.json) contains complete per-process stdout and the capture metadata with the card fingerprint removed. Before publication all 4,578,720 device tuples were compared byte for byte to the CPU schedule. The replay reconstructs one identical 2,480,064-byte log and checks every recorded digest, avoiding 20 duplicate files. It verifies the source and evidence checksums, process order, controls, printed count maps, handle snapshots and empty stderr hashes. Matching counts cannot establish each individual activity's identity or duration. The observation covers six windows on one GPU. Continue to check surprising profiles in a fresh process.

## New run

The original run used an H100 80 GB HBM3, 132 SMs, 700 W, driver 620.70.10, CUDA 13.0 targeting sm_90a, a cross-compiled x86-64 host executable and CUPTI API 130001. For the same test on Linux, use the [pinned profiler header](../../../../af3/src/profile.cuh) in this checkout and fresh directory names. The runner and reader require the matching GPU model, driver and CUPTI library. The native build can produce a different binary.

```sh
bash build.sh build-01 sm_90a
python3 -IB run.py build-01/graph run-01
python3 -IB read.py run-01/result.tar.gz
```
