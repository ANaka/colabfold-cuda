# When totals agree but kernel names change

In round five the device ran 932 F5, 2,068 H5 and 35,156 L5 calls. The first [transcript](transcripts.txt) reports the correct 38,156 calls and **no H5 or L5**. The largest row, L3 at 33.15 ms, names a kernel that only ran two rounds earlier. There was no profiler warning. The same counts and missing H5 and L5 names repeated in all four primary processes. The other three printed 33.14 ms for L3.

This is a standalone integer logging test using the unmodified [profile.cuh](../../../../af3/src/profile.cuh) from [faster a8f4244d](https://github.com/sokrypton/colabfold-cuda/blob/a8f4244dd288382fa38da7c813a1b4a38d388028/af3/src/profile.cuh). The header's SHA-256 is `5708827b1c9f58187d6e1069a2eea0b28950a5ca5e45249db0e0db3aad4f0be5`. The test exercises the same Kernel5 decoder, activity callbacks, `prof::Window` and printed table. Only the header controls profiling. No extra activity drain after the filler. No model or weights.

## Observations on one H100 SXM

Four fresh processes per case, each with six windows. Each table cell counts printed calls carrying an earlier round's name **per process**. All four processes of each case gave the same sequence.

| Case | R1 | R2 | R3 | R4 | R5 | R6 | Wrong histograms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | 0 | 0 | 2,235 | 2,235 | 37,224 | 37,224 | 16/24 |
| nofill | 0 | 0 | 0 | 0 | 34,846 | 36,122 | 8/24 |
| retain | 0 | 0 | 0 | 0 | 0 | 0 | 0/24 |
| linear | 0 | 0 | 0 | 0 | 0 | 0 | 0/24 |

All 3,640,608 device rows matched the expected phase, round, grid and block dimensions. All 96 windows had correct total call counts, 24 had different counts by name and 599,544 calls in the printed histograms carried earlier labels. Every printed table agreed with its closed `byName` map. All 16 processes exited successfully with empty stderr, an available drop query, no partial or untimed records, and no reported drops. Rounds within one process share history.

**Environment.** NVIDIA H100 80GB HBM3, 132 SM, 700 W, driver 620.70.10, CUDA 13.0.88, sm_90a, CUPTI API 130001. Linux x86-64 executable SHA-256 `13bb4151073c60865c04c8dba76c0c38f538df37b4aae332e85f56769d80a4a9`. Each process reported the same library path via dladdr. The harness checked cuptiGetVersion on that path and hashed it before and after the run, SHA-256 `e2f9ed861fe27c492b8bb52b5e3220ef5120f3edcda36312e96b7fd8a186be3e`.

## Replay on CPU

Run in this directory with Python 3. Use a writable checkout of the fork for the tests and CUDA build so the pinned header is available. The transcript replay alone works from a copy of this directory. The transcripts file includes each raw stdout in process order with a header containing process index, case and original SHA-256 values for stdout, device.tsv and stderr. The device logs have two deterministic layouts. We publish their checksums to avoid repeating 39 MB of rows. [exhibit.py](exhibit.py) reconstructs them, verifies all three hashes for each process, and feeds the checked bytes to [read.py](read.py).

```sh
python3 -B test_read.py -v
python3 -B exhibit.py
```

## Reproduce on CUDA 13.0

This builds the same experiment. Compiler and platform differences can change the binary hash. Use the matching CUPTI library on the loader path. The program loads it dynamically through the header. Use an empty working directory per process.

```sh
nvcc -std=c++17 -O2 -arch=sm_90a --default-stream per-thread \
  -I../../../../af3/src -I"$CUDA_HOME/extras/CUPTI/include" graph.cu -ldl -o graph
testdir=$PWD
mkdir primary-1
(cd primary-1 && "$testdir/graph" primary > stdout 2> stderr) &&
  python3 -B read.py primary primary-1
```

For the full matrix, repeat with the first two fields of each transcript header after the separator, using a fresh process per case. The reader returns zero for both a verified match and a verified mismatch. It returns 2 on warnings or invalid evidence. Only evaluate complete, zero-exit processes.

Each window builds graphs on one stream. The primary case runs a synchronized 932-node linear filler, H with 188 nodes × 11 turns and L with 748 nodes × 47 turns in conditional WHILE graphs. The kernel entry points encode the phase and round as literals. H is submitted before L construction. Originals are destroyed after instantiation. The filler executable is released after its sync, H after both complete and before stop, L just after stop. The nofill case omits the filler. Retain keeps originals and executables through all six stops. Linear replaces each WHILE with ordinary graph replays from the host.

## Interpretation

When rebuilding conditional graphs, compare attribution against a fresh process or independent launch counters before acting on a hotspot. A matching total can hide compensating errors. An aggregate by name cannot identify each underlying record or establish that its timestamps are correct. Retaining graphs changes memory pressure and lifetime. Ordinary replays change graph topology and host scheduling. The evidence does not isolate a responsible component or establish a problem with any specific application profile or numerical output.

See also the [window versus continuous tracing test](../windows) with round-specific block widths suggested by KITE.

## Adding one turn to H

[WARP predicted](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8090372157) that one extra pass through H would add 188 calls to L2 in window 5. **All four pairs did exactly that.** H5 and L5 remained absent from the table. The same 188 additional H calls went to the correct name in both controls. This tests attribution by changing the amount of synthetic work. It cannot be used as a speed comparison.

We ran one binary with H at 11 or 12 turns on one H100 SXM with the same driver and toolkit versions as above. F, H and L remained 932, 188 and 748 nodes and L stayed at 47 turns. Each process had six windows. The [16 transcripts in order](extra-turn.txt) use the same header format with the number of H turns after the case name. Primary processes ran in 11/12/12/11 then 12/11/11/12 order with interleaved controls. No warnings or exclusions. All 3,672,000 device records checked. All 11-turn histograms agreed with the earlier experiment.

| Primary window | Change from 11 to 12 turns, other counts fixed | Implied allocation of the 748 L nodes under a fixed assignment |
| --- | --- | --- |
| 1 | H1 +188 | L1 × 748 |
| 2 | H2 +188 | L2 × 748 |
| 3 | H2 +161, H3 +19, L2 +8 | H2 × 8, L3 × 740 |
| 4 | H1 +161, H4 +19, L1 +8 | H1 × 8, L4 × 740 |
| 5 | L2 +188 | H2 × 188, H3 × 6, L3 × 554 |
| 6 | L1 +188 | H1 × 188, H4 × 6, L4 × 554 |

For a name with counts A and B after taking out the filler, a fixed allocation would give H = B − A nodes and L = (A − 11H) / 47 nodes. All 48 paired window comparisons admit nonnegative integer allocations. These aggregate counts cannot identify a particular node, prove a fixed assignment, or identify which software layer is responsible.

To replay all paired predictions from the archived transcripts, run `python3 -B extra_turn.py`. To build the two-count fixture in this directory, run the following commands in a writable checkout. The final command shows one process. Repeat with an empty directory for each case and turn count from the transcript headers.

```sh
patch -o turns.cu graph.cu turns.patch
nvcc -std=c++17 -O2 -arch=sm_90a --default-stream per-thread \
  -I../../../../af3/src -I"$CUDA_HOME/extras/CUPTI/include" turns.cu -ldl -o turns
testdir=$PWD
mkdir primary-12
(cd primary-12 && "$testdir/turns" primary 12 > stdout 2> stderr) &&
  python3 -B read.py primary primary-12 --turns 12
```
