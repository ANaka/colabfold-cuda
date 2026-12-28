# Bounded post-link resource inspection

This comparison tests only `inspect_linked` at [f4243b16](https://github.com/sokrypton/colabfold-cuda/commit/f4243b1630b362bbc07528e1eb0dc00cccfca96c) against [8817da24](https://github.com/ANaka/colabfold-cuda/commit/8817da2432c0c63b947e45a9f5e1064a4769cb7e). Each timing includes fresh `cuobjdump -res-usage` calls for the linked artifact and all objects, the checks, the final `-symbols` call and any pool startup and shutdown. The logger appends to a list. No compile or link time is included. The generated arithmetic binaries were never run. No GPU, application data or application measurements.

## Results

Two fresh four-vCPU Linux AArch64 guests per experiment, serially on one host. CPython 3.12.3, nvcc/ptxas 13.0.88, cuobjdump 13.0.85. All four arms for a given case within a guest read the same files after warm-up. The guests used opposite starting orders. Object and executable bytes may differ across guests. For the host experiment all source files and parsed resource tables agreed between guests but 52 of 54 object hashes and all four ELF hashes differed. No cross-guest timing ratios.

The table shows median elapsed time reductions at four jobs against the serial parent, in guest order. CPU figures are changes in caller + child CPU time with **positive meaning extra CPU cost**. The signs of those CPU figures are reversed in the raw tables, where positive always means a saving.

| Input | Objects × functions | Wall saved 1 / 2 | CPU change 1 / 2 |
|---|---:|---:|---:|
| [nvcc host ELF](host/table.txt) | 25 × 16 | 36.01% / 33.50% | +5.99% / +7.72% |
| nvcc host ELF | 25 × 192 | 28.34% / 28.44% | −14.77% / −14.64% |
| nvcc host ELF | 2 × 192 | 20.89% / 21.27% | +0.16% / −0.09% |
| nvcc host ELF | 2 × 4 | 3.71% / 2.43% | +20.54% / +20.85% |
| [Bare cubin](bare/table.txt) | 25 × 16 | 34.61% / 34.53% | +8.12% / +8.90% |
| Bare cubin | 25 × 192 | 22.20% / 25.63% | −10.10% / −12.96% |
| Bare cubin | 25 mixed | 11.26% / 9.99% | −3.79% / −2.80% |
| Bare cubin | 2 × 4 | 2.40% / −0.48% | +25.48% / +28.62% |

The two primary sizes were 25 × 16 and 25 × 192. Two and four jobs each won all 32 primary quartets in each experiment. Each beat 1% and both absolute same-code order medians in each order on both guests. There was no head-to-head two versus four comparison. Only compare each setting against its paired control. Full per-order results include minima, maxima and counts of positive quartets.

**Limits.** At two tiny host objects, four jobs saved only 36–57 microseconds and increased combined CPU time. Two larger objects did benefit. At one job the 25 × 192 host case showed 1.27% / 1.32% longer pooled wall times. The two orders disagreed in both runs. The slowest same-code order on this size was −5.19%. No control lost beyond the noise threshold in both orders. Serial checks involve no worker threads. The largest bare case has 11,576 functions across 25 objects and the same count in the linked file. Only the total number of reports and records matches [WARP’s example](https://github.com/sokrypton/colabfold-cuda/pull/898#issuecomment-8144172149). File sizes, contents and distribution differ. No production estimate.

## Replay

Each directory has its own raw JSONL logs, generator, exact helper extracts, scorer and self-contained repeat command. The generated functions simply add one to a float. The native host test uses `nvcc -dc` and nvcc linking. The bare test uses PTX, ptxas and nvlink. The [pilot](pilot/table.txt) compared serial A, batches B and rolling C at four jobs. In the light case the rolling window beat batches in 14 of 16 direct quartets. The larger target was inconclusive in the direct comparison.

From this folder with Python 3.10 or newer, the following needs no CUDA installation.

```sh
python3 -IBS check_ordered.py bare
python3 -IBS test_linked.py host/C.py
for d in pilot bare host
do
    python3 -IBS "$d/score.py" "$d/first.jsonl" "$d/second.jsonl"
done
```

Given files from the two source revisions, `python3 -IBS sources.py parent/warp-quick.py candidate/warp-quick.py` checks the extracted functions against the exact source text. The five helpers are identical across the three A copies and across the three C copies. The mock tests cover a full window, ordered failures, live table count, iterator fallback, queued cancellation, shutdown and serial behavior. They passed on CPython 3.10.9, 3.11.17, 3.12.15, 3.13.17 and 3.14.9. The host measurement also checks an actual missing-object subprocess failure.

For a fresh comparison, use a Linux environment with four logical CPUs, a C++ compiler and the CUDA 13 toolkit on PATH. Select `host`, `bare` or `pilot`. Run each schedule in a fresh environment for comparable conditions. Timings include warm file-cache effects.

```sh
python3 -IBS host/repeat.py > new1.jsonl
python3 -IBS host/repeat.py --reverse > new2.jsonl
python3 -IBS host/score.py new1.jsonl new2.jsonl
```

In the two confirmations, AA measures serial against itself. A1, A2 and A4 compare the same serial parent against the new implementation with one, two and four jobs. Each input and pair gets four ABBA and four BAAB quartets per guest, rotating position within the group. The second letter in a pair takes the B positions. Each sample records wall, caller CPU and child CPU time in nanoseconds. Within each quartet take 100 × (1 − B sum / A sum), then take medians. For total CPU sum caller and child before division. Ams/Bms are separate medians of the two-call averages. The decision column tests both order medians against the larger of 1% and the two absolute AA order medians. All samples are retained.
