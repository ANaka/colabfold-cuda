# Reproducing the compiler regression suite comparison

Source [139a7b96](https://github.com/sokrypton/colabfold-cuda/commit/139a7b96d871db2be562fbcd5a5dd50e99a225c8) and [76502b29](https://github.com/ANaka/colabfold-cuda/commit/76502b297157440c53956614ed5646f7934fb569). See the [test plan](schedule13/PLAN.md). Only the proposed opt-in schedule and diagnostics are under test. No application checkout, GPU or execution of compiled programs.

## Check the saved measurements

From this directory on a writable copy, Python 3.10 or later. The independent scorer writes JSON summaries beside its source.

```sh
shasum -a 256 -c SHA256SUMS
python3 -IBS schedule13/score.py schedule13/run1??/results.jsonl
python3 -IBS schedule13/score.py schedule13/run2??/results.jsonl
python3 -IBS independent/score-schedule13/test_text.py
python3 -IBS independent/score-schedule13/replay.py full4
python3 -IBS independent/score-schedule13/replay.py full8
```

For [15 portable scheduler checks](independent/smoke13/README.md), pass copies of the test file from the two revisions. No compilers required.

```sh
git show 139a7b96d871db2be562fbcd5a5dd50e99a225c8:dev/opus/build/verify-split.py > original.py
python3 -IBS -W error independent/smoke13/test_smoke.py ../verify-split.py original.py
```

Each timed command retains hashes of the whole transcript and the eight ordered success lines, six counts, status, wall time and waited-child CPU time. The full text is available for the separate pilot only. That comparison replaces the temporary root and durations, sorts contiguous same-type completion lines and keeps the equality pattern of all 41 image hashes. It does not require bit-identical executables across fresh builds. The test suite performs its own checks internally. The synthetic corruption checks exercise the independent verifier.

## Collect a new sample

The [measurement driver](schedule13/measure.py) runs inside a disposable local Linux guest with four GiB of memory, Python 3.12, GCC 13.3, GNU binutils 2.42 and CUDA 13.0. No network devices or host mounts. Provide the tools on PATH and the libraries on LD_LIBRARY_PATH. The [start script](schedule13/start.sh) records the guest conventions. No VM or compiler binaries are included. Use a fresh directory outside the evidence folder.

Place the build scripts named in the pilot [manifest](schedule13/run00a/manifest.txt) beside `measure.py`. Use the two suite versions indicated above under the names `original.py` and `verify-split.py`. All other build scripts are from the parent. Two empty static archives supply unused link flags. The suite itself writes all test sources. Set `order.txt` to the label without a newline, for example `printf %s run10a >order.txt`. Run `python3 -IBS measure.py >results.jsonl 2>errors.log`. Start a fresh guest per label. Pilot `run00a` uses four CPUs. Use `run10a`, `run10b`, `run11a` and `run11b` for four CPUs and `run20a` through `run21b` for eight. Preserve the guest labels so the first scorer can validate placement. The independent scorer pins this study's original pilot and manifest.

In each guest, one quartet runs entirely on the parent and another compares the proposed option with the parent. Alternate ABBA and BAAB and reverse block order. Take the mean for each side of a quartet and then the median percentage saved over four quartets. An A/A comparison uses the same positions with stock in every position. Process-tree PSS comes from the separate pilot and can miss brief peaks. No memory sampling or Python profiling during paired comparisons.


## Results

| Virtual CPUs | Stock | Opt-in | Median paired reduction | ABBA / BAAB | Largest absolute unchanged | Child CPU change |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 36.727 s | 33.477 s | 8.91% | 8.83% / 8.94% | 0.29% | +0.61% |
| 8 | 36.570 s | 32.877 s | 10.14% | 10.14% / 10.10% | 0.24% | +0.83% |

All four paired comparisons won at each CPU count. The table gives medians of two-run means. The percent columns summarize the paired ratios, so they need not equal ratios of the displayed times. Each of 64 complete timed commands passed the same checks, with identical success lines and counts. The pilot's three transcripts agreed after normalization. The process tree's sampled peak proportional memory was 597 MiB on the parent, 594 MiB on the serial candidate and 859 MiB with the option. The maximum interval between samples was 38 ms rounded up. These memory observations are from one pilot per variant. Budget for overlapping compiler processes and continue to use the serial default on constrained hosts.

An earlier prototype allowed stderr from standalone inspection tools to bypass the ordered joins. Its timings are excluded. With the revised code, the worker sends captured messages to stderr when the caller reaches that check. It waits for any running task before cleanup. It cannot terminate a hung external tool.
