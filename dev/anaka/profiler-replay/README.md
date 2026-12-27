# SQLite profiler replay

The candidate reads intervals from the cursor and discards earlier rows when a larger or equally large positive gap supersedes them. It also indexes tuple fields directly. Six of seven synthetic reports cleared the wall-time rule. Four cleared the peak-memory rule. These results cover the full reporting CLI on Linux AArch64 with Python 3.12.3 and SQLite 3.45.1.

Run `python3 -IB replay.py` for paired savings or add `--json` for every delta and range. Only the Python standard library is needed. Exit 0 means the recorded measurements replayed successfully. Each row below shows the range across scored pairs, relative to A. A negative saving means B used more.

| Report | Wall time saved | Peak RSS saved |
| --- | ---: | ---: |
| top | 21.66–25.71% | 65.97–66.06% |
| joint | 6.76–10.82% | −0.094 to −0.085% |
| unique | 17.85–22.58% | 53.77–53.79% |
| seq | 1.74–6.00% (unresolved) | −0.094 to −0.088% |
| contiguous | 21.32–23.58% | 0.72–0.77% |
| equal | 28.27–29.54% | 88.14–88.15% |
| late | 28.21–30.47% | 88.06% |

The smaller sequence saving was 8.33 ms, below B’s 13.12 ms repeat range. With contiguous coverage, all 400,000 rows remain live. Peak memory changed by less than 1%. Generalizing the large savings from the gap-heavy fixtures to other distributions would be misleading.

## Measurements and decisions

`evidence.json` retains every duration and peak in run order, including warmups. It includes SHA-256 digests of the drivers, receipts, databases and combined output. All 66 processes exited successfully and output bytes agreed within each report. Both drivers passed the 14 existing tests. The three gap controls also matched independently calculated reports. The replay checks the evidence digest and recomputes the timing and RSS decisions.

Each report starts with unscored AB warmups, then ABBA BAAB except for seq, which uses ABBA. Compare adjacent scored pairs in either order. A speed pass requires at least 1% less wall time in every pair and each absolute saving in ns must exceed both within-arm ranges (maximum minus minimum). A regression requires more than 1% slower in every pair beyond both ranges. The memory rule independently requires at least 15% less peak RSS in every pair.

For o22, stop the sweep if the first scored pair saves less than 1% on top or slows by more than 5% on joint, unique or seq. For o24, stop each control independently if its first pair saves less than 1%. All seven sets completed.

## Recreate the inputs and reports

In an empty working directory, place the baseline `prof.py` from `b9894dd3` as `A.py`, the candidate as `B.py` and the supplied `fixtures.py`. Match the two driver hashes in the evidence. Run `python3 -IB fixtures.py` once to create five SQLite files. The generator refuses existing files. Database file hashes can vary with the SQLite build.

Set `LC_ALL=C` and `PYTHONHASHSEED=0`. For each line run a fresh process in the order above, setting `arm` to A or B. The first four reports form o22 and the last three form o24.

```sh
python3 -B -s "${arm}.py" input-400000.sqlite
python3 -B -s "${arm}.py" input-400000.sqlite --joint example_operation_000003_variant example_operation_000005_variant --window-ns 520000000000 521000000000
python3 -B -s "${arm}.py" input-150000.sqlite
python3 -B -s "${arm}.py" input-400000.sqlite --seq example_operation_000007_variant 30
python3 -B -s "${arm}.py" input-contiguous.sqlite
python3 -B -s "${arm}.py" input-equal.sqlite
python3 -B -s "${arm}.py" input-late.sqlite
```

The original harness redirected stdout and stderr to one fresh regular file per process. It used `time.monotonic_ns()` around `os.posix_spawn` through `os.wait4`, taking `ru_maxrss` in KiB from the returned child usage. Generation, input and output hashing were outside the timer.

The numbered files use four regions with overlapping intervals, 64 recurring names or 150,000 distinct names. Each other file contains 100,000 blocks, each with one interval covering three shorter ones. The contiguous file has no gaps. The equal file has 12,499 gaps of 30 µs, so the last tie selects 32 rows. The late file adds 12 ms to the gap before the last 128 rows, followed by three smaller gaps.
