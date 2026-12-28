# Read-size cutoff checks

Pass trusted baseline and candidate scripts in that order. The test uses the Python standard library on POSIX and temporary files under the test folder.

```sh
python3 -IBS -W error check_size.py BASELINE/warp-stage.py CANDIDATE/warp-stage.py
```

Both helpers passed 47 cases each on CPython 3.10.9, 3.11.17, 3.12.15, 3.13.17 and 3.14.9. [Results](results.log) include the source hashes. The test extracts only `require` and `read_file`.

A wrapper records the argument and returned byte count of each Python buffered read. Every stable file must return the original bytes in one call. The table sums the maximum byte counts requested across the selected cases.

| Initial file size | Cases | Baseline requested | Candidate requested | Returned by each |
|---|---:|---:|---:|---:|
| Below 128 KiB | 17 | 1,140,850,705 | 623,183 | 623,166 |
| 128 KiB and up | 6 | 402,653,190 | 402,653,190 | 1,839,110 |

The candidate requests one byte for an empty file, 131,072 for a file one byte below the cutoff, and 67,108,865 at the cutoff and above.

* Fifteen controlled size changes complete before the read. Growth and shrinkage include files starting below, at and above the cutoff and edits crossing it. Each case checks that the initial size determines the read limit and that both helpers report the same size error.
* Four simulated read exceptions on empty, 131,071-byte, 131,072-byte and 131,073-byte files must propagate. The test checks descriptor lifetime on every real read, including closure on success, size errors and read exceptions.
* Five length-only mocks cover the exclusive 64 MiB upper bound and length changes immediately below it.

Read arguments do not measure physical I/O, actual allocations, peak memory or elapsed time. The sample sizes are boundary probes. They establish no performance estimate for any file mix. The real-file checks assume ordinary local regular files and deterministic edits. They do not cover changes during a read or same-size edits.
