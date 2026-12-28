# Staging read controls

Pass trusted baseline and candidate scripts in that order. The test uses the Python standard library on POSIX and creates temporary files under the test directory.

```sh
python3 -IBS -W error check_size.py BASELINE/warp-stage.py CANDIDATE/warp-stage.py
```

Both helpers passed on CPython 3.10.9, 3.11.17, 3.12.15, 3.13.17 and 3.14.9. [Results](results.log) include input hashes.

The test extracts only `require` and `read_file`. A wrapper records each Python read request and the returned length. It checks one read per allowed file, file closure, exact bytes and exact exception messages.

| 15 ordinary binary files, 0 through 1,048,579 bytes | Baseline | Candidate |
|---|---:|---:|
| Sum of requested maxima in bytes | 1,006,632,975 | 1,282,643 |
| Sum of bytes returned | 1,282,628 | 1,282,628 |

Each candidate request allows one byte beyond the observed length. Seven independent cases grow or shrink the file after the length lookup and before the read. Both versions report the same size error for each. Five length-only mocks test success and length changes at 64 MiB minus one byte, and rejection before opening at 64 MiB or larger.

These sums describe arguments to buffered reads. They do not establish physical I/O volume, allocation sizes, memory peaks or elapsed time. Tests assume ordinary local regular files with stable contents by the instant the read starts. They make no claims about changes during the read or same-size edits.
