# Staging exact-read and EOF controls

Pass trusted baseline and candidate scripts in that order. The test uses the Python standard library on POSIX and creates temporary files under the test directory.

```sh
python3 -IBS -W error check_size.py BASELINE/warp-stage.py CANDIDATE/warp-stage.py
```

Both helpers passed on CPython 3.10.9, 3.11.17, 3.12.15, 3.13.17 and 3.14.9. [Results](results.log) include input hashes.

The test extracts only `require` and `read_file`. A wrapper records Python read requests and returned lengths. It verifies exact file contents, exact exception messages and an open descriptor throughout each read. It checks that the descriptor closes on success, size errors and simulated read exceptions.

* Fifteen stable binary files from 0 to 1,048,579 bytes return identical bytes on both sides. The candidate always requests the initial size followed by one byte which returns an empty result at EOF. This includes the sequence `read(0)`, `read(1)` for empty files.
* Seven real growth or shrink cases complete a size change before the first read. A short first read prevents the second read. Growth returns one byte on the second read even when the file started empty. Both versions raise the same size error.
* Five length-only mocks cover the exclusive 64 MiB upper bound and size changes just below it. Two candidate-only tests grow a file between the two reads, starting at 0 and 8192 bytes. Both detect growth. Simulated read errors propagate from each possible read position.
* Across the 15 stable cases, the sum of requested byte limits fell from 1,006,632,975 to 1,282,643 for the same 1,282,628 returned bytes. The candidate issues 30 Python read calls, the baseline 15.

These are buffered read arguments. The test says nothing about physical I/O, syscall counts, allocation sizes, peak memory or elapsed time. Deterministic edits assume ordinary local files. They do not model changes during an individual read or same-size edits.
