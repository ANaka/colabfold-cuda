# Compiler IR digest replay

Batching the normalization and hashing of a saved compiler intermediate reduced digest time by **49.33–50.21%** in the trial with isolated preparation. The paired reads produced identical normalized digests. The timer covered only `normalized_gpu_sha256`. These results do not measure whole-build time.

Run `python3 replay.py` with the adjacent `evidence.json`. Only the Python standard library is needed. Exit 0 means both timing comparisons and the isolated memory comparison passed. Exit 1 means a comparison failed. Exit 2 means missing or invalid evidence.

## Method

A used `warp-split.py` at `6086b4d6`. B batched complete records and checked the open file’s size and modification time before and after reading. The full driver SHA-256 values are in `replay.py` and each data row.

Both trials read identical 771,010,560-byte files with 12,887,969 LF delimiters and one unterminated final record. The three raw digests per trial cover the saved copy at preparation and before and after the reads. The original compiler output and saved copy were compared during preparation. Two earlier setups stopped before timing due to memory exhaustion and a missing temporary file after compiler termination.

Each trial used fresh Python 3.12.3 readers. AB warmups preceded ABBA BAAB. Times are monotonic nanoseconds relative to the first read in each trial. Every adjacent scored pair must save at least 1% of A’s time and more than both within-arm ranges.

The **inline** trial saved 48.11–49.92%. Preparation ran in the launcher. All five B peaks read exactly 2,137,792 KiB, so the replay excludes that trial’s memory figures. In **isolated**, a separate preparer exited first. Post-read `ru_maxrss` and Linux `VmHWM` agreed for all ten readers. B’s process peak must be lower in every scored pair. Scored peaks were 34,352–34,420 KiB for B and 2,137,240–2,138,492 KiB for A, including interpreter startup and imports.

The replay checks the recorded values and file checksum. It cannot regenerate the omitted compiler output or independently authenticate the original runs.
