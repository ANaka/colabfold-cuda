# Scanning four cuobjdump pipes

[Change under test](../warp-split.py) · [Parent](https://github.com/sokrypton/colabfold-cuda/blob/2223d14d2b5c54536e68ab26dc00dd0f6256b57b/dev/opus/build/warp-split.py#L336-L364)

A stands for the current scanner, B for the version with single-byte guards. For each thread count, both sessions include eight A/A and eight A/B quartets, alternating ABBA with BAAB. Each arm gets the mean of its two calls. A saving is `100 × (1 − B/A)`. Each reported value is a median of the paired percentages. No cross-session ratios or filtered samples.

| Linux session | Threads | A/B wall saving | ABBA | BAAB | Largest absolute A/A wall shift | Parent CPU saving |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6.28% | 4.62% | 6.76% | 1.7% | 62.96% |
| 2 | 1 | 6.45% | 5.77% | 7.23% | 1.6% | 63.62% |
| 1 | 4 | 17.63% | 17.95% | 17.03% | 1.4% | 45.28% |
| 2 | 4 | 19.49% | 19.70% | 18.21% | 2.4% | 50.18% |

Linux x86-64, CPython 3.12.1, CUDA 13.0, cuobjdump 13.0.85. Both runs used the same generated 64-function cubin with 65,536 FFMA instructions. The disassembly contained 134,468 lines and 12,886,233 bytes. 32 functions referenced a tracked constant bank. Each launch starts a new process per worker. All workers read hard links to one warm synthetic file. Real splits can differ in object size, marker density and which other processes are running.

## Replay

```sh
python3 score.py first.jsonl
python3 score.py second.jsonl
```

Each line beginning with `row` after JSON decoding contains the round, thread count, comparison (A for A/A, B for A/B), order and four triples. The triples contain wall, parent CPU and summed child CPU time in ms. The scorer prints separate arm medians, overall paired percent, each order's percent and the range of individual paired percentages.

The timed operation starts before submitting tasks to the pool and ends after collecting all results. It includes starting cuobjdump, reading the pipes, checking owners, waiting and writing reports. Each return value, error log and report is checked outside timing. The clock excludes PTX generation, assembly and the rest of the build.

## Rerun on a CUDA toolkit host

Use a new empty directory for generated files. No GPU or application inputs are needed. The two scan functions differ from their sources only in name. The saved benchmark source omits one trailing blank line.

```sh
src="$PWD"
run_dir=$(mktemp -d)
(cd "$run_dir" && python3 -IB "$src/fixture.py" > run.jsonl)
python3 score.py "$run_dir/run.jsonl"
```

For the parser-only tests, run `python3 -IB mock/verify.py`. The `mock` directory contains a separate in-memory experiment and raw output from CPython 3.10–3.14 on arm64 macOS. Each version checked 2,128 synthetic cases, including malformed lines, unsuccessful producers, extra symbols and both markers on one line. On an artificial stream with the two delimiters on every line and no markers, the Python 3.10 median CPU cost rose about 2%, with overlapping timing ranges.
