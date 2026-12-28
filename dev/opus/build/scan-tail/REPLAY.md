# Inspecting the compiler timeline

These independent diagnostic patches apply to the two schedulers, respectively. Use only the one matching the tree. Neither is part of #946.

| Scheduler | Single diagnostic commit |
|---|---|
| With #946, including the identical `warp-split.py` in 5c4ce7f3 | [0efc5bf2](https://github.com/ANaka/colabfold-cuda/commit/0efc5bf2eea6936f5a8be7f94391314053adf959) |
| Before #946 | [52bda03b](https://github.com/ANaka/colabfold-cuda/commit/52bda03bb447d52aac975f4566937c53b78f2e21) |

For an already authorized compiler test in a separate checkout with the corresponding patch applied, set the environment variable `WARP_SCAN_TAIL=1` on that command and retain stdout. Use one successful build per log. The number of sides excludes the main part. Example verifier commands for a 24-side configuration are below.

```sh
python3 -IBS check_tail.py new.log --sides 24
python3 -IBS check_tail.py old.log --sides 24 --barrier
python3 -IBS check_tail.py disabled.log --off
```

Do not accept a measurement from a failed command. The timing line is emitted after the pool joins and before writing the new pin file or linking. Require a successful process exit and final audit as usual. The verifier checks all attempts and requires the last to have zero new pins. Print and check each retry separately.

Each timing line starts with `WARP_SCAN_TAIL ` followed by a JSON object containing monotonic nanoseconds from one process.

* `compile_ns` maps each producer ID to the observed compiler wrapper return after the success check and a second stamp after bookkeeping, including preservation of part-zero files and the progress print. The provisional path can lag actual process exit by a 100 ms poll interval or more if descheduled. These are observations in the parent. Scope is split parts only.
* `scan_ns` covers each entire scan through report writing. It excludes discovery probes. Discarded provisional compiles never supply timestamps. `ready` identifies accepted provisional compiles, whose scans wait for all producers in this revision. A retry has fresh scan intervals even for sides that need no new compilation.
* `tail_ms` is zero if all scans have ended by the latest observed compiler return. Otherwise it is the time to the last scan completion. The verifier also computes the union of scan intervals clipped to that window, the gaps and the same quantities after bookkeeping. Active time includes waiting on the disassembler and filesystem. It is a wall interval, and gives no separate CPU or report-write cost.
* `joined_ns` follows pool shutdown. The residual is time since the later of compiler callback bookkeeping and scan completion. That excludes downstream checks and link work.

## Replaying the synthetic study

Python 3.10+ with assertions enabled, from this directory. These commands run no compiler or device code.

```sh
python3 -IBS test_tail.py
python3 -IBS score.py run00b/results.jsonl run01a/results.jsonl run01b/results.jsonl
```

To collect new results, use a fresh 4-vCPU Linux guest for each label with 4 GiB RAM, nvcc 13.0.88, cuobjdump 13.0.85, GNU binutils 2.42 and g++ 13.3 or equivalent. The stored data used ARM64 Linux with Python 3.12.3. Put the toolkit on PATH with its libraries available. Empty temporary archives satisfy two unused link flags. All inputs are generated integer arithmetic. No generated executable is run.

In a checkout containing both listed commits, use this directory as the starting point. Use `run00b` for the profile and `run01a` and `run01b` for the separate timing runs. Transfer each results file to a directory named for its label.

```sh
work=$(mktemp -d)
cp measure.py slots.py observe.py ../warp-{pins,split,stage,quick}.py ../verify-split.py ../export-family.py "$work/"
git show 52bda03b:dev/opus/build/warp-split.py > "$work/original.py"
cd "$work"
printf run00b > order.txt
LC_ALL=C python3 -IBS measure.py > results.jsonl
```

The trace controls first run both schedulers with the variable absent, then wrap the compiler and scan functions with a Python profile callback. They verify per-part dependency, probe and ordinary event counts, retry and discard behavior, stamps inside compiler callbacks, complete coverage of scan callbacks and unchanged instruction, ownership and resource results. The timing runs use the opt-in stamps without profile callbacks.
