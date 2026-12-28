# Running independent retry checks earlier

The comparison uses [7e211278](https://github.com/sokrypton/colabfold-cuda/commit/7e211278a8c9aaa237c2d22d3b52c41f8b8fde2a) and [47ceb07b](https://github.com/ANaka/colabfold-cuda/commit/47ceb07b3acd9e7be7515e0c21a158b72a2389ab). Both timed arms use `--parallel`. The [plan](look23/PLAN.md) sets the workloads and decision rule. A separate pilot includes serial operation. The suite builds and inspects arithmetic fixtures on a CPU. It never runs the produced programs.

## Verify the measurements

Use a writable copy of this folder with Python 3.10 or newer. The independent checker writes JSON summaries next to its own source.

```sh
shasum -a 256 -c SHA256SUMS
python3 -IBS look23/score.py look23/run1??/results.jsonl
python3 -IBS look23/score.py look23/run2??/results.jsonl
python3 -IBS independent/score-look23/test_text.py
python3 -IBS independent/score-look23/replay.py full4
python3 -IBS independent/score-look23/replay.py full8
```

The [six scheduler tests](independent/smoke23/README.md) require both versions of the test script but no compiler. From a checkout with both revisions available, run these commands from this folder.

```sh
git show 7e211278a8c9aaa237c2d22d3b52c41f8b8fde2a:dev/opus/build/verify-split.py > original.py
python3 -IBS -W error independent/smoke23/test_ahead.py ../verify-split.py original.py
```

Each fresh timed command records status, elapsed time, waited child CPU, stdout and stderr hashes, eight ordered success hashes and six exercise counts. The separate pilot retains complete transcripts. For comparison, the independent checker replaces temporary roots and timings, sorts adjacent completion lines of the same type and preserves the equality pattern across all 41 image hashes. Compiler outputs may differ between builds. The suite checks the required instructions and artifacts on every invocation.

## Reproduce the experiment

The [driver](look23/measure.py) ran in a disposable offline Linux ARM64 guest with four GiB, Python 3.12, GCC 13.3, GNU binutils 2.42 and CUDA 13.0. Both variants use the same tools. The [startup script](look23/start.sh) documents the guest paths. It assumes a guest with no network interface or host mount. No compiler binaries or VM are included.

Use a fresh temporary working directory. Supply the Python files from the [manifest](look23/run00a/manifest.txt). Use the parent's suite as `original.py` and the candidate as `verify-split.py`. All other build scripts come from the parent. The driver creates two empty archives for unused link flags. Set the run label without a newline, for example `printf %s run10a >order.txt`. Run `python3 -IBS measure.py >results.jsonl 2>errors.log` with tools and libraries on the paths shown in the startup script. Keep the pilot separate. It samples the suite process tree at roughly 25 ms intervals and can miss short peaks.

Use four vCPUs for `run00a`, the pilot, and for `run10a`, `run10b`, `run11a`, `run11b`. Repeat the four timed guests as `run20a` through `run21b` with eight vCPUs. Each timed guest runs two quartets. One is a same-build comparison with the parent in all positions. The other compares parent and candidate. Both use ABBA or BAAB order. Reverse the order of the two quartets in the second pair of guests. Compute the paired percentage saved from the mean for each side within a quartet. Report the median of those percentages separately from the median times. Use the first scorer with the new data in the corresponding folders. The independent checker pins the tool versions, measurement files and prior normalized report.

## Interpreting failures

Parallel retries share the existing one-worker limit and its private source tree. Only one retry can be pending. The main thread performs the replays, file checks, fresh controls and instruction comparisons in the original order. A child status failure in one of the three retry builds now appears on stderr at its join in parallel mode. Serial diagnostics remain on stdout. An earlier foreground failure retains priority and cleanup waits for the worker. This cannot terminate a hung compiler.

## Observations

| vCPUs | Earlier parallel → proposed parallel | Median time saved | Worst absolute A/A | Child CPU change |
|---|---:|---:|---:|---:|
| 4 | 33.67 → 30.13 s | 10.28% | 0.62% | +0.57% |
| 8 | 32.99 → 29.28 s | 11.15% | 0.50% | +0.63% |

The proposed schedule saved elapsed time in all eight paired quartets. All 64 timed commands passed with matching success lines and exercise counts. Full normalized pilot transcripts matched. The sampled peak proportional memory was 858 MiB for the shipped parallel option, 594 MiB for candidate serial and 805 MiB for candidate parallel. The longest sample gap rounded up to 37 ms. Single pilot samples cannot establish a memory improvement. Use the default serial schedule on constrained hosts.
