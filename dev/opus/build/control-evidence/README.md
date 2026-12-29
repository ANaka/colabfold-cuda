# Scheduling two compiler test builds earlier

The [parent](https://github.com/sokrypton/colabfold-cuda/commit/abf2e9b10fa672d28e10d03324e9c0649b9adf9a) and [candidate](https://github.com/ANaka/colabfold-cuda/commit/0236062f6f2d1413f376ae24e26695b923aad05d) both run `verify-split.py --parallel`. This measures the additional benefit of reusing the existing worker. The suite compiles and inspects generated arithmetic and never runs the resulting programs.

| Virtual CPUs | Parent → candidate | Paired median time saved | Worst absolute A/A | Child CPU change |
|---|---:|---:|---:|---:|
| 4 | 30.06 → 26.92 s | 10.56% | 0.18% | +0.47% |
| 8 | 29.22 → 25.93 s | 11.34% | 0.20% | +0.33% |

All eight paired comparisons saved time. Each timing covers the complete command. Each pair of times in the table shows the two medians of quartet means. The paired percentage uses the median of the within-quartet percentages. All 64 commands completed with the expected eight success lines and six exercise counts. Timings include any run where the previous worker had not finished and the one-job control ran in the foreground. The logs do not record how often this happened.

The separate four-CPU pilot sampled peak process-tree proportional memory of 1,020 MiB on the parallel parent, 612 MiB on the serial candidate and 829 MiB on the parallel candidate. One run per arm, with gaps up to 36 ms between samples, cannot establish a memory reduction. Use serial when memory is tight.

## Check the saved data offline

From this folder using Python 3.10 or newer, run the following commands. The scorers need no compiler, network or Git history.

```sh
shasum -a 256 -c SHA256SUMS
python3 -IBS lab35/score.py lab35/run1??/results.jsonl
python3 -IBS lab35/score.py lab35/run2??/results.jsonl
python3 -IBS independent/score-lab35/test_text.py
python3 -IBS independent/score-lab35/replay.py full4
python3 -IBS independent/score-lab35/replay.py full8
python3 -IBS review_bridge.py
```

The [second scorer](independent/score-lab35/README.md) checks the command and tool hashes, execution order and exercise counts, plus the normalized pilot transcripts. The pilot retains the equivalence pattern across 41 image digests. Each fresh timed command stores status, elapsed time, child CPU, stdout and stderr digests, ordered summary hashes and counts. Only the pilot and compatibility checks retain full transcripts.

The [eight isolated scheduler tests](independent/smoke35/README.md) also verify both outcomes of the worker completion check, diagnostic streams, error priority, interrupts and cleanup. Run with both test scripts available and this folder writable.

```sh
git show abf2e9b10fa672d28e10d03324e9c0649b9adf9a:dev/opus/build/verify-split.py > original.py
python3 -IBS -W error independent/smoke35/test_controls.py ../verify-split.py original.py
```

## Compatibility

[Orders and hashes](bridge35/orders.json) cover all subsets and orderings of these three changes on abf2e9b1. Every ordering of a given subset produces the same Git tree. The [ten transcripts](bridge35/run00a/results.jsonl) cover every subset in parallel mode and both endpoints in serial mode. The offline checker verifies the recorded tree agreement and script hashes and compares normalized output with the pilot.

| Key | Change |
|---|---|
| D | [#996](https://github.com/sokrypton/colabfold-cuda/pull/996) at c92c2b18 |
| P | [#1010](https://github.com/sokrypton/colabfold-cuda/pull/1010) at 84714aa3 |
| C | This schedule at 0236062f |

## Repeat the timing study

Use [the plan](lab35/PLAN.md) and [driver](lab35/measure.py) in a disposable offline Linux ARM64 guest. The study used four GiB of RAM, Python 3.12, GCC 13.3, binutils 2.42 and CUDA 13.0. No VM or tool binaries are distributed here. The [guest startup script](lab35/start.sh) records the paths and environment. Supply the files listed in the [pilot manifest](lab35/run00a/manifest.txt) in a fresh working directory. Use the parent suite as `original.py`, the candidate suite as `verify-split.py`, and the other six scripts from the parent. The driver creates empty archives for two unused link flags.

Set a guest label without a newline, for example `printf %s run10a > order.txt`. Run `python3 -IBS measure.py > results.jsonl 2> errors.log`. Use four CPUs for the pilot `run00a` and four timed guests `run10a`, `run10b`, `run11a`, `run11b`. Only after four CPUs pass, repeat on eight CPUs with `run20a` through `run21b`. Each guest runs a same-build quartet and a parent/candidate quartet. The two pairs of guests reverse the order of these blocks.
