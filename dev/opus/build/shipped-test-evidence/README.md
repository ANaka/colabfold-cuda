# Shipped compiler regression suite, serial and parallel

The same [3dc910bf test runner](https://github.com/sokrypton/colabfold-cuda/blob/3dc910bfd1baa21eefc01dfd0507adccb13e7ca0/dev/opus/build/verify-split.py) and six helper scripts run in both arms. Only B adds `--parallel`. This measures the combined effect of the shipped schedule directly. All inputs are generated arithmetic. No GPU or compiled program execution.

| vCPUs | Serial → parallel | Paired time saved | Worst absolute A/A | Child CPU |
|---|---:|---:|---:|---:|
| 4 | 36.72 → 26.86 s | 26.83% | 0.73% | +1.40% |
| 8 | 36.62 → 25.90 s | 29.27% | 0.21% | +1.79% |
| 2 | Stopped on error | Unscored | | |

The four- and eight-vCPU groups passed all 64 timed commands. All eight paired quartets saved time. In two separate four-vCPU pilots, sampled peak process-tree proportional memory rose from 594–622 MiB serial to 812–835 MiB parallel. Samples were up to 36.1 ms apart and can miss short peaks. The serial default uses less memory on this host.

## Incomplete two-vCPU comparison

After two complete guests and a further successful serial call, the next [parallel invocation failed in the generated cast build](landed37/run31a/errors.log) inside `check_overlap_names`. The outer timing driver retained only the last 1,500 stderr bytes. The exception identifies the failed command but the preceding compiler diagnostic is truncated. Its cause is unknown. All observations are retained, including the incomplete third guest. No fourth guest was run and no replacement timings were collected.

In a separate diagnostic, the [isolated cast case](diagnose39/measure.py) completed 256 fresh builds and replays in 128 pairs, preceded by a four-build pilot. The commands use separate slots and the same read-only reference. A [second diagnostic](diag40/PLAN.md) wraps the suite's command helper to capture local compiler logs on failure before cleanup. A pilot and 20 more full parallel suites completed on two vCPUs. These checks are excluded from timing and do not establish a fix.

## Check the records offline

From this folder with Python 3.10 or newer, use the following commands. The scorer reads the seven source files from the containing folder. Omit `--scripts ..` if working with just this evidence directory.

```sh
shasum -a 256 -c SHA256SUMS
python3 -IBS landed37/score.py landed37/run1??/results.jsonl
python3 -IBS landed37/score.py landed37/run2??/results.jsonl
python3 -IBS independent/score-landed37/test_text.py
python3 -IBS independent/score-landed37/replay.py full4 --record notes/verified1041.json --scripts ..
python3 -IBS independent/score-landed37/replay.py full8 --record notes/verified1041.json --scripts ..
python3 -IBS review_stop.py
```

The [plan](landed37/PLAN.md) specifies the order, counts and decision rule. Each guest has an A/A block and an A/B block with two calls per nominal arm. Use the mean of those two calls, then the median percentage across matched blocks. The two time columns report medians separately. The [second scorer](independent/score-landed37/README.md) checks the exact order, counts, status, summary hashes and normalized pilot reports. The [Git record](notes/verified1041.json) contains the seven source hashes and six independent patch application orders on the actual integration parent.

## Reproducing the comparison

The [driver](landed37/measure.py) ran in fresh offline Linux ARM64 guests with four GiB RAM, CPython 3.12, GCC 13.3, GNU binutils 2.42 and CUDA 13.0. It creates empty archives for two unused link flags. Supply the Python files in the [manifest](landed37/run00a/manifest.txt) in a fresh working directory, with the tools and libraries on the paths in the [startup script](landed37/start.sh). Use a label without a newline, for example `printf %s run00a >order.txt`. Run `python3 -IBS measure.py >results.jsonl 2>errors.log`. Preserve the full underlying error output separately for diagnosis if a command fails.

The pilots `run00a` and `run00b` use four vCPUs. The timed groups use labels `run10a` through `run11b` for four vCPUs, `run20a` through `run21b` for eight and `run30a` through `run31b` for two. Stop a group on error. Keep new runs separate from the archived observations.
