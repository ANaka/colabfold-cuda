# What does the optional compiler test schedule save?

Both commands use exactly the same [b4ca5f96 suite](https://github.com/sokrypton/colabfold-cuda/blob/b4ca5f9667a508aa28415a9dd3a71dd15215b4f5/dev/opus/build/verify-split.py). A runs with default serial scheduling. B adds `--parallel`. Both include #1007 and #1021. This measures the combined effect of enabling the option directly. The tests compile and inspect arithmetic fixtures and never execute the resulting programs.

| vCPUs | Serial → parallel | Median time saved | Worst absolute A/A | Child CPU change |
|---|---:|---:|---:|---:|
| 4 | 36.88 → 30.07 s | 18.48% | 0.22% | +0.66% |
| 8 | 36.52 → 29.13 s | 20.23% | 0.29% | +1.37% |

All eight paired quartets saved time. All 64 timed commands passed with matching success lines and exercise counts. Each timed guest uses four commands on the default schedule as a control and four comparing the two schedules. Compare the mean of each side in its quartet. Report the median percentage saved across the four guests at each CPU count, separately from the median times.

**Memory matters.** In the [two separate pilot guests](independent/score-latest29/PILOT.md) sampled peak process-tree PSS ranged from 586 to 629 MiB serial and 876 to 952 MiB parallel. Sampling can miss short peaks. Use serial on constrained hosts. Both pilots' normalized stdout and stderr matched the prior reference in both orders. These figures concern only this regression command on one host. The study makes no prediction about other commands, machines or application performance.

## Verify offline

From this directory, use Python 3.10+ with the standard library. No GPU, network, compiler or application checkout is needed. The independent scorer can also check all seven scripts in the parent directory against the study manifest.

```sh
shasum -a 256 -c SHA256SUMS
python3 -IBS latest29/score.py latest29/run1??/results.jsonl
python3 -IBS latest29/score.py latest29/run2??/results.jsonl
python3 -IBS independent/score-latest29/test_text.py
python3 -IBS independent/score-latest29/replay.py full4 --scripts ..
python3 -IBS independent/score-latest29/replay.py full8 --scripts ..
```

[Thresholds and test order](latest29/PLAN.md) · [Reader and normalization details](independent/score-latest29/README.md) · [Measurement driver](latest29/measure.py).

## Environment and repeat measurements

These data came from offline Linux ARM64 guests with four GiB of memory, CPython 3.12, GCC 13.3, GNU binutils 2.42 and CUDA 13.0. The [startup script](latest29/start.sh) shows the guest paths. The driver runs fresh Python commands using `-IBS` for isolation and supplies empty static archives for two unused link flags.

For a fresh series, use one clean temporary directory per guest. Supply the Python files in the [manifest](latest29/run00a/manifest.txt). Set the label without a newline, for example `printf %s run00a >order.txt`. Run `python3 -IBS measure.py >results.jsonl 2>errors.log` with the tools on PATH and their libraries on LD_LIBRARY_PATH. Use `run00a` and `run00b` for the memory pilots on four vCPUs. Use `run10a` through `run11b` for the four timed guests at four vCPUs and `run20a` through `run21b` at eight. Save each guest's output under its label. The first scorer works on a new series with the same script hashes. The independent reader additionally checks the pinned tool versions, normalized pilot outputs and exact manifests.
