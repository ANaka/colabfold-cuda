# Small-file staging results

[Parent 7e211278](https://github.com/sokrypton/colabfold-cuda/commit/7e211278a8c9aaa237c2d22d3b52c41f8b8fde2a) and [candidate ada54715](https://github.com/ANaka/colabfold-cuda/commit/ada5471575234d5728334c4375a7ac63ee3ebfc4). All measurements cover the complete standalone `warp-stage.py` command on generated files. No build, application, executable or GPU ran in these comparisons.

| Primary input | Median time A → B | Paired time saved | Worst absolute A/A | Peak traced allocation A → B |
|---|---:|---:|---:|---:|
| 256 mixed files | 45.98 → 41.13 ms | 10.56% | 1.79% | 78.20 → 14.20 MiB |
| 1,024 small files | 127.70 → 109.03 ms | 14.69% | 1.86% | 72.60 → 8.60 MiB |

[All ten layouts and CPU results](independent/score-size27/RESULTS.md) · [First study](stage27/PLAN.md) · [Further checks](edges27/PLAN.md) · [Boundary tests](independent/size27/README.md). Each primary won 8/8. The large, at-or-above-cutoff and largest layouts stayed within same-build variation. The allocation figures are separate `tracemalloc` observations. Physical memory use and disk traffic were not measured.

## Check the saved data

Use Python 3.10 or newer, from this directory. Only the standard library is needed. The independent scorer reconstructs expected synthetic inputs, JSON reports, errors and tree digests and verifies the timed and unchanged placements.

```sh
shasum -a 256 -c SHA256SUMS
python3 -IBS stage27/score.py
python3 -IBS edges27/score.py
python3 -IBS independent/score-size27/replay.py both --root .
python3 -IBS independent/score-size27/test_text.py --root .
```

From a checkout with both revisions, run the read controls locally on POSIX. They cover zero length, the 128 KiB transition, the existing maximum, growth and shrinkage before reading, read errors, identical returned bytes, diagnostics and descriptor closure.

```sh
git show 7e211278a8c9aaa237c2d22d3b52c41f8b8fde2a:dev/opus/build/warp-stage.py > A.py
python3 -IBS -W error independent/size27/check_size.py A.py ../warp-stage.py
```

## Why limit this to small inputs?

The first two attempts altered large reads too. Both cleared their original numerical thresholds but the repeated losses on large files led me to set them aside.

* [Size plus one for every file](read25.patch) lost all eight large-file comparisons with a median 2.61% slowdown. [First plan](stage25/PLAN.md) and raw logs under `stage25`.
* [Exact length and an extra EOF read](exact26.patch) lost seven with a median 4.45% slowdown. [Second plan](stage26/PLAN.md) and raw logs under `stage26`.

Run `python3 -IBS stage25/score.py` and `python3 -IBS stage26/score.py` to check them separately. Apply either patch to a fresh copy of the parent for its corresponding size controls. The proposed change retains the original read size from 128 KiB upward. That cutoff is a conservative choice for these inputs. The trials do not establish an optimal threshold on other platforms.

## Collect new data

Run in an isolated temporary directory with a single CPU, enough free space for generated files and the same interpreter for both arms. These trials used an offline ARM64 Linux guest, two GiB of memory and Python 3.12. The machine-specific VM files are excluded. Each driver generates the fixtures, uses non-executable placeholder bytes for the copied object, checks every output and deletes only its own temporary data.

For each of `stage27` and `edges27`, copy its `measure.py` and the two staging helpers named `A.py` and `B.py` to a fresh working directory. Set `printf %s run10a >order.txt` and run `python3 -IBS measure.py >results.jsonl 2>errors.log`. For the two timed guests use `run11a` and `run11b` in place of `run10a`. The [startup script](stage27/start.sh) documents the original guest layout. To use `score.py` with new data, keep the study directory structure and supply the corresponding manifests with alphabetically sorted SHA-256 entries for `A.py`, `B.py`, `measure.py`, `order.txt` and `start.sh`. The independent scorer validates the original captured logs only.
