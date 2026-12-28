# Reader count measurements

## Replay without a GPU or compiler

Use Python 3.10 or newer and keep assertions on. From this directory in the evidence checkout.

```sh
python3 -IBS score.py run03a/results.jsonl run03b/results.jsonl
python3 -IBS counts/score.py counts/run00b/results.jsonl counts/run01a/results.jsonl counts/run01b/results.jsonl
```

The first command scores only the direct versus four-reader comparison. The second scores a separate experiment with 1 through 4 readers. The two sampled pilots are for observing memory, excluded from all timing summaries. [Plan for the pair](PLAN.md) · [Plan for the four counts](counts/PLAN.md).

## Fresh runs on generated arithmetic

[Same compiler inputs and procedure as the smaller experiment](../nested-reader/REPLAY.md), with `measure.py` from the selected folder here, `harness.py` and `sample.py` from this directory. No kernel or host executable needs to run. The checked-in runs used fresh ARM64 Linux guests with 4 vCPUs and 6 GiB, Python 3.12.3, nvcc 13.0.88, binary tools 13.0.85 and GNU readelf 2.42. Use Bash with the toolkit on the PATH and CUDA libraries available.

```sh
work=$(mktemp -d)
cp harness.py sample.py ../warp-{pins,stage,split,indexed}.py "$work/"
git show 808104aced943a544d689f7ce581f860149c03eb:dev/opus/build/warp-indexed.py > "$work/earlier.py"
cp measure.py "$work/"
cd "$work"
printf run03a > order.txt
LC_ALL=C python3 -IBS measure.py > results.jsonl
```

For direct vs four, use `run03a` and `run03b` on two new boots and `run00a` for the memory-only pilot. For the four-way comparison, copy `counts/measure.py` in place of `measure.py`. Use `run01a`, `run01b` and `run00b` respectively. Name each folder after the run it contains. Compare a consistent set of sources across each experiment, with identical paths for the tools. Keep the timing and scoring scripts beside one another when replaying.

In the pilot output each `samples` row contains the arm and samples. Each sample has a monotonic timestamp, summed RSS and PSS in KiB, contributors, permission errors and names of the measured workers. These include the parent Python process so its resident memory after setup is included. The monitor pauses 40 ms between samples, and the actual intervals can be longer. Results are sampled peaks. Each call uses a fresh scratch directory. The measured function excludes input copying, final slot audit, CLI startup and removal of the outer scratch directory.
