# Replay and reproduction

Use CPython 3.10+ with assertions on. From this folder in the evidence checkout.

```sh
python3 -IBS score.py run01a/results.jsonl run01b/results.jsonl
python3 -IBS tests/test_dispatch.py ../warp-split.py
python3 -IBS tests/replay_traces.py
python3 -IBS tests/score_memory.py tests/memory.jsonl
```

The first command verifies source and output digests, expected counts, registration and resource checks, compile counts on retries, trial order and pair scores in the two primary guests. The second extracts just `compile_and_scan` from the trusted script. Events control success, failure, worker limits, ordering, queued task cancellation and draining of active jobs. Traces and memory come from additional guest runs outside the timed trials.

## Whole compiler runs

The two four-vCPU guests used Linux ARM64 with CPython 3.12.3, GCC 13.3, nvcc 13.0.88 and cuobjdump 13.0.85. Use a fresh folder with a trusted CUDA toolkit on PATH and its headers and stub library directories available. No generated executable or kernel runs. Two empty static archives satisfy unused link flags. The compiler fixture contains only integer arithmetic, a global counter and minimal host stubs.

In Bash on each guest, from this directory in the evidence checkout.

```sh
work=$(mktemp -d)
cp ../warp-{split,stage,quick,pins}.py ../{verify-split,export-family}.py "$work/"
git show 1fce42f58e51c38358c0acec344c35177cf60535:dev/opus/build/warp-split.py > "$work/original.py"
cp slots.py measure.py "$work/"
cd "$work"
printf run01a > order.txt
LC_ALL=C python3 -IBS measure.py > results.jsonl
```

Use `run01b` on guest b. Keep both output files in separate folders named for each run. Use the same inputs, toolchain and number of workers in each guest. Invoke the scoring script on both JSONL paths. Keep `score.py` beside the exact `measure.py` and `slots.py` that were used.

For untimed callback traces, repeat with a fresh folder and `tests/measure.py` replacing `measure.py` along with `tests/observe.py`. Use `run00a` for this check. This uses Python's threading profile hook to record calls and returns in the guest. Fields per event are relative time in ns, callback, edge, part, probe bit, thread identifier. For the memory samples, repeat with `tests/memory.py` copied as `measure.py`, using `run00a`. The script reads the test process tree's own Linux `smaps_rollup` with a 20 ms pause between samples. Each sample includes relative time, summed RSS and PSS in KiB, contributor count, permission failures and process names. Shared pages can count more than once in RSS. Short spikes can fall between samples.

## Earlier version

A first prototype had the same success-path scheduling but lacked explicit cancellation of queued tasks on failure. Its balanced control had one adverse group, motivating two separate guest runs on balanced inputs. The original numbers, new control and final revision stay separate. The final revision restores cancellation. Replay the two earlier measurements from this folder with the same scoring rules used at the time.

```sh
python3 -IBS score.py earlier/run01a/results.jsonl earlier/run01b/results.jsonl
python3 -IBS earlier/balance/score.py earlier/run01a/results.jsonl earlier/balance/run01a/results.jsonl earlier/balance/run01b/results.jsonl
```
