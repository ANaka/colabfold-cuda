# Reproduce the diagnostic reader experiment

These tests use generated arithmetic only. No program produced by nvcc is run. Use CPython 3.10 or newer with assertions enabled, from this directory on the evidence branch. For scoring saved results only, Python alone is sufficient.

```sh
python3 -IBS object/score.py object/run00b/results.jsonl object/run01a/results.jsonl object/run01b/results.jsonl
```

## New measurements

Each run needs a fresh environment with eight vCPUs and standard compiler tools for sm_90a. The measurements used Linux ARM64, CPython 3.12.3, GCC 13.3, binutils 2.42, nvcc 13.0.88 and CUDA binary tools 13.0.85. Provision a trusted toolkit and set compiler search paths. Use Bash and a fresh scratch folder for each run.

The code under test is [627001ff](https://github.com/ANaka/colabfold-cuda/commit/627001ffd9fa360e18c65c41f608aa0c797e3c24). The two differences from its parent are the reader-count limits. Four readers of this build provide the same-build control. For the direct reference helper use 5c4ce7f3. `object/earlier.txt` contains the earlier reader from 808104ac for the negative inventory check.

```sh
label=run00b
work=$(mktemp -d)
cp ../warp-{pins,stage,split,quick,indexed}.py ../{verify-split,export-family}.py "$work/"
cp object/{measure,sample,harness}.py "$work/"
cp object/earlier.txt "$work/earlier.py"
git show 5c4ce7f3c4d885936f69b2786cea9edd9803cd92:dev/opus/build/warp-pins.py > "$work/original.py"
( cd "$work" && printf %s "$label" > order.txt && LC_ALL=C python3 -IBS measure.py > results.jsonl )
```

Use `run00b` for the sampled pilot, then `run01a` and `run01b` separately for timing. Keep each `results.jsonl` in its matching label folder. The harness validates every encoded instruction and literal count against the direct disassembly during setup and checks the selected owner set in every timed call. See the [plan](object/PLAN.md) for timing scope and order. The setup uses a fixed synthetic image, so extrapolating beyond these inputs requires new measurements.

## Smaller images and complete commands

The second comparison includes Python startup, the audit of the previous slot, copying, diagnostics and cleanup. See the [command study plan](cli/PLAN.md). The compiler suite and generated fixture checks use empty archives to satisfy two unused link flags. They provide no library functions.

```sh
python3 -IBS cli/score.py cli/run04a/results.jsonl cli/run04b/results.jsonl
```

Use a fresh eight-vCPU guest for `run04a` and another for `run04b`.

```sh
label=run04a
work=$(mktemp -d)
cp ../warp-{pins,stage,split,quick,indexed}.py ../{verify-split,export-family}.py "$work/"
cp cli/{measure,slots,fixture}.py "$work/"
git show 5c4ce7f3c4d885936f69b2786cea9edd9803cd92:dev/opus/build/warp-pins.py > "$work/original.py"
( cd "$work" && printf %s "$label" > order.txt && LC_ALL=C python3 -IBS measure.py > results.jsonl )
```

Preserve each `results.jsonl` in its matching label folder for scoring. The reported memory is peak sampled summed RSS over the command and its children. Shared pages can be counted more than once and the instantaneous peak may be higher. These samples are separate from timings and use a different metric from the large-object pilot.
