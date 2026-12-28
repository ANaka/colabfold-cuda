# Reproduce the review timings

Tests only. No GPU. No executable produced by the compiler is run. Use Bash for the shell examples. Use a scratch directory and leave Python assertions on.

## Replay saved timings and mocks

From this directory at the evidence commit, use CPython 3.10 or later.

```sh
python3 -IBS score.py run04a/results.jsonl run04b/results.jsonl
python3 -IBS tests/test_indexed.py ../warp-indexed.py
python3 -IBS tests/test_workers.py ..
python3 -IBS tests/test_dispatch.py ..
```

The first command verifies both raw logs, including source and tool identity, phase labels, ordered quartets, initial and final slot snapshots, owner and instruction signatures, output digests and stderr after stripping exactly one opt-in status line. The worker suite exercises late exit, late diagnostics, incomplete inventories, extraction and waiting for a delayed sibling before falling back. The parser tests include malformed program metadata and truncated or misplaced instruction pairs. The dispatch tests cover both output modes, the size boundary and failed serial retries.

## Run the full test

Use fresh four-vCPU Linux ARM64 environments, one at a time. The saved logs used Ubuntu, Python 3.12.3, GCC 13.3, binutils 2.42, nvcc 13.0.88 and CUDA binary tools 13.0.85. Set `PATH` and library paths for a trusted toolkit supporting sm_90a. Empty static archives resolve two unused library flags in the generated compiler test. The harness checks that the archives have no members.

From this directory in the evidence checkout, prepare a new folder outside the tree on each guest.

```sh
work=$(mktemp -d)
cp ../warp-{stage,quick,split,indexed,pins}.py ../{export-family,verify-split}.py "$work/"
cp measure.py slots.py fixture.py "$work/"
git show cf2b404194d4fa1002d50cbd307c24a4fb3a9a6b:dev/opus/build/warp-pins.py > "$work/original.py"
cd "$work"
printf run04a > order.txt
LC_ALL=C python3 -IBS measure.py > results.jsonl
```

Use `run04b` in the second guest. Preserve each `results.jsonl` in a separate folder named for the run and use the paths in the scoring command. The code checks files next to the scoring script. Run measurements on the same toolchain across boots. The saved hash of all Python files is useful only when the working directory is otherwise clean.

For the additional failure-path checks, prepare a separate fresh copy in the same way. Replace `measure.py` with `fallback.py` from this evidence directory, naming the copy `measure.py`. Use `run00a` as the label. This test creates shell wrappers for its own child processes to simulate failures and runs the real compiler and binary tools on newly generated arithmetic inputs. It includes an extra target build so sm_80 must be supported as well.

For the diagnostic comparison, repeat the fresh-folder procedure twice with `diagnostics.py` copied to `measure.py`, using `run00a` and `run00b`. Check the `diagnostic` rows for the executable digest, the full stderr digest, the digest with the checksum line omitted, and the normalized stderr text.

[Measurement plan](PLAN.md)
