# Concurrent host preparation and part-zero checks

The [single change](https://github.com/ANaka/colabfold-cuda/commit/e8408a8a48a28aa5df8c8ac5fda1ab009b3f73ed) overlaps the two front ends that read the same source in separate temporary directories during `--host-only`. It changes neither the ordinary build path nor which checks must pass. Each relink includes staging, both front ends, the final host builds, link and audit. These are generated integer arithmetic inputs. No generated executable ran.

| Specializations, steps | Original → proposed | Median paired elapsed saved | Largest absolute unchanged change | Wins | Child CPU increase |
|---|---:|---:|---:|---:|---:|
| 128, 96 | 729.1 → 644.5 ms | 11.86% | 4.35% | 8/8 | 0.41% |
| 512, 32 | 1102.1 → 1013.9 ms | 7.94% | 2.88% | 8/8 | 0.40% |
| 32, 8 (control) | 591.6 → 502.7 ms | 14.22% | 2.00% | 8/8 | 0.92% |

`db395fe1` baseline and `e8408a8a` proposal, CUDA 13.0.88, four ARM Linux vCPUs. Two fresh offline guests with reversed order, including 96 timed fresh processes each. [Plan](host05/PLAN.md) · [Raw first boot](host05/run01a/results.jsonl) · [Raw second boot](host05/run01b/results.jsonl). Times are medians of per-arm means from treatment quartets. Percentages are medians of within-quartet savings. All four guest-by-order medians clear both 3% and the largest unchanged variation per case. CPU differences fit within the control range. The primary rows use default host-only compiler parallelism. The small row requests one thread per compiler action.

**Peak memory.** In a separate [24-command sample](pressure05/run01a/results.jsonl), median peak proportional set size went from 270.6 to 283.3 MiB, 275.9 to 292.2 MiB and 265.3 to 281.3 MiB respectively. Read the child tree's `smaps_rollup` and sleep 10 ms between samples. Peaks between observations may be higher. Large real builds can have different memory needs.

**Checks.** Each command uses an untouched original parent and adds a host symbol. Each new binary contains the symbol and matches the parent's device instructions, per-entry resources, assignment files, owners, scan reports, side object bytes and IR/PTX stamps. The producer separately checks assignment replay and original tree integrity. Changes to the standalone IR and wrapper-only PTX both failed before linking. Both guests passed the compiler regression suite. Hashes in the logs summarize the checks. Readback cannot repeat individual source or object inspections without rebuilding.

**Fresh parent variation.** The independent reader flagged differing raw side object hashes between separately compiled original parents. Device instructions, resource rows, assignment and report signatures and stamps agree across guests. In [nine new baseline builds](bytes05/run01a/results.jsonl) all 18 side object comparisons differed only in two or three characters of a `tmpxft_` filename in `.strtab`, including rebuilds at the same path. Those fresh comparisons explain how the original tool can vary. The older logs retain hashes alone. No normalization was used for same-parent approval.

## Replay without a compiler

From this directory on the evidence branch, use Python 3.10 or newer with assertions on. `check.py` verifies the pinned adjacent helper source, exercises the scheduler with simulated compilers and deterministic event ordering, checks the independent reader with 44 corrupted records and compares the captured results. Tested on CPython 3.10.9, 3.11.17, 3.12.15, 3.13.17 and 3.14.9.

```sh
python3 -IBS check.py
```

The independent checker reconstructs the declaration, CRC32 ownership and report signatures. Its standalone `timing` mode explicitly flags cross-guest object hashes for review. `check.py` checks those fields and runs the original-only comparison. The mock tests force both completion orders, failures on one or both passes, and keyboard interrupts. Host failures take precedence over ordinary device errors. An interruption still waits for a running host worker to drain.

## Rerun the compiler study

Use separate clean folders for each test job, the specified CUDA toolkit and GCC 13 in a disposable offline Linux environment with four vCPUs and binutils. Use `host05` with `run00a` for the initial checks, then `run01a` and `run01b` separately. Use `pressure05` and `bytes05` with `run01a`. Copy the chosen group's `measure.py` and `slots.py`, the adjacent `warp-split.py` at the proposal, and `warp-split.py` at db395fe1 as `original.py`. Add `warp-pins.py`, `warp-stage.py`, `verify-split.py`, `warp-quick.py` and `export-family.py` from db395fe1. Write only the run label, without a newline, into `order.txt`. Compare the job files to the corresponding `manifest.txt`. Adapt paths and environment as recorded in `start.sh`. Run `python3 -IBS measure.py >results.jsonl 2>errors.log` from that folder. The producer creates empty archives for two unused link flags. Use the relevant `score.py` with paths to the two timed logs or the single memory or byte comparison log.

The results concern developer turnaround on these fixtures. There is no application timing in this study.
