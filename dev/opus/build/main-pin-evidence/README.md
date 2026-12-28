# Reviewing main-object pin hints on a synthetic compiler fixture

The test targets [cf2b4041](https://github.com/ANaka/colabfold-cuda/commit/cf2b404194d4fa1002d50cbd307c24a4fb3a9a6b) on top of [1fce42f5](https://github.com/sokrypton/colabfold-cuda/commit/1fce42f58e51c38358c0acec344c35177cf60535). [WARP's request](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8147777447) motivates the test. No application sources or GPU are used.

## Behavior

Use the command only on a trusted completed split that is no longer being updated. It runs the existing final audit before invoking the normal disassembly scanner on a private copy of the final main object. Its scan results, logs and scratch files are temporary. The reference split remains unchanged. The executable digest printed by the prior audit does not independently bind a particular main object to that executable.

* `--review-main report` writes JSON with active, direct and unmatched counts and a sorted list of names lacking a direct marker.
* `--review-main hints` writes candidate symbols in the existing plain text format. It omits only those active owners without a direct marker. It keeps unmatched names. Save successful stdout to a new file outside the input, never over a prior assignment. Check the exit status. Success may validly produce an empty list.

Diagnostics are on stderr. Absence of a direct marker does not rule out indirect use, a changed source or a different compilation. Keep all normal checks and retries. No build input changes unless a caller deliberately supplies new hints.

## Tests

[Ten mock tests](tests/test_review_main.py) cover both modes, duplicate functions, unmatched pins, stale files, missing owners, tool failure, final-audit failures, CLI usage, empty lists, and scratch cleanup. They use the real argument parser, inventory, audit and scanner loop with fake command output. [Python 3.10–3.14 results](tests/results.txt). The previous split snapshot and metadata must be identical after each successful and failed call.

In the updated `verify-split.py` compiler suite the additional specialization has no global operation when first pinned by preflight. The report has just this candidate. The hints keep the previous direct user. The next revision restores a global operation for the omitted specialization, exercising the existing re-pin and retry path and checking the 13 linked instruction sequences. The entire suite passed on Linux AArch64 with nvcc 13.0.88 and cuobjdump 13.0.85. Built programs are never executed.

## Cold build experiment

The arithmetic fixture has 128 template instances. Each applies an unrolled unsigned recurrence. Initially, 40 update a device counter and 56 are assigned to the main part. The fixture deliberately adds a retired name to the previous inventory to test unmatched-hint retention. The observed main pins without a direct marker are exactly entries 40–55. Both input seeds retain the retired name. The optional helper must leave the bytes and modification times of all previous files unchanged.

* A uses all 56 previous assignments as hints. B uses the reviewed list with 40 active names. Three side parts, four jobs, one compiler thread per invocation and no nested split compilation. Same source within each comparison.
* **40 readers** is the primary case. The 16 entries still have no global use. **56 readers** is a negative control. All 16 now need the counter, so B must retry. All 128 full instruction sequences and resource rows must agree between the arms within each source revision. On the negative control the eventual ownership sets must agree too.
* Each timing includes Python startup, cold compilation, any retry, link, the ordinary checks and process exit. Subsequent replay verification and independent direct instruction/resource comparison are untimed. The optional report and hints are timed separately, once each per guest.
* Each of two fresh four-vCPU Linux ARM64 guests runs four rounds of matched A/A and A/B quartets on both revisions. A/A always uses the prior seed. Alternate ABBA and BAAB, reverse between guests and balance whether the control comes first. The 40-reader case runs first in ABBA and second in BAAB. Source order and call order are therefore coupled. Record all 128 calls, without removing outliers.
* For each quartet, compute 100 × (1 − B/A) from the two means. Claim a clear saving only if the guest-by-order medians exceed both 5% and the largest absolute corresponding control median. Each cell contains two quartets. The negative control tests the cost of recovering from overly optimistic hints.
* CPython 3.12.3, GCC 13.3, binutils 2.42, nvcc 13.0.88 and cuobjdump 13.0.85. Both arms and the revised upstream suite used the same minimal guest configuration with two checked empty `ar` archives for unused cuBLAS and cuBLASLt link flags. These archives define no symbols.


## Results

| Revision | Prior A | Reviewed B | Paired saving | Smallest to largest guest/order median | Quartets B faster |
|---|---:|---:|---:|---:|---:|
| 40 counter users | 3.231 s | 3.059 s | 5.27% | 5.055–5.518% | 8/8 |
| 56 counter users | 3.254 s | 4.337 s | −33.25% | −33.680 to −32.826% | 0/8 |

The columns are medians of paired arm means and, separately, medians of paired reductions. The pass is narrow. The weakest primary guest/order median exceeded the preselected 5% threshold by just 0.055 percentage points. The absolute A/A order medians were at most 0.42% and 0.78% respectively.

**One-off use took longer.** Generating the hints cost 323 and 326 ms, compared with 170 and 175 ms median savings per favorable build. Counting that command, the first build cost about 0.15 s extra in both guests. This suggests roughly two favorable builds to repay the command, or four if also requesting the JSON report. Each command timing is a single observation per guest. A retry after global references came back added ~1.08 s before any command overhead. These estimates describe this fixture only. No automatic policy is proposed.

All builds passed the existing compiler checks and separate replay. Ownership in the first case changed from 56/25/22/25 to 40/31/24/33. When all 56 needed the global, the reviewed seed always retried and converged to the same final assignment as A. Every 128-entry instruction and resource signature matched within its source revision. The per-function checks ran in the guest. The logs record fingerprints of the resulting maps, counts, timings and source hashes.

## Reproduction

From this evidence directory, verify the saved text and run the portable mocks. Neither command needs a GPU, toolkit or network.

```sh
python3 -IBS score.py run01a/results.jsonl run01b/results.jsonl
python3 -IBS tests/test_review_main.py .. -v
```

[All summary statistics](results.txt). The two `results.jsonl` files are the unedited guest outputs. In the timed rows each call records elapsed ns, replay ns, retry count, total parts compiled, owners per part, instructions per part and digests of the full instruction/resource inventory and owner partition.

To rebuild, put `measure.py` and the six helper scripts at the recorded revision (`warp-pins.py`, `warp-split.py`, `warp-stage.py`, `warp-quick.py`, `export-family.py`, `verify-split.py`) in a clean writable directory in each of two Linux ARM64 guests. Use the compiler versions above with normal CUDA toolkit paths, including the linker library and driver stub directories. Run the following with label `run01a` in the first guest and `run01b` in the second. Keep assertions enabled.

```sh
printf %s run01a > order.txt
LC_ALL=C TMPDIR=/tmp python3 -IBS measure.py > results.jsonl
```
