# Four workers and three layouts

This follow-up explores parallelism on the same 151-slot arithmetic fixture as [the serial experiment](../serial). The edit sets, unique symbol identities, static coverage and cold-versus-warm conditions are the same. Each version keeps the unchanged host dispatch table. All repeated roles are distinct instances. No application sources or CUDA execution.

M is mixed. G clusters all 50 recurring entries into one file. **Q** clusters them into four files with 14, 12, 12 and 12 entries, keeping each pair together. Group the original shard indices 0–6, 7–12, 13–18 and 19–24. The single grouped edit changes slot 41 in the largest of those four files. M, G and Q extract 27, 28 and 31 device images respectively.

## Schedule

Two fresh Linux ARM64 guests, same toolchain as the serial experiment, four vCPUs each. The process had four CPUs in its affinity, no cgroup `cpu.max` file. Each stage schedules the largest items first with at most four concurrent calls to nvcc or cuobjdump. A single job runs on the calling thread. Elapsed times include thread creation, waiting and cleanup. The last field in each metrics record contains the observed maximum overlap of the compiler calls and of the disassembly calls.

Each guest prepares three initial builds. Before timing it checks the original and all three edit cases in all layouts against full, uncached linked disassembly. All three layouts must produce the same instruction and resource maps at each revision. Timed builds are always compared with their reference. Only the original build populates the exact-byte image cache. Each change starts from the original objects and inputs.

Six rounds use every permutation of M/G/Q once per case. Rotate case order each round. Reverse the full sequence in the second guest. Bracket each guest with one same-layout MM quartet for each case before and after. This gives 12 triplets per case, 12 noise quartets and 156 timed builds overall.

## Results

| Warm edit | M | G | Q | G saving vs M | Q saving vs M | Q saving vs G |
|---|---:|---:|---:|---:|---:|---:|
| Two roles in every shard | 3.277 s | 0.664 s | 0.555 s | 79.72% | 83.05% | 16.18% |
| One inside group | 0.500 s | 0.663 s | 0.530 s | −32.50% | −6.01% | 20.00% |
| One outside group | 0.500 s | 0.492 s | 0.493 s | 1.44% | 1.46% | −0.10% |

The time columns give medians. Percentages are medians of 100 × (1 − candidate/reference) within each triplet. To count as reliable, both guest medians must exceed the larger of 5% and the largest absolute same-layout control saving (0.335%) in the same direction. Q won **12/12** broad edits against both alternatives. It lost **12/12** isolated grouped edits to M, but by much less than G did. The final row was below threshold, with sign changes.

On the primary edit, Q's four concurrent compiles took 0.300 s vs 0.411 s for the single large G compile. Both took about 0.22 s for verification. G reused 27 of 28 images and Q reused 27 of 31. Both reused exactly 220,408 bytes. The number of image misses alone would have favored the wrong layout.

Initial builds took M/G/Q 3.34/3.25/3.72 s and 3.30/3.25/3.78 s, one observation per guest. Q's extra initial work matters on short runs. The best grouping depends on observed co-edits, worker count and cost per function. No gain is implied on an unmeasured source tree.

## Replay

From this directory, run `python3 -IBS score.py run01a/results.jsonl run01b/results.jsonl`. [All metrics and control values](results.txt). For fresh runs use the same four scripts and instructions as the [serial case](../serial), taking all scripts from this folder and exposing four vCPUs. In `timed` records the final list contains the three metric records in the recorded order. `noise` records contain four M calls, with conceptual A and B labels for the control. Assertions are required.
