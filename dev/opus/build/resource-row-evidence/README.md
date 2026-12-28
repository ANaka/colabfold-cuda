# Timing the CUDA resource checker

This branch preserves two Linux runs of the same experiment with different ordering. The proposed code change is one commit earlier, 3d09b806. The synthetic test uses floating-point adds with different sizes of an unused argument to control the number of distinct resource reports. `ptxas` compiles separate relocatable objects and `nvlink` links them to a cubin. Each timed call to `inspect_linked` runs the real `cuobjdump` on the linked file and each object and checks symbols, function counts and resource consistency. The measurements exclude compilation and linking. The binaries are never executed.

## Replay

Use the Python standard library with assertions enabled. Run from this directory.

```sh
python3 -IBS score.py first.jsonl second.jsonl
python3 -IBS check.py
git show 2223d14d2b5c54536e68ab26dc00dd0f6256b57b:dev/opus/build/warp-quick.py > parent.py
python3 -IBS sources.py parent.py ../warp-quick.py
```

`sources.py` verifies that the functions in A, C, E and Q reproduce the relevant parent and patch bodies, including both intermediate combinations. `check.py` compares exact output and exceptions without CUDA. [checks.jsonl](checks.jsonl) records those checks across Python 3.10–3.14, including 14,684 row inputs, 398 tables and 104 cache lifetime and boundary calls per interpreter.

To run new timings, use Linux and the CUDA 13 tools on PATH. Each recorded guest used one arm64 CPU, Python 3.12.3, ptxas and nvlink 13.0.88 and cuobjdump 13.0.85. No GPU is required. The runner creates temporary files, checks reports, verifies three expected failures per arm and shape, then measures 3,072 calls per run.

```sh
python3 -IBS repeat.py > fresh.jsonl
python3 -IBS repeat.py --reverse > reverse.jsonl
python3 -IBS score.py fresh.jsonl reverse.jsonl
```

## Comparisons and decision rule

- A is the parent. Its cache requires at least 1,024 rows with repetition in the first 1,024.
- C changes only the cache trigger. It also considers 32–1,023-row reports with at least one duplicate. The limit remains 1,024 entries for a single capture.
- E changes only how a field is split into key and numeric value. It retains extra fields in input order.
- Q combines C and E. The three arms that can serve as comparisons have separate same-code controls.

For each input and comparison, the program collects 16 blocks of four calls. Each ordering, ABBA or BAAB, occurs eight times. Each comparison occupies each of eight positions once in each ordering. The second run reverses the input and comparison lists. In a comparison labeled CQ, for example, A positions in the schedule use C and B positions use Q. The two millisecond columns are separate medians of the two-call means of these left and right arms. Percent reduction for one block is 100 times one minus the sum of right-arm times divided by the sum of left-arm times. All percentages below are medians of block reductions. Positive is faster. CPU time in the replay covers the caller, while wall time includes all children.

The combined change had to beat A on both repeated-row targets and the distinct-row target. It also had to beat E on repeated rows and C on the distinct input. In each run both order medians had to exceed 1% and both absolute order medians of the same-code control for the left arm. A loss above those bounds in both orders on another shape was grounds to reject that version.

## Results

| Test | Objects × functions | Distinct per object | Q vs A first | Q vs A second | Q faster blocks | Max absolute A/A order median |
|---|---:|---:|---:|---:|---:|---:|
| r192 | 4 × 192 | 24 | 26.61% | 29.27% | 32/32 | 3.22% |
| r512 | 4 × 512 | 64 | 14.88% | 14.13% | 32/32 | 2.52% |
| unique | 1 × 512 | 512 | 12.31% | 12.51% | 32/32 | 5.01% |
| tiny | 2 × 4 | 4 | 1.62% | 1.90% | 21/32 | 2.17% |
| large | 1 × 3,072 | 384 | 0.73% | 0.34% | 21/32 | 0.99% |
| legacy | 1 × 5,221 | 892 | 1.70% | 1.99% | 27/32 | 0.98% |

The first three rows were the declared targets. Q beat E by 15.57–17.10% on r192 and 7.67–8.49% on r512. Q beat C by 11.94–13.45% on unique. The first run's C/C order median reached 7.92%. That incremental comparison is more sensitive to individual blocks than the primary A/Q result.

The last three rows were controls. The legacy input matches only the counts from [#592](https://github.com/sokrypton/colabfold-cuda/pull/592). One legacy A/Q block was 26.95% slower. On large and tiny the first BAAB medians were 0.33% and 0.29% slower. C by itself tripped the tiny-input veto in the first run. The combined change did not. Q did not consistently beat each constituent outside its intended cases. For example, on the second run against E on unique, Q was 0.60% and 2.57% slower by order.

The linked checker is one part of the build. Real report counts, lengths, repetition, tool versions and load can all change the outcome. These timings support no claim about full build or application speed.
