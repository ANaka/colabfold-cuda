# Read completed side objects when an overlapping layout passes validation

This tests [e200aaf2](https://github.com/ANaka/colabfold-cuda/commit/e200aaf2a10bbb6735178f2aa746c203287c2766) against 5c4ce7f3. These results cover compiler tools on generated integer arithmetic. No target executable runs. See [reproduction and controls](REPLAY.md).

Each arm of a comparison uses the same previous layout and flags. The prepared runs already require `--prepare-host-only` on **both** sides, in addition to `--previous --overlap-front-end`. The ordinary runs have the latter two options only. Their outputs and required checks differ from prepared builds. Interpret the rows separately.

| Input and mode | Parent | Candidate | Paired elapsed saved | Range | Largest absolute A/A | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Prepared, 96 main + 3 sides | 1.841 s | 1.602 s | 12.97% | 9.68 to 14.18% | 1.19% | 8/8 |
| Prepared, 96 main + 7 sides | 2.044 s | 1.679 s | 17.86% | 15.60 to 19.81% | 5.48% | 8/8 |
| Prepared, 32 main + 3 sides | 1.410 s | 1.383 s | 1.79% | 1.44 to 2.61% | 0.91% | 8/8 |
| Ordinary, 96 main + 3 sides | 2.215 s | 2.209 s | 0.07% | −0.41 to 1.05% | 1.17% | 5/8 |
| Ordinary, 96 main + 7 sides | 2.421 s | 2.417 s | 0.04% | −1.50 to 0.90% | 1.13% | 4/8 |
| Ordinary, 32 main + 3 sides | 2.262 s | 2.267 s | −0.05% | −1.30 to 0.99% | 1.74% | 4/8 |

[Prepared results](prepared/results.txt) · [Ordinary results](ordinary/results.txt) · [Mock results](portable.txt)

Each row covers eight baseline-only quartets and eight treatment quartets across two boots. Percentages use medians of within-quartet changes. Parent and candidate times are separate medians of the two-call means for each treatment quartet. The timing includes the final link and audit. On the two prepared cases with a long main object, the median paired CPU changes were under 0.1%. Every prepared case passed its wall-time gate. The three ordinary cases showed no clear change.

The schedule can hide the required reads only when assignment validation, the auxiliary work and front audit finish while a compiler still has work to do. Every side waits for its own completed object. If a later compiler fails, some successful sides may already have diagnostics or a running reader. Pending tasks are cancelled and the pool joins running jobs.

All 384 timed builds matched owner sets, complete side reports, instruction hashes and resource rows. All previous slots stayed unchanged. The separate 31→32 counter-user case required one retry on both arms in all four guests. The compiler regression suite passed in each guest. Tests use empty archives to resolve two unused link flags.

## Memory samples

[24 separate prepared builds](memory/results.txt) · [Process samples](memory/run00a/results.jsonl)

| Main and side counts | Original peak PSS | Proposed peak PSS |
|---|---:|---:|
| 96 and 3 | 628.1 MiB | 635.8 MiB |
| 96 and 7 | 636.5 MiB | 628.5 MiB |
| 32 and 3 | 625.9 MiB | 631.7 MiB |

Medians of four sampled process-tree peaks per arm. Samples recorded simultaneous `nvcc` and `cuobjdump` in all twelve candidate commands and none of the twelve originals. Intervals had medians of 21–22 ms and reached 53 ms. Samples may miss brief peaks. These three layouts do not determine memory usage on larger inputs.
