# C296 to C297 cold split builds

Family hints avoided a complete second compiler pass in both orders. Across two builds per policy they reduced total wall time by **47.13%**. The geometric mean of the two paired exact/family time ratios was **1.892×**. These timings measure the build process only. No GPU or inference run was timed.

## Four fresh builds

F used `--family-hints` and E used `--pin-hints`. Both inputs came from one completed [C296 split](https://github.com/sokrypton/colabfold-cuda/commit/705e6dd3a4400d9b76c5ac86f0bd6a766e0b9e2d) and contained the same 537 positive names. The preselected sequence was F, E, E, F. Each invocation started in a fresh slot with no previous objects.

| Run | Wall seconds | Front end seconds | Main owners by pass | Part builds | Minimum sampled available GiB |
|---|---:|---:|---|---:|---:|
| F1 | 782.333 | 50.5 | 560 | 5 | 10.518 |
| E1 | 1,393.441 | 46.5 | 472 → 552 | 10 | 10.279 |
| E2 | 1,474.647 | 49.3 | 472 → 552 | 10 | 10.012 |
| F2 | 734.067 | 46.5 | 560 | 5 | 10.360 |

The first pair saved 611.109 seconds (43.86%). Reversing the order saved 740.579 seconds (50.22%). The family repeats differed by 48.265 seconds and the exact repeats by 81.206 seconds. With two observations per policy these ranges describe variation on this setup only.

Using unrounded times, family totaled 1,516.400 seconds and exact totaled 2,868.088 seconds. The total reduction is `1 − sum(F)/sum(E)`. The paired ratio is `sqrt((E1/F1) × (E2/F2))`. These are distinct summaries.

## What changed

Of 4,043 registered names, 3,753 received template assignments. Both policies kept 472 exact matches in main. Family placed 88 more names there immediately. Exact moved 80 after scanning, forcing another build of main and all four side parts. The five part counts exclude the separate host and auxiliary compilations.

Family finished with eight more main owners. The four side modules had 3, 1, 3 and 1 fewer functions. All five split ELF digests differed between policies. The sixth, auxiliary module matched. The complete CUDA image digest repeated within each policy and differed between policies.

Across all four builds, the **sorted per-function instruction and resource records matched**, including duplicate entries. Each inventory covered 5,221 entries, 4,061 distinct names and 10,911,888 instructions. Their order differed across policies. This comparison does not establish runtime equivalence, identical placement or a performance gain for an application.

## Method and limits

The sources were [C297](https://github.com/sokrypton/colabfold-cuda/commit/60f1620623186b4bc2305e86590135b15a9ca87a) with the [PR 503 split driver](https://github.com/sokrypton/colabfold-cuda/commit/89a6aa784ffc4bb4705a034c7dfa4c5232ce29b5) adapted for cross-compilation. Linux AArch64 guests used CUDA 13.0.88 targeting sm_90a and an x86-64 GCC 12.2 host toolchain. Settings were four side parts, five jobs, one nvcc thread and split-compile 1. The comparison covers one revision transition. An extra main assignment can affect future focused relinks.

A parent process measured monotonic elapsed time from split driver invocation through exit. This includes staging, host compilation, side scans and linking. The driver's internal timer starts after host compilation. Subsequent image inspection and packaging are outside the wall interval. Guest MemAvailable was sampled approximately once per minute and can miss the actual low point.

## CPU replay

Run `python3 -IB replay.py` here using only the standard library. The script checks [the reduced records](records.json), compares recorded digests and recomputes the timing statistics. It does not disassemble or execute anything.

Each instruction record contains a function name, count of 64-bit instruction words and SHA-256 of their concatenated lowercase 16-digit hexadecimal spellings in disassembly order. Each resource record pairs the name with the per-function resource line without indentation. Each inventory was hashed twice, once in original order and once after lexicographic row sorting. Both use ASCII JSON arrays without whitespace or a trailing newline. The replay compares those digests. Regenerating them requires the original private inventories, which are omitted along with binaries and raw logs.
