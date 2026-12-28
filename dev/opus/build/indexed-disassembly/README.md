# Four CPU readers for a single synthetic CUDA image

A compiler lab experiment on three generated arithmetic host objects. All compilation and inspection run offline on CPU. No object is loaded or executed. This directory is independent of the build tools and does not change any scanner.

## Result

| Independent entry points | Direct A | Indexed B, 1 reader | Indexed C, 4 readers | C vs A wall time saved | C vs A total CPU increase |
|---|---:|---:|---:|---:|---:|
| 32 × 64 FFMA | 0.192 s | 0.195 s | 0.196 s | −1.68% | 300.2% |
| 128 × 1,024 FFMA | 1.060 s | 1.089 s | 0.481 s | 54.71% | 63.7% |
| 192 × 256–1,536 FFMA | 1.348 s | 1.384 s | 0.573 s | 57.42% | 52.0% |

These are medians across two fresh offline Linux ARM64 guests with four vCPUs. Times are medians by arm. Percentages are separately computed medians of within-triplet relative changes. Four readers won all 24 large comparisons and lost all 12 small comparisons. The small difference in elapsed time falls below the 5% threshold. Its CPU penalty is large. The indexed single reader had no clear advantage.

The speedup costs additional CPU. It depends on having spare workers and balanced groups. For the variable-length fixture, each of the four groups ended up at exactly 708,608 bytes. The test offers no evidence for one dominant section. It cannot determine a portable size cutoff or a change to overall build time.

## What's measured

* **A** captures `cuobjdump -sass` from the generated host object, then parses every entry.
* **B** extracts the single cubin into a fresh directory with `cuobjdump -xelf all`. GNU readelf provides section sizes and numeric symbol indices. Invoke `nvdisasm -c -hex -fun` with a single comma-separated list of indices. Dataflow analysis stays at its default.
* **C** does the same extraction and inventory. Assign functions in descending section size to the lightest group with a stable tie break. Launch up to four independent readers, each with a **list of symbol indices**. The same symbol spelling may have different indices in different objects. Resolve them anew for each read.

Each timed call starts before any tool launch, includes capture, extraction if applicable, parsing, partitioning, merging and scratch cleanup, and ends after checking the complete result against a direct reference. A new thread pool is created and joined on each C invocation. CPU totals include parent and terminated child processes. They do not measure aggregate memory. Multiple readers need additional process memory. All three paths hold text output in memory.

Each reader collects names, counts of literal `c[0x3]` and `c[0x4]` markers, FFMA counts, instruction counts and a digest of all ordered pairs of 64-bit words per function. All calls matched within each fixture. The logger checks every call against the immutable preflight map and records the digest of the freshly computed map. The three objects contain 2,904, 134,488 and 177,152 instructions respectively. Whole object hashes differed across guests. Source hashes, object lengths and instruction/count fingerprints matched. Each timed comparison uses the same host object within a guest.

The only supported inputs are the generated single-image fixtures with unique global entry names and one distinct text section each. Section and symbol extents must agree, and filters must cover exactly the expected entries. GNU readelf 2.42 reports unexpected info fields on these CUDA text sections. The fixture accepts only a blank diagnostic stream or the exact list in which every section index and info value matches its observed symbol index. The preflight stopped on this diagnostic before any timing in the first attempt. No result applies to unknown name grammars, local helpers, aliases, repeated names, several architectures, or several device images. The experiment does not replace any existing verification.

## Schedule and replay

The two main inputs were the larger two. In each guest, precheck all arms and all sizes, then bracket the timed trials with direct/direct quartets at each size. Each case uses the six permutations of A/B/C with rotating size order. Mirror the schedule in the other guest. Require both C vs A guest medians to exceed 5% and the largest absolute A/A quartet. The latter was 2.03%. [Timing summary](results.txt) includes both elapsed and CPU results, all control values and comparison ranges.

To score all 156 archived calls without a compiler, from this directory run

```sh
python3 -IBS score.py run02a/results.jsonl run02b/results.jsonl
```

For a fresh compile-only run, use a clean working directory in a four-vCPU Linux ARM64 guest per label. The test used Python 3.12.3, GCC 13.3, binutils 2.42, nvcc 13.0.88, cuobjdump 13.0.85 and the matching toolkit's nvdisasm. Copy `fixture.py`, `readers.py` and `measure.py` to the directory. Enable normal toolkit paths, keep assertions on, then run the following in each guest, replacing the label with `run02b` in the second.

```sh
printf %s run02a > order.txt
LC_ALL=C TMPDIR=/tmp python3 -IBS measure.py > results.jsonl
```
