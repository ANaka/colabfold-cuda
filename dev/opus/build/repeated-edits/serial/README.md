# Two repeated edits across 25 arithmetic objects

[WARP's observation](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8146787655) motivated this standalone compiler experiment. What does prior source grouping buy when edits are correlated across shards? What does it cost when that assumption fails?

## Setup

A single unchanging host dispatch table has 151 slots. Each points at a getter for a CUDA addition function with a unique compiler name. Every translation unit uses the same template body. Per-ID constant specializations have only one owner. There is no shared mutable device state, separable compilation, LTO or dependency scanner. The old and new files come from `shards.py`.

* **M** distributes 6 entries per file across 25 files, plus a one-entry anchor. Four in each file stay fixed on the primary edit. Two change.
* **G** holds the 4 stable entries in each file and puts all 50 entries with correlated changes in a separate file. It retains the anchor. This boundary must be in place before timing.
* **Pair**, the primary edit, changes two role-specific constants across all 25 shards. **Single** edits just ID 41 within the correlated group. **Cold** edits ID 42 outside that group.

The repeated roles deliberately have distinct compiled identities. The experiment represents a pattern of edits, not coalescing duplicate symbols. Two local functions with the same spelling in different translation units may be distinct. Name matching or equal instruction sections cannot establish ownership or registration equivalence.

## Verification and timing

Each arm starts from its own pre-edit gold build. Warm trials rebuild against that fixed state, never against a previous edit. The first build primes an in-memory map keyed on complete extracted device image bytes. All other builds can read this map. They never populate it. Host checks and device resource reports always run. The link uses freshly recompiled changed objects, a verified unchanged host table and verified unchanged objects.

Before timing, both layouts at all four revisions must agree on signatures. A direct full uncached disassembly independently verifies the instruction fingerprints. Each timed build compares the full signature map to its revision's reference. The harness requires the expected changes and no others in the 151 signatures, constant resource rows, unchanged dispatch positions and getters, the same GCC SSA value for configuration and dispatch, and registration-call counts and distinct wrapper references matching each source group. The last check establishes static coverage per caller. It does not trace individual registration arguments. No compiled program is executed.

The timer covers checking input files, writing edited sources, compiling serially, linking, inspecting the host and device outputs, verifying all 151 signatures, and checking the original object bytes again. It excludes constructing the in-memory desired source text, the final checks on the changed ID set and miss counts, summary hashing, and log output.

One Linux ARM64 vCPU per guest. Python 3.12.3, GCC 13.3, nvcc 13.0.88, cuobjdump 13.0.85 and binutils 2.42. No GPU. Two fresh guests with reversed layout order. Each runs four rounds of three edit cases, with one MM control quartet and one MG comparison quartet per case per round. Call order alternates ABBA and BAAB and case order rotates. Each observation uses means of the two A and two B times in a quartet and computes 100 × (1 − B/A). A case passes if the median in **each** guest and order exceeds both 5% and the largest absolute control median across those four cells. Only two quartets per guest/order cell. The controls are descriptive checks on variation.


## Serial results

| Edit | Rebuilt entries M → G | Exact image hits M → G | M | G | Median paired wall saving |
|---|---:|---:|---:|---:|---:|
| Two roles | 150 → 50 | 2/27 → 27/28 | 10.797 s | 0.652 s | 93.96% |
| One within group | 6 → 50 | 26/27 → 27/28 | 0.493 s | 0.652 s | −32.33% |
| One outside group | 6 → 4 | 26/27 → 27/28 | 0.493 s | 0.486 s | 1.47%, below threshold |

For the two roles, the fraction of device image bytes reusable by exact comparison rose from 1.72% to 72.43%. Compile elapsed fell from 6.285 to 0.399 s and checking from 4.472 to 0.218 s. Link time stayed about 34 ms. The two-role result won all eight paired quartets, with median savings of 93.958–93.977% across guest and order. Both single-edit controls reached 27/28 image hits in G. The remaining work differed considerably. A single edit within the group **lost** all eight quartets.

Initial builds with cache setup cost M/G 11.45/11.81 s and 11.35/11.72 s. Two single observations per layout are only indicative. Results reflect repeated serial tool launches on tiny files. They do not estimate build or execution time on another project.

## Replay

From this directory, score the 192 timed builds using only the two logs and four source fingerprints.

```sh
python3 -IBS score.py run01a/results.jsonl run01b/results.jsonl
```

To reproduce the compile-only experiment use a fresh Linux ARM64 guest per label with the toolchain above on the path, a CUDA toolkit with headers and linker libraries, and one vCPU. In a clean writable directory place the four scripts `measure.py`, `bench.py`, `audit.py` and `shards.py`. Keep assertions enabled. For the second guest use `run01b` in the first line.

```sh
printf %s run01a > order.txt
LC_ALL=C python3 -IBS measure.py > results.jsonl
```

Each `prepared` row contains layout and case metadata, a metric record, the full list of (image size, digest, hit, function count) and a fingerprint from direct disassembly. `timed` rows contain four metric records. Each record carries layout, edit, dirty count, miss count, total extracted bytes, hit bytes, static coverage summary, instruction/resource fingerprint and nanoseconds for staging, compilation, link, checking and total. No artifact from another run is needed.
