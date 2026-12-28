# A compiler-only example of replacing one of 118 arithmetic entries

This is a standalone experiment for [a discussion of incremental build costs](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8146045758). It requires a prepared boundary at the first build. It does **not** retrofit an existing object, implement a project dispatch path or provide evidence about the cost of the 539 s build. The only shared input is the entry count. No application sources, model inputs or GPU calls at test time. None of the produced CUDA programs are executed.

## What is built

1. Compile a single object containing 118 templated kernels that add constants to a float and one named host getter per kernel. Compile a small C++ translation unit with a table of getters. Read one entry, then pass that same host token to `cudaFuncSetAttribute` and `cudaLaunchKernel`.
2. Change the addition constant at slot 41. The full build recompiles all 118 functions. The incremental build compiles one newly named revision and keeps the original object byte-for-byte. Both recompile the host translation unit with slot 41 updated and use the same linker flags.
3. Inspect the linked outputs. Every table position must refer to its expected getter and every getter to its own CUDA wrapper. The retained references from registration functions must cover the complete inventory. The GCC optimized tree must show a single selected value feeding both calls. This last check looks at compiler output before the final link. It is not a runtime argument trace.
4. Check all resource records and encoded device instruction signatures against the full build and original. The old implementation is still present in the incremental image but not selected by the table. Test both object orders and reject a stale table, a mismatched configuration argument and a mismatched launch argument.

There is no weak-symbol override. The two revisions have different names. There are no shared mutable device globals to synchronize. A real incremental build would also have to establish source and ABI eligibility, preserve any module state, and check execution on the target platform. This tiny example cannot certify any of those. It makes no claim about runtime overhead of the indirection.

## Measurements

Each row uses within-guest comparisons on Linux AArch64, one vCPU, GCC 13.3.0, GNU Binutils 2.42, nvcc 13.0.88 and cuobjdump 13.0.85. A recompiles all arithmetic entries. B reuses the prepared object. Each checked sample includes CUDA compilation, host compilation, link, host checks, resource and machine-code checks. Times are separate medians of two-call means in milliseconds. Percentages are medians of the paired elapsed reductions.

| Audit method | Guest, incremental link order | Full ms | Incremental ms | Build only saved | Including checks saved |
|---|---|---:|---:|---:|---:|
| [Direct](direct/table.txt) | 1, original first | 1056.27 | 839.77 | 58.73% | 20.40% |
| Direct | 2, new first | 1057.77 | 842.40 | 58.58% | 20.44% |
| [Original device images cached](cached/table.txt) | 1, original first | 885.80 | 473.60 | 58.75% | 46.55% |
| Original device images cached | 2, new first | 884.98 | 474.90 | 58.64% | 46.35% |

**Verification changed the answer.** Direct disassembly and the other checks cost 43–44% more on the incremental build. It includes an additional device image. The second experiment extracted all device images into fresh temporary directories and checked their exact bytes against a verified cache of the original inputs. Only exact matches in that process can reuse an instruction listing. All other images are disassembled from scratch. Both arms use the same original cache. No edited image is retained for the next trial. The host and resource checks still run.

On an unchanged linked file we separately compared the direct and cached checks, including extraction, in the two cached guests. Median audit savings ranged from 43.0% to 43.2% by guest and order on the full image, and 64.2% to 64.9% on the incremental one. These comparisons used the new-first incremental file in both guests. The full case still benefited because a 1,488-byte device image with no functions matched. Extraction also changes the command path, so the result does not isolate a single cause.

**Costs and scope.** The original object costs 438,688 bytes and took 676–689 ms to build and hash. The extra linked code grew the file by 1,880–1,904 bytes. The second method retained 196,600 bytes of input images plus their maps and needed 371–374 ms to initialize that data, excluding the initial direct check whose time was not recorded. The comparisons start from an existing prepared build with warm filesystem caches. They do not measure total cold setup. The checked-in logs retain aggregate digests and assertion outcomes, not binaries. Host compile and link times alone showed no consistent improvement.

## Replay

Run the scores from this directory with Python 3.10 or newer. Only the fresh compiler experiment needs CUDA tools.

```sh
python3 -IBS direct/score.py direct/first.jsonl direct/second.jsonl
python3 -IBS cached/score.py cached/first.jsonl cached/second.jsonl
```

Each schedule contains eight AA and eight AB quartets with equal ABBA and BAAB counts. AA runs the full build in both positions. A sample stores CUDA compile, host compile, link, check, and total elapsed nanoseconds, then the image size and instruction/resource signature. For a given phase, compute 100 × (1 − B sum / A sum) per quartet and report the median. The threshold is the largest of 1% and both absolute AA order medians. Both treatment order medians must beat it in both guests. Fixed-file validation has four quartets of each kind per guest and uses the same rule.

To repeat, use the matching one-vCPU Linux AArch64 environment and versions above, with nvcc, cuobjdump, g++, readelf and nm on PATH. The checks are intentionally specific to this fixture and compiler layout. Run schedules in fresh environments for comparison. Use `direct` or `cached`.

```sh
python3 -IBS repeat.py cached > local1.jsonl
python3 -IBS repeat.py cached --reverse > local2.jsonl
python3 -IBS cached/score.py local1.jsonl local2.jsonl
```
