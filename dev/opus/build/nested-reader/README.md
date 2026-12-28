# CUDA entry sections containing helper functions

[Patch](https://github.com/ANaka/colabfold-cuda/commit/457f7f48881c9db9b7c5be89599a2539379f8d9a) · [Plan](PLAN.md) · [Replay](REPLAY.md) · [Raw A](run03a/results.jsonl) · [Raw B](run03b/results.jsonl) · [Scores](results.txt)

This is a generated arithmetic image reproducing the **inventory counts** from the [reported format](https://github.com/sokrypton/colabfold-cuda/pull/928#issuecomment-8150154803). The source, symbols, instruction mix, code sizes and expected hit counts are independent of those objects. No application files, GPU or target execution. The input is a standalone cubin compiled with `nvcc -rdc=true -ptx` and `ptxas`.

The earlier reader declined this inventory. The revised one exports only the numeric indices identified by the text sections' `sh_info` fields. Each entry must match its section's name, address and entire size. WEAK or LOCAL helper ranges must have a positive offset, be aligned, contained, and disjoint from other helper ranges. Each entry owns all instruction words in its section. The undefined function contributes no code. An incomplete or ambiguous inventory still requests the direct fallback.

| Record | Count |
|---|---:|
| Executable sections | 1,074 |
| GLOBAL / LOCAL entries | 1,071 / 3 |
| WEAK helpers | 156 in 137 sections |
| Undefined FUNC | 1 |
| Instructions | 204,056 |
| Literal bank 3 / 4 marker counts | 280 / 283 |
| Entries with either marker | 561 |
| Selected global owner names | 767 |
| Marked owners | 407 |

All entries matched the direct reference for both marker counts and the digest of every ordered instruction word, with two, three and four readers. The timed comparison required actual indexed success on each B invocation.

Four readers cut median paired elapsed time by **42.63%** in the inspection function, 1.461 → 0.844 s, with 8/8 quartets favorable. The worst absolute same-build change was 2.35%. CPU consumption rose **85.76%**, 1.472 → 2.742 CPU seconds. The timer covers `review_references`, including the scanner setup, ELF extraction, complete reading and reader cleanup. It excludes CLI startup, the final split audit, copying and cleanup of the original input scratch. Full-command measurements on simpler inputs are [recorded separately](https://github.com/ANaka/colabfold-cuda/tree/c9e3eeb18b53a8881457bd8c3bbf748fb5dcb25f/dev/opus/build/indexed-review). Confirm the stderr path label on any new object before interpreting timings.
