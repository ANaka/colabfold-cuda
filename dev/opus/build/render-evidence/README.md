# Faster replay of partition assignments

[Candidate 2acb99c4](https://github.com/ANaka/colabfold-cuda/commit/2acb99c43cc0abdd7854b02d4fc530282380bf17) keeps up to 256 exact pairs of demangled arguments and original casts while rendering one assignment. That phase returns the count and rows so its temporary data can be released before writing. One pass through the sorted rows records the indices each part owns. Each include still contains the declarations of all other parts. Copying and joining the declaration list still takes time proportional to the file being written.

## Elapsed results

Original 139a7b96 vs the proposed change. Whole fresh `warp-split.py --replay` processes on synthetic metadata and inert binary placeholders, including startup, GNU c++filt, file generation, byte comparisons and final audit. No compiled code, GPU execution or application timing. All measurements used one ARM Linux vCPU in offline guests.

| Synthetic input | 24 sides, original → proposed | Paired time saved | Worst absolute A/A | Saved at 10 sides | Saved at 2 sides |
|---|---:|---:|---:|---:|---:|
| 11,585 entries, one int | 87.06 → 75.16 ms | 13.52% | 1.91% | 10.55% | 8.28% |
| 11,585 entries, 64 signatures | 141.65 → 96.95 ms | 31.59% | 3.75% | 31.99% | 31.31% |
| Same, last 17 recovered | 195.36 → 150.18 ms | 23.32% | 1.69% | 21.68% | 21.36% |
| 11,585 unique signatures | 141.28 → 136.91 ms | 3.13% | 1.33% | 0.78% | −0.61% |
| 512 entries, last 17 recovered | 29.23 → 28.92 ms | 1.61% | 3.55% | 1.23% | 0.65% |

[24 sides](final10) were primary. [Ten](ten10) and [two](two10) were secondary. Each has two fresh guests, including 160 timed commands per guest. Median wall times shown are medians of the two per-arm measurements averaged within each treatment quartet. The reported percent is the median of the eight within-quartet savings.

The first two rows were prespecified targets. Both improved in 8/8 pairs at each side count. Each guest-by-order median exceeded both 5% and the largest absolute A/A quartet change. The recovered 64-signature case also passed. The unique and small rows missed that threshold. The two-side unique case lost about 0.75 ms. Repeated tuples help. Cycling through more than 256 distinct pairs can miss the cache on every request.

The single-int fixture repeats `int` across all entries. The 64-signature fixture cycles through synthetic types with by-value const, pointer, unsigned long and double arguments. The unique case uses a distinct by-value type on every row. The metadata generators and the separate checkers construct the expected byte streams independently, including CRC32 placement and declaration order. The three directories contain the same producer with the side count and diagnostic filenames adapted to the layout.

## Replay

In this directory, run the following on Python 3.10 or newer. The first command checks the evidence without a compiler. The second also tests both assignment implementations against synthetic inputs using a trusted local checkout of the original source. It needs the sibling `warp-pins.py`. The tests check qualifiers, nested arguments, empty argument lists, family and pin handling, all side counts 1–64, sparse and dense layouts, stable sort ties, partial writes, failed parsing and cases that exceed cache capacity.

```sh
python3 -IBS check.py
python3 -IBS check.py /path/to/139a7b96/dev/opus/build/warp-split.py
```

These tests passed in CPython 3.10.9, 3.11.17, 3.12.15, 3.13.17 and 3.14.9. Each independent checker rebuilds expected input and assignment digests, checks the exact run schedule and six deliberate rejections, and recomputes the timing gate. The unchanged input trees are checked by before/after hashes in the producer. All 960 timed commands returned the expected output. The six refusal cases cover include, owner names, report contents, assignment digest, malformed registration and unsettled pins.

## Extra memory

[Heap observations](tests/heap.jsonl) use Python 3.12, prepared text, a simulated demangler and a UTF-8 stream with a hash sink. The peak traced Python allocation during one assignment with 4,096 entries, 16 type pairs and 25 sides went from 3,325 to 2,674 KiB. A 320-entry case with long unique types went from 742 to 733 KiB. The cache is bounded by entry count. The measurement excludes external programs and inputs created before tracing. It does not estimate process RSS or impose a fixed memory ceiling.

```sh
python3 -IBS tests/heap.py /path/to/139a7b96/dev/opus/build/warp-split.py ../warp-split.py
```

## Collecting new data

Use fresh disposable one-vCPU Linux guests with GNU binutils and the Python standard library. Copy `measure.py` for the layout, the three original helpers `warp-split.py`, `warp-pins.py` and `warp-stage.py`, and the proposed `warp-split.py` renamed `changed-split.txt` into an isolated directory. Write a single run name without a trailing newline to `order.txt`. Use `run10a` for the untimed readiness check, then `run11a` and `run11b` in separate guests. Verify the files against the stored manifests. Run `LC_ALL=C python3 -IBS measure.py >results.jsonl 2>errors.log` there. The bundled `start.sh` records the original guest environment. For newly collected data use the layout's `score.py` with both log paths, since the independent replay pins the published input manifests and pilot hashes.
