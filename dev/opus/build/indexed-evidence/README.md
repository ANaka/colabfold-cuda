# Optional parallel readers for main-pin review

[02e5516e](https://github.com/ANaka/colabfold-cuda/commit/02e5516e8c459c0af115b58045df2effe0645f29) against the [integrated 5c4ce7f3](https://github.com/sokrypton/colabfold-cuda/commit/5c4ce7f3c4d885936f69b2786cea9edd9803cd92) · [Plan](PLAN.md) · [Reproduction](REPLAY.md) · [Saved scores](results.txt)

On two generated integer fixtures, four readers finished the complete advisory review command about twice as fast as the original direct scan. Spare CPU and memory are needed. Direct remains the default. The small fixture took the direct fallback and remained within noise.

| Generated input | Original → four readers | Median paired time saved | Max absolute A/A | Wins | Extra child CPU | Sampled summed RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Uniform 512 steps | 1.229 → 0.590 s | 51.99% | 1.91% | 16/16 | 59.96% | 201 → 451 |
| Uneven 256–1024 steps | 1.488 → 0.683 s | 53.80% | 2.48% | 16/16 | 52.44% | 226 → 480 |
| Small 96 steps | 0.413 → 0.412 s | 0.02% | 2.30% | 8/16 | within noise | 119 → 120 |

The two primary comparisons won in every measured quartet across boots, both orders and both output modes. Each time column uses the median of the two-call means per arm. Paired percentages are calculated before taking the median. Full command timing includes startup, split audit, hashing, copying the object, extraction, inventory, disassembly and cleanup. Peak RSS is sampled separately and can double count shared pages or miss short peaks.

The two four-vCPU Linux guests each compiled fresh arithmetic-only examples with 128 specializations. Of 96 main owners, 40 referenced the counter directly and 56 did not. Both guests produced matching instruction fingerprints and resource reports. Both output modes agreed with the direct answer on every check. There were 372 total calls, including 288 timed commands. The tool left each original slot unchanged. The compiler regression suite passed in both guests. Empty archives supplied two unused library flags. No executable produced by the compiler ran.

These results apply to completed-slot review only. No whole-build, archived-image or GPU speedup follows from these timings.

## Separate experiments

* [Larger generated image at 31 MB](https://github.com/ANaka/colabfold-cuda/tree/0a402b35bd10a17c3064bfef5e07890db43ae4f2/dev/opus/build/large-reader). Timings of the review function alone with one to four readers at 457f7f48.
* [Marker search change](https://github.com/ANaka/colabfold-cuda/tree/76210ffa2219a89ae5a703844deba0d2e32b4fbe/dev/opus/build/marker-study). Eight further paired wins over 457f7f48 and 952 parser comparisons.
* [Independent inventory check on C334–336](https://github.com/sokrypton/colabfold-cuda/pull/928#issuecomment-8150846927). WARP checked the earlier layout and grouping independently without executing this branch.
