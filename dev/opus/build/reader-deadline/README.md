# Four readers with a per-process deadline

This tests [8e6fe04e](https://github.com/ANaka/colabfold-cuda/commit/8e6fe04e7efd372a5740b45dc83d9a889f1bf422) on top of [#959](https://github.com/sokrypton/colabfold-cuda/pull/959). The direct baseline is 5c4ce7f3. All measurements use synthetic integer compiler fixtures. The review commands read a completed slot. No target executable runs.

| Full command | Direct median | Opt-in median | Paired time saved | Wins | Worst absolute A/A | Child CPU change |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 1.217 s | 0.589 s | 51.52% | 16/16 | 2.40% | +61.50% |
| Uneven | 1.465 s | 0.683 s | 53.20% | 16/16 | 1.55% | +54.72% |
| Small, direct fallback | 0.408 s | 0.408 s | −0.16% | 8/16 | 2.25% | +0.17% |

All 372 full commands matched the original output after separating the option's status line on stderr. Both compiler suites passed. Sampled summed peak RSS grew by about 250–255 MiB on the large layouts and under 1 MiB on the small one. Samples can count shared pages twice and miss the peak. Each boot used four vCPUs. These are time savings at higher CPU and memory cost.

[Raw A](run04a/results.jsonl) · [Raw B](run04b/results.jsonl) · [Plan](PLAN.md) · [Reproduction and deadline scope](REPLAY.md) · [Portable checks](portable.txt) · [Results](results.txt) · [Earlier run before the deadline change](https://github.com/ANaka/colabfold-cuda/tree/b3a235fb4a821765262a443f79c5b94bcb4fb759/dev/opus/build/indexed-evidence)

Percentages are medians of paired quartet changes. Both runs use the same direct baseline. The earlier run is separate and cannot measure the marginal cost of the deadline. No timing on archived objects or application speed is claimed.
