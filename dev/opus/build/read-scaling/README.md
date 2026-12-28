# When are extra diagnostic readers worth it?

This tests [627001ff](https://github.com/ANaka/colabfold-cuda/commit/627001ffd9fa360e18c65c41f608aa0c797e3c24) on top of the [reader timeout](https://github.com/ANaka/colabfold-cuda/commit/8e6fe04e7efd372a5740b45dc83d9a889f1bf422). Two changed input limits allow an explicit request of up to eight readers. The default stays one direct reader. All tests use generated arithmetic on eight-vCPU Linux ARM64 guests with CUDA 13.0 binary tools. No generated program runs.

## 31 MB of text sections in one synthetic object

[Plan](object/PLAN.md) · [Results](object/results.txt) · [Reproduction](REPLAY.md) · [Samples](object/run00b/results.jsonl) · [First boot](object/run01a/results.jsonl) · [Second boot](object/run01b/results.jsonl)

| Readers | Time | CPU | Time saved vs 4 | Extra CPU vs 4 | Sampled peak PSS |
|---:|---:|---:|---:|---:|---:|
| 4 | 5.091 s | 16.868 s | — | — | 1,970 MiB |
| 5 | 4.537 s | 17.413 s | 11.14% | 3.09% | 2,112 MiB |
| 6 | 4.211 s | 18.210 s | 17.45% | 8.34% | 2,255 MiB |
| 8 | 3.674 s | 18.985 s | 28.07% | 12.52% | 2,539 MiB |

Eight readers saved a paired median 1.423 seconds at an additional 2.106 CPU seconds per review. All eight blocks improved, with time savings of 26.73–29.57%. The largest absolute four-reader A/A effect was 2.18%. The fixture has 1,074 entries, 156 nested helper symbols and 1,939,640 instructions. Every grouping reproduced the direct instruction digests and markers. All timed calls returned the expected 407 selected owners.

The timed function includes image extraction, parsing, disassembly and cleanup. Input copying, Python startup and the rest of the audit are outside the timer. Arm times are medians and percentage changes use paired medians. Peak proportional memory comes from one separately sampled run at each count, with intervals reaching 691 ms between observations. Treat peaks as estimates. The CPU and memory cost can make lower counts preferable.

## Full commands on completed synthetic slots

[Plan](cli/PLAN.md) · [Results](cli/results.txt) · [First boot](cli/run04a/results.jsonl) · [Second boot](cli/run04b/results.jsonl)

| Slot | 4 readers | 8 readers | Paired saved | Worst absolute A/A | Wins | Extra child CPU |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 0.599 s | 0.495 s | 17.37% | 1.88% | 16/16 | 48.78% |
| Uneven | 0.695 s | 0.561 s | 19.18% | 1.60% | 16/16 | 42.98% |

All 324 invocations returned the expected output across both modes. The small direct fallback was a correctness control only. Both compiler suites passed. Sampled summed RSS rose from 451 to 774 MiB and 481 to 806 MiB on the larger slots. This measure can double-count shared pages and miss short peaks. The additional CPU cost on these smaller examples is roughly a second per call to save 0.10–0.13 seconds elapsed.

Use the wider option only when elapsed time is the constraint and resources are available. These are independent comparisons against four readers on the same eight-vCPU guest. The original direct-reader comparisons on four-vCPU guests cannot be combined with them. No timing of an application or archived project object is claimed.
