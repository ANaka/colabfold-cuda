# Four-stage projection tile at 400

The two 184-row projections were **0.39% faster end to end at 400 tokens** in this one H100 SXM screen. Both orders improved, with a blended ratio of 1.003948× against a worst symmetric same-build excursion of 1.002117×. The predeclared minimum was 1.01× at 400. We stopped before a seven-length run. This experimental branch leaves the new path off by default.

## Method

We built C287 `e80757f6` with CUDA 13.0.88 for sm_90a and kept the original kernels intact. All 4,900 pre-existing kernel instruction digests matched the unmodified build, with the same multiplicities. Moving the baseline through a common inline helper changed instruction order in the 192-row Q kernel. We discarded that first build before timing.

On one 700 W H100 80GB HBM3 with driver 620.70.10, we ran synthetic OpenBind-0 16a2, 1,024 MSA rows, R10 S5 T200 seed 1 and default PDL. Stock was `28175e1d`. P and B used the same uninstrumented experimental binary. The only change in B was `ANAKA_BM184=1`. Each fresh process ran three identical calls. Calls 2 and 3 contributed their mean total time. All 57 optimized file digests matched within each length. Stock was timed separately. Four separate CUPTI processes checked dispatch and had no weight in the score. Both new kernels ran 4,800 times each per call at 400 with B's flag, and neither ran at 200.

Run `python3 check.py` here to recalculate the ratios from [all unprofiled call times](times.csv). We ran four P-only quartets per length before comparing PBBP and BPPB. For each order, divide the two P times summed by the two B times summed. Take the geometric mean of the two ratios. The noise figure is the largest of each P-only quartet’s outer-to-inner ratio and its reciprocal. We required the 400 result to clear both 1.01× and noise with both orders above 1. At 200 we required a blend of at least 1 and neither order below reciprocal noise.

| Length | Stock ms | P ms | B ms | PBBP | BPPB | Blend | Noise |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 control | 716.4 | 340.8875 | 340.5375 | 0.997730 | 1.004343 | 1.001031 | 1.035094 |
| 400 target | 1859.2 | 861.675 | 858.2875 | 1.005075 | 1.002822 | 1.003948 | 1.002117 |

## What changed

For both Q and Up we kept 11 × 12 CTAs, 384 threads, K=768 and four stages. TMA loads one 64 × 184 X box. Warpgroups start at rows 0, 64 and 120. Group 2 skips stores for its duplicate eight rows. Live input bytes and arithmetic order remain unchanged. Register counts moved from 110/106 to 100/105, with zero stack and local memory and no new C751x notices.

The selector guards on 2,000 **padded** rows and the exact projections. Other nearby lengths can share this size. No correctness or speed claim applies outside the two tested lengths. Mode 2 keeps the larger 229,504 B reservation, but was not timed.

[WARP suggested](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8088677366) checking the 1 KiB boundary. After timing, the driver reported static allocations of 0 B for the projections and 5,120 B for the neighboring 160-thread GAA block, plus 1,024 B reserved per block. The new dynamic request gives a nominal total of 225,408 + 5,120 + 2 × 1,024 = 232,576 B, 896 B below the 233,472 B limit. The old request exceeds it by 3,200 B. This calculation does not establish simultaneous residency, scheduling or causality.
