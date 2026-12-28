# Faster address calculation in the Hopper bandwidth probe

These are the comparison programs and all recorded CUDA event timings. Only a final blank line was removed from the archived sources. The candidate changes [dev/probes/sol.cu](../sol.cu) from [2223d14d](https://github.com/sokrypton/colabfold-cuda/blob/2223d14d2b5c54536e68ab26dc00dd0f6256b57b/dev/probes/sol.cu). Both sessions used an H100 80GB HBM3, 132 SMs, 700 W power limit, and nvcc 13.0.88. The provider may have assigned the same physical card. No ratio crosses sessions.

## Check the numbers

Run `python3 replay.py` in this directory. Columns A ms and X ms are separate medians of two-call means. The gain is the median of the **within-quartet** percentages `100 × (A ms / X ms − 1)`. Dividing the two displayed medians can give a different answer.

| Grid | Pilot C | Repeat C | Repeat ABBA | Repeat BAAB | Largest absolute repeat A/A |
|---:|---:|---:|---:|---:|---:|
| 1 | +41.29% | +41.44% | +41.45% | +41.39% | 0.23% |
| 33 | +11.82% | +13.86% | +14.90% | +11.55% | 6.70% |
| 132 | +10.33% | +10.50% | +9.35% | +11.00% | 5.99% |

A trial row contains the round, grid, comparator, order, and four individual times in ms. In the order field A denotes the original and B denotes the comparator, including when the comparator is A itself.

* **A** runs the original address expression with a runtime divisor. A/A measures same-code variation.
* **B** carries a half-tile offset across iterations and wraps by subtraction.
* **C** keeps the original address expression and makes the buffer height constant. The [pilot](pilot.cu) substituted a literal. The [repeat](repeat.cu) instantiates the proposed template. All 480 64-bit words of its disassembly matched the standalone candidate in the same build. Both A and C retained eight TMA load sites. Registers fell from 20 to 5 with no spills.

The pilot used 16 quartets per comparison per grid. Grid order rotated, but comparator order within a grid stayed fixed. The repeat used 24 quartets and crossed all six comparator orders with both timing orders in each half. No timing outliers were removed. At 132 blocks, five of the 24 repeat C gains fall within the largest absolute A/A shift. The smallest is 1.37%. The two order medians clear that range. The two alternatives were each paired with A, so the test does not decide which of B and C is faster.

## Reproduce

The first lines of the source files preserve the original probe comments. From this directory on the matching H100, build the comparison with the following commands.

```sh
nvcc -std=c++17 -O2 -gencode=arch=compute_90a,code=sm_90a -Xptxas=-v repeat.cu -o repeat -lcuda
./repeat > new.txt
python3 replay.py new.txt 24
```

Use `pilot.cu` and 16 for the first design. That isolated program also compiled with `-arch=sm_90a` in the pilot. The complete upstream probe has Hopper-specific tensor instructions. On CUDA 13.0.88 the shorthand also asked for plain `compute_90` and assembly failed. The explicit target built both full files.

Each kernel requests 8 × 16 KiB per iteration for 4,000 iterations per block, with the original map, swizzle and wait. Separate check launches compare every terminal shared buffer to a CPU reference at 13 stopping points. Distinct 16-byte row tags repeat across each row, so this checks the row and tile selection but cannot detect a permutation of those groups within a row. The timed paths have no validation stores.

The measured quantity is requested payload divided by event time. Blocks can request the same source data. For example the 132-block grid issues 1,056 requests per logical iteration spanning just 73 distinct source tiles. Hardware traffic, application latency and end-to-end speed require separate measurements.
