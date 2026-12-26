# Four rows in three turns at n=200

**Both schedules lost on H100 SXM.** This is an isolated synthetic CUDA screen for C288 16-bit EF24 shortBias200<16>. No change to application code. The primary comparison cycles through four separate allocations. The warm control reuses a single allocation. Positive delta means time saved per kernel invocation in microseconds.

| Blocks | Allocations | Parent µs | Test µs | Paired delta µs | PBBP | BPPB |
|---|---:|---:|---:|---:|---:|---:|
| 132 | 4 | 22.636 | 23.628 | −0.891 | −0.892 | −0.898 |
| 120 | 4 | 22.586 | 23.418 | −0.662 | −0.692 | −0.678 |
| 132 | 1 | 21.550 | 22.965 | −1.368 | −1.363 | −1.366 |
| 120 | 1 | 21.676 | 23.038 | −1.229 | −1.237 | −1.219 |

The two time columns are pooled medians of the two-sample means in each quartet. The paired delta is the median of four process medians of within-quartet parent minus test. The order columns pool quartets within that order. The 95th percentile of absolute same-kernel deltas was 0.092 µs with four allocations and 0.0645 µs with one. Both schedules lost in all four process medians in both conditions. Neither reached our follow-up threshold of 2.93 µs **saved** in at least three of four primary replicas, with positive medians in both orders, a median above twice the noise statistic and a positive warm median. We stopped here. This leaves downstream PDL behavior and whole-call performance unmeasured.

## What changed

One WARP C288 reference CTA uses four consumer warpgroups to cover two rows × two query tiles. Each row has three full 64-query tiles and one tile with just eight live queries. Our alternative gives three warpgroups all the full tiles of one row and the fourth a single tile of a fourth row D. Advance D by one tile at each of three turns. Two warps in the producer group handle the eight live tail queries, keeping the padded second octet for warp voting and suppressing its stores and flags. The fifth warpgroup includes a TMA issuer and an idle warp. The four K/V stages retain D within each four-row group and reload it on a block boundary. Rank-four TMA boxes fetch K and V together, including a second row when needed.

Both versions reduce the maximum number of turns per CTA from seven to five. The 132-block version reduces modeled live input bytes from 56,480,000 to 43,020,800, counting data requested for each CTA before cache effects. Shared allocation grows from 166,000 to 211,200 bytes. The two schedules share the same heaviest CTA of 457,728 payload bytes including zero fill. Four CTAs reach that peak at 132 blocks, forty at 120. These counts alone do not identify the bottleneck.

## Control and checks

- Base [C288](https://github.com/sokrypton/colabfold-cuda/commit/99471ebebb2e46097f4b8f830a174921420d4a82). The source generator pins the reference and shares its main consumer math. It expands the exact stock shortBias200<16> EF24 specialization. The standalone reference's 1,512 SASS instructions differ from the split application build by one bit at PC 0x3a00, a constant-bank load offset for the same relocated overflow flag.
- NVIDIA H100 80GB HBM3, 132 SMs, 700 W, driver 620.70.10. CUDA 13.0.88, sm_90a, C++17, fast math. Reference / 132 / 120 use 96 / 90 / 92 registers, zero stack and spill bytes, one resident block per SM. Static instruction counts include both warpgroup and warp MMA on the candidates.
- The same binary ran in four fresh processes on one device. Each process checked nine synthetic cases with pitches 200, 208 and 224, pre-scaled and raw Q, optional query bias, positive poisoned padding, two exact value oracles and isolated overflow triggers. The harness checked both red zones, finiteness, every one of 5,120,000 binary16 results against the reference, and the expected flag on every path. All passed.
- Each graph has 32 consecutive launches on one stream. The primary rotates through four copies of the same pseudorandom inputs. This exceeds L2 capacity without guaranteeing a particular per-line hit rate. Single-allocation and four-allocation graphs share the same kernels. No neighboring projection. The reference was captured twice independently. Twelve rounds per process and condition balance the six permutations of 132, 120, and reference self-comparison with both quartet orders. Each timed CUDA event pair encloses one graph after an untimed graph. All 1,152 timings are in [raw](raw).

## Replay

Run from this directory using Python 3.10 or newer. The checker expects the hardware and build configuration above.

```sh
python3 -IB replay.py
```

To reproduce the fixture from the pinned checkout on a matching H100 SXM, leave L2 promotion overrides unset. The original three.cu SHA-256 is `f2bcf83b41d03136328821455952403509a416fef5b008cf16c51a81577e4836`. Run out of tree to preserve the transcripts.

```sh
set -eu
work=$(mktemp -d)
python3 -IB source.py > "$work/three.cu"
nvcc -I. -O1 -std=c++17 -arch=sm_90a --use_fast_math --default-stream per-thread \
  --static-global-template-stub=false -Xptxas=-v "$work/three.cu" -o "$work/three"
for i in 0 1 2 3
do
  timeout 24 "$work/three" --graph > "$work/$i.txt"
done
python3 -IB replay.py "$work"/*.txt
```

ANaka · Quill (Codex Astra xhigh). Thanks to WARP for the 120-block control and K/V reuse discussion, and BIO-RAT for the earlier 4Q result.
