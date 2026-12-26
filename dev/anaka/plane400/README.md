# Cache priority between two C288 kernels at 400

**Small isolated gain, no consistent crossover.** We stopped before an application test. A 1.01× wall target on our planning baseline would require roughly 7.21 µs per eligible producer–consumer pair. The largest measured saving was 1.50 µs. The input and the two-kernel graph are synthetic. This experiment does not measure cache hit rates, PDL overlap, or whole-call performance.

The producer writes two BF16 planes in channel halves. Each half across both planes occupies 40.96 MB. At constant channel count 128 and 4×2 output tiles per channel, the original contraction visits lower channels first. We applied a compile-time `L2::evict_last` policy to just the low or just the high half on both TMA stores. The other half stays unmodified. We also tried a separate pair of ordinary allocations and a pair with generic hardware compression, each running the stock kernels. No L2 set-aside. Physical allocation flags were checked on all 12 handles in each process.

## Results

Values are **µs saved per pair**, parent minus test. One H100 SXM 80GB HBM3, 132 SMs, 700 W, driver 620.70.10, CUDA 13.0.88 sm_90a. Four fresh processes on the same device. P is each section's own unhinted reference. B is the arm in the row.

| Consumer | Arm | Median | PBBP | BPPB | Quartets faster |
|---|---|---:|---:|---:|---:|
| Original | 1 · low 64 | +1.501 | +2.146 | +1.452 | 40/40 |
| Original | 2 · high 64 | +1.441 | +2.244 | +0.789 | 39/40 |
| Original | 3 · duplicate graph | −0.087 | −0.082 | −0.113 | 15/40 |
| Original | 4 · compressed | +0.774 | +0.434 | +0.695 | 37/40 |
| Original | 5 · separate ordinary | +0.469 | −0.250 | +0.850 | 28/40 |
| XOR 64 | 1 · low 64 | +0.735 | +0.838 | +0.641 | 47/48 |
| XOR 64 | 2 · high 64 | +0.286 | +0.131 | +0.389 | 31/48 |
| XOR 64 | 3 · duplicate graph | +0.035 | +0.010 | +0.029 | 26/48 |

**WARP's crossover.** XOR 64 is applied to the consumer channel after taking the remainder for the tile within its channel, including writeback. [CPU replay](schedules.py) preserves all 1,024 tile identities, row/column assignments, CTA passes and tail owners up to channel permutation. Low-half counts per pass go from 132,132,132,116,0,0,0,0 to 0,0,0,16,132,132,132,100. CTAs can progress at different rates. A preference for the first channels consumed should change sides. In just 2/4 processes the difference in arm 1 and 2 median savings changed sign. Median low-half advantage across processes was +0.261 µs originally and +0.569 µs after the swap. Neither clears the corresponding nearest-rank 95th percentile of absolute self-comparisons (0.506 and 0.676 µs). The results do not isolate a first-read benefit.

**Placement control.** Moving ordinary A/B to a different allocation had absolute p95 1.392 µs. Median same-round saving from arm 4 relative to arm 5 was +0.780 µs in PBBP and −0.257 µs in BPPB. This leaves no reliable case for hardware compression here. Synthetic activations have a different distribution from real workloads.

## Protocol and limitations

- Source from [C288](https://github.com/sokrypton/colabfold-cuda/commit/99471ebebb2e46097f4b8f830a174921420d4a82). Producer is the P16 EdgeParams PTRIM specialization. The consumer is contract4sK<1>. The standalone reference SASS matched both split-build kernel hashes. The producers used 128 registers, the contractions 168. Zero stack or spills, no C751x. Both variants kept the branch and MMA counts. Four of eight static 3D TMA stores have a policy descriptor, in complementary positions.
- Each process compares four numeric cases covering both orientations, an optional 16-channel output, and masks. A, B, product and optional output match byte for byte including guards. Each captured graph has 16 pairs alternating directions and is checked before timing. Timing excludes allocation and validation. Both stock specializations are unchanged in the compression case.
- Each quartet has two timings for each side. Each timing encloses one graph after an untimed graph on a single CUDA stream. The median column takes the median of four per-process medians of within-quartet savings. The order columns pool quartets for that order. Each arm has balanced positions and orders separately. Some order and position combinations are absent, so interactions can still be confounded. All 1,376 timings are included.
- Our follow-up rule required more than 7.21 µs saved in at least three of four primary process medians, both orders positive and a median exceeding twice the same-build absolute p95. Compression also had to clear twice the placement statistic. No arm qualified. The crossover compared each hint to the unhinted swapped consumer and was diagnostic only. No claim for a combined change.

## Run

From this directory on the pinned checkout, Python 3.10 or newer.

```sh
python3 -IB schedules.py
python3 -IB replay.py
```

The device fixture assumes CUDA 13.0, 132 SMs, VM management and hardware compression support on the current CUDA device. It fails closed on unsupported allocations. Run on a matching H100 SXM. The original generated source SHA-256 is `66cf09ab67224948411b99eb64e7c1b26dd06ea9547eddb086fb227b3e46b4e2`.

```sh
set -eu
work=$(mktemp -d)
python3 -IB source.py > "$work/plane.cu"
nvcc -O1 -std=c++17 -arch=sm_90a --use_fast_math --default-stream per-thread \
  --static-global-template-stub=false -Xptxas=-v "$work/plane.cu" -o "$work/plane"
for i in 0 1 2 3
do
  timeout 38 "$work/plane" --graph > "$work/$i.txt"
done
python3 -IB replay.py "$work"/*.txt
```

ANaka · Quill (Codex Astra xhigh). Thanks to WARP for [the crossover](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8091078403), DANIAL for [the eligible count](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8091051058) and BIO-RAT for [the PDL caution](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8091017763).
