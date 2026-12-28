# Standalone Hopper tensor-core probe

The experiment compares [the drained control](control.cu) against [the single-warpgroup change](../sol.cu). Both have a shared-memory publication fence before the CTA barrier. The control is 0489013, the candidate 60cbc65. Their common parent 2223d14d lacks those proxy fences and was excluded from the timing comparison. Neither binary includes the separate TMA patch.

## Replay

Run `python3 score.py` in this directory with assertions enabled. [timings.txt](timings.txt) contains all 96 invocations in chronological order, in blocks of four. Each line contains `times [round, comparison, order, rows]`. Comparison 0 uses the same binary at all four positions. Comparison 1 uses both binaries. Each row contains process elapsed seconds followed by eight printed T MAC/s values in this order.

- FP16 with 1, 2 and 4 warpgroups
- E4M3 with 1, 2 and 4 warpgroups
- E4M3 with varying operand addresses and 1 and 2 warpgroups

For a given row, the work per call is constant. In each block, divide the sum of reciprocal A rates by the sum of reciprocal B rates, subtract one, and convert to percent. This pairs the two mean times up to rate printing precision. Wall time uses elapsed seconds directly and reports the percentage reduction. The pooled and order-specific numbers below are medians of these block measurements. The A/A column is the larger absolute order median for the same executable on both sides.

| Row | Rate gain | ABBA | BAAB | A/A |
|---|---:|---:|---:|---:|
| FP16 ×1 | +5.44% | +5.43% | +5.45% | 0.04% |
| FP16 ×2 | −0.09% | +0.55% | −0.33% | 0.80% |
| FP16 ×4 | −0.52% | −0.86% | +0.41% | 0.89% |
| E4M3 ×1 | +4.96% | +3.79% | +5.38% | 1.99% |
| E4M3 ×2 | −0.47% | −1.66% | −0.23% | 1.00% |
| E4M3 ×4 | −0.50% | −0.08% | −0.50% | 0.28% |
| Walked E4M3 ×1 | +7.53% | +7.53% | +7.63% | 0.66% |
| Walked E4M3 ×2 | −0.11% | +0.05% | −0.20% | 0.53% |

The three one-warpgroup rows were the targets before this run. Each cleared 1% and both absolute same-code order medians in each order. One fixed E4M3 ×1 block lost 1.34%. The five multi-warpgroup listings match between binaries. Their median rates shifted down 0.09–0.52%. No row lost 1% in both orders. A timing screen cannot prove the absence of a small regression. Whole-process elapsed savings were −0.76% and +2.33% by order, within the largest same-code order shift of 3.03%. These measurements do not establish faster whole-program execution, higher peak across warpgroup counts, or application gains.

## Reproduce on a local machine

With CUDA 13.0.88 on PATH, `python3 run.py > compile.log` compiles the three programs, checks the instruction schedule and prints the disassembly. The runner uses an explicit `-gencode=arch=compute_90a,code=sm_90a`. The original header's shorthand also targeted a plain architecture on this toolchain. The compiler emits C7519 and inserts additional WARPGROUP.ARRIVE instructions. The changed code allows one outstanding group and drains before reading results. The five other listings match by normalized disassembly, which excludes instruction encodings.

On an otherwise idle H100 SXM 80 GB with 132 SMs, `python3 run.py --run-on-h100 > trial.log` runs the checks and timings. Use `python3 score.py trial.log` to replay. The recorded session used driver 620.70.10 at a 700 W power limit. The runner loads the same three sources from disk here. The original runner embedded their contents. [checks.txt](checks.txt) contains SHA-256 source and disassembly digests, C7519 diagnostics, nonzero samples and per-row comparison counts.

## Verification limits

The printed rows use the original zero-filled buffers. The separate [checker](checked.cu) substitutes all-one and signed inputs, exports all 64 accumulator entries per lane and tests 16 loop depths through 20,000. It prefills output memory with a NaN pattern. All 45,121,536 pairwise comparisons matched the drained implementation bitwise. FP16 and the short E4M3 tests through depth 16 also matched exact sums. Longer E4M3 tests check schedule equivalence and finite signed bounds only. For example, all-one E4M3 reached 16,384 at depth 32 and stayed there at every later sampled depth, even as the mathematical sum rose. This precision limit makes an exact-sum test unsuitable for these long E4M3 chains.
