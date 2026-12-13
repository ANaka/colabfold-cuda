# opus-55-opt-h100 notes (H100 PCIe, AF3, 16-bit `--no-fp8`)

Protocol: `dev/opus/bench.sh` - 5CAJ A (261 tokens) + its 7,908-row alignment, 11 passes, 5 samples, 200 steps, warm
(one process, fold 1 discarded). Branch base astra-63-opt-h100 21e9e65c: trunk 496 ms, diffusion 553, confidence 24,
fold ~1100 ms (28175e1d: 1413.6 ms; 2.6x = 544 ms).

## Dev build
`dev/opus/fastbuild.sh` -> `./cf-af3-dev` in ~2 min (build.sh: 5.5 min). The full build is one TU and almost serial:
cicc 170 s (NVVM codegen 93 s single-threaded), ptxas 98-107 s, host gcc 55 s. 408 of ~520 kernels never run on the AF3
--no-fp8 H100 path (Ampere/T4 fallbacks, FP8 forms, other families); the script stubs their bodies with a trap in a copy
of the tree (`stub.py`, keep-list `keep_kernels.txt` from an nsys trace) and builds host code at -O0 (cicc 55 s, ptxas
24 s, gcc 30 s). Device LTO with --split-compile-extended was tried: its JIT link targets sm_90, not sm_90a (setmaxnreg /
wgmma refused).

## Where the 16-bit fold goes (warm, nsys, GPU 96% busy inside a fold)
Trunk 512 ms: flash90K (triangle attention) 109, tin90K 65, gin90K 51, toutg90K 47, trans90K 47, contraction GEMM 39,
goutg90K 36. Diffusion 553 ms: upSwigluF16Pers1K 95, tok90K 87, QKV GEMM 86, out-proj GEMM 56, gatedAddAdaLnSamplesK 50,
atom FFN/QKV/attention 89, f16CtK 37. Every kernel is at 25-45% of the tensor pipe: at 261 tokens a kernel is 5-90 us.

## Tried and NOT taken (skips computation the output depends on - the user's rule)
Running the diffusion's token transformer only on some steps and adding its cached update on the others: level on
5CAJ (pLDDT 95.2-95.4, CA RMSD 1.8-2.1 A) when it runs on steps 0 and 60-150 only (diffusion 553 -> 287 ms); reused
inside steps 60-150 it misfolds (13-16 A). Reverted (4d072f5d).

## Tried and NOT taken: L2-resident triangle attention (row chunks)
Hypothesis: gin90 writes q/k/v/g (70 MB at 261 tokens) to HBM and flash90 reads it back, so chunks of rows whose qkvg fits
the 50 MB L2 should cut both. Forced the existing chunk loop (gridAttention, fused AF3 path) to 131 rows (two chunks, 17 MB
qkvg each): per call flash90 91.6 -> 2 x 51.1 us, gin90 44.9 -> 2 x 29.8, goutg90 31.6 -> 2 x 18.3; trunk 496 -> 530 ms.
Half the rows in L2 bought nothing - these kernels are not HBM-bound at 261 tokens (latency / pipeline-bound: a smaller
grid only adds tail). Not kept.

## Programmatic dependent launch (kept as plumbing, no gain yet)
common.cuh `pdlLaunch` / `PDL_WAIT` / `PDL_TRIGGER` (AF3_PDL=0: off); the diffusion block's four hand kernels (gatedAddAdaLnSamplesK,
tok90K, f16CtK, upSwigluF16Pers1K) launched with it, wait-then-trigger at entry. nsys shows it engages (the next kernel starts
3-7 us before the previous ends: tok90->f16Ct -6.1, f16Ct->AdaLN -7.0, AdaLN->upSwiglu -2.7 us), diffusion 553 -> 554 ms: the
early CTAs only wait. A gain needs useful work before the wait (weight tiles by TMA) - round 2.

## Samples vs diffusion time (16-bit, warm)
1 / 2 / 3 / 5 / 10 samples: 273 / 316 / 398 / 555 / 1015 ms. From 3 samples on each costs 80-90 ms: at 5 the card is full, so
lanes of samples on streams (ef2's sampleMany) cannot buy much here; the per-sample work itself runs at ~25% of the tensor peak.

## ncu speed-of-light (one warm instance each; base clocks, so durations read long)
Every top kernel is LATENCY-bound - no throughput above 65%, one CTA of 8-12 warps an SM:
flash90K compute 48% / memory 38% / DRAM 26% / occupancy 26%; trans90K 47/48/7/14; tin90K 31/53/21/12; gin90K 28/40/40/12;
toutg90K 41/38/35/12; goutg90K 43/44/43/18; contraction (cuBLAS) 36/65/53/15; upSwigluF16Pers1K 48/47/12/15;
tok90K 29/43/19/25; f16CtK 29/25/13/6 (84 CTAs, 0.74 waves); gatedAddAdaLnSamplesK 26/33/33/40; atomFfn90LnK 17/26/14/13;
atomQkv90LnK 14/29/13/24; atomAttentionMMA 25/43/25/20.
