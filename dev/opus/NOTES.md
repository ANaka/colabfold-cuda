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
