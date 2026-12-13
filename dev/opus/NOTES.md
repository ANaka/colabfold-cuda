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

## Round 3 (2026-12-13): what the card is bound by, and six structural tries
- **The fold is POWER-capped**: nvidia-smi every 50 ms through a fold - SW power cap (0x4) active in every busy sample, SM clock
  1530-1545 MHz most of the time (max 1755), ~305 W mean against 350 W. Throughput is energy-bound, not latency-bound.
- **Concurrency buys nothing**: two MPS processes of 3 samples each: 780 ms for 6 samples' diffusion against ~640 ms in one
  process. Sample lanes on streams are dead here.
- **Every level's conditioning batched before sampling** (kept, AF3_PRE_G): -5..-14 ms. The "58 ms" upper bound that pointed
  at it (AF3_TIMING_NOCOND, conditioning GEMMs skipped) was mostly the power cap: zeroed operands draw less, clocks rise.
- **ctln90** (kept, OFF): out/down projection + gated residual + AdaLN in one 4-CTA cluster kernel, LN statistics over DSMEM,
  48-row tiles (112 CTAs, one wave). Exact (95.37). Out projection fused: 26 us effective against f16CtK + AdaLN's 18; down:
  33 against cuBLAS + AdaLN's 18. A whole-row tile streams 590 KB of weights a CTA - L2 delivery, not the pass saved, decides
  it. It needs TMA multicast of the weights across row tiles (a 2-D cluster) to have a chance.
- **cuBLASLt timed algorithm pick** for the 16-bit QKV and down projections (reverted): microbench 12.0 -> 9.9 us on the down
  projection, in the fold within noise.
- **Atom attention one CTA a subset** (4 heads, 256 threads, 330 CTAs in one wave; reverted): +5 ms.
- **Single track**: AF3_ST_FORK=0/1 504.5/495.4 ms - the fork hides 9 of its ~48 ms; the rest delays the pair kernels, which
  take a whole SM a CTA. Graph node priorities (pair kernels raised, or the single track raised; cudaGraphInstantiateFlag-
  UseNodePriority, 680 nodes) change nothing: priority orders pending CTAs, and running ones still hold their SMs. Reverted.
- Merged astra-63-opt-h100's two newest AF3 commits: level here (they are Chai-1's D=64 heads).
- **PDL round 2** (kept): f16CtK and upSwigluF16Pers1K issue their first weight stages before griddepcontrol.wait: 16-bit
  diffusion ~555 -> ~548 ms, exact. The same for tok90's pair-bias tiles (its predecessor is cuBLAS's QKV, which never
  triggers early) and for gatedAddAdaLnSamplesK's conditioning (two load phases instead of one): each +2..+5 ms, reverted.
- **dgemm90's f16CtK in place of cuBLAS** at M = 1305 (AF3_QKV_WIDE, AF3_DOWN16 tried; reverted): QKV +22..+38 ms in every
  tile shape; down projection at best level (BM 192: 549.9 against 551.9) - the PDL chain it would close buys nothing.

## Round: f16 accumulation, lnh90 plain rows, SM reserve, deferred single track (2026-12-13)
- AF3_ACC16 (cuBLAS COMPUTE_16F for half->half GEMMs): diffusion 597 vs 550 ms. cuBLAS's f16-accumulate kernels are worse. Reverted.
- lnh90 at rows%16 != 0 (plain stores, replacing the trunk's lnHeadsK 18 us/block): trunk 492/495/497 vs 496/494/494. Neutral, reverted.
- AF3_SM_RESERVE=k (persistent grids sized for 114-k SMs, leaving room for the single track): k=4 +24 ms, k=8 +53 ms. Dead.
- ST_DEFER (single track's second half launched between the next block's gin90 and flash90, to use the SMs flash90's 110 CTAs
  leave): placed after the trunk's triangle it cost +14 ms; between gin90 and flash90 neutral (495.6 vs 495.4). Graph node
  priorities for pair kernels: no change. Forcing cuBLASLt cluster shape 1x1x1 for the single track: the heuristic offers no
  algo that accepts it for these shapes. All reverted.
- **Aggregation projection in f16** (kept, AF3_AGGR16=0 off): the encoder's projectAtomFeaturesForAggr was a TF32 cuBLAS GEMM
  (Kernel2, 41 us a step) writing 32 MB of f32; now act halved (halveRowsK), f16 GEMM, f16 projected gathered with its
  ReLU and mean (aggregateGatherHK). Diffusion 554.8/553.9 -> 548.2/548.5 ms; pLDDT 95.38 (95.36).
- flash90K under ncu: XU (MUFU) 47.5% the busiest pipe, ALU 40.6%, issue 55%, stalls spread (wait 2.2, barrier/long-sb/mio
  ~0.57 each per issue). Already half2 exp, speculative max, l by MMA - no single lever left in it.
- **Merged astra-63** again (40-column grid attention WGMMA, short last diffusion attention tile): diffusion 548 -> 545 ms.
- **Confidence heads pipelined** (kept, AF3_CONF_DEFER=0 off; byte-identical outputs): each sample's results copied into
  pinned memory behind its head and finished on the host after the NEXT sample's head is queued. nsys at -O0 showed
  12 ms of the 32 ms five-sample head was the card idle between samples (pageable D2H into fresh vectors, pTM, the next
  head's setup). At host -O2 (OPT=-O2 dev/opus/fastbuild.sh, 3.5 min): confidence 23.3/22.9 -> 21.2/20.5, total -3 ms.
- The fold's host tail at -O2: ~20 ms after the last head (its structure 3.6 + confidences JSON 11.9 ms). Starting
  every sample's clash/disorder scoring at the diffusion's end (AF3_SCORE_EARLY, not kept): neutral at -O2, worse at -O0
  (five 17-thread DSSP passes at once).
- dev host -O0 inflates host time ~45 ms a fold: compare trunk/diffusion phases on -O0 builds, totals only at -O2.
- **One-wave tiles for the diffusion's 768-wide GEMMs at 1,305 rows** (kept; all exact, pLDDT 95.38):
  out projection f16CtK 192-row tiles (7 x 12 = 84 CTAs) -> 152 rows (9 x 12 = 108; new wgmma m64n152k16, one TMA box
  up to 160 rows): diffusion -6 / -3.5 ms (AF3_OUT152=0 off). Down projection cuBLAS 128x80 -> f16CtK<1,152,6>: -2.5..-6 ms
  (AF3_DOWN152=0 off). QKV+gate (N 3,072) cuBLAS 192x192 (84 tiles) -> f16CtK<3,192,4> (16 x 7 = 112): -3.4 ms both runs
  (AF3_QKV_HAND=0 off; <4,152,4> 108 CTAs: +3 ms). Diffusion now ~533 ms.
- upSwigluF16Pers1K with 96-column output halves (BN 192 as three gate/val groups, 336 tiles for 504; two TMA stores,
  64 swizzled + 32 plain): ST=3 +1.5 ms, ST=2 +27 ms. The stages matter more than the 5-vs-4.4 tile balance. Reverted.
- neon-opt-h100's flash90.cuh as a drop-in (its packed maxima + 4-way SFU/Tensor overlap): trunk 496/499 vs ~499 ms,
  pLDDT identical - neutral on the 16-bit fold, not taken. neon's scorecard has AF3 at the default (fp8) only.
- Trunk triangle contraction (bf16 in/out, TN, 128 x 272^3, cuBLAS nvjet_tst 272x64, 34.5 us in the fold, ~130 TFLOP/s):
  every cuBLASLt heuristic candidate within 2% of the default in a microbench (38.5-43 us cold). Its gap is the short K
  (272) and 17x16 planes; only a hand kernel would move it (~20 us x 1,056 calls at best).
- **Power**: the fold runs AT the 350 W cap (busy samples 355-370 W, throttle reason 0x4 SW power cap, SM 1530-1545 MHz of
  1755). Overlap / occupancy changes that do the same work are paid back in clock - why the persistent atom QKV, SM reserve
  and deferred single track came out level. Work and bytes removed are what count.
- **Persistent atomQkv90LnK** (weights resident, rows in even shares over 114 CTAs): kernel 24.17 -> 24.14 us, fold level.
  Two 64-row halves a CTA (one weight load, two MMAs, output from the accumulators): diffusion +6..+10 ms. Reverted.
- **neon's tok90.cuh whole** (16-key tail + packed maxima, 1d5d75fb/0c6a303e): diffusion 552-557 vs 532-533 ms - loss at
  261x5 on 114 SMs. Astra's short tile (already here) stays.
- **goutTrans90K forced at 261** (column grid output + pair transition, past its wave rule): trunk 499 -> 508 ms. Rule right.
- ncu warm-cache traffic a pair-stack block (MB read/write): gin90 6/49, flash90 46/32, goutg 28/6, tin90 9/34, contraction
  22/24, toutg 25/12, trans90 1/1 - Q/K/V (52 MB) round-trip DRAM, the 50 MB L2 cannot hold a block's working set.
- **Decoder entry in f16** (kept, AF3_DEC16): the last transformer block's transition residual deferred into one kernel
  with the output LayerNorm writing f16 (addLnHalf768K), then the token projection as an f16 GEMM - in place of
  addGatedStridedK + layerNormSlowK (f32, in place) + a TF32 GEMM with split-K. Diffusion 533 -> 530.5 ms; pLDDT 95.38 -> 95.39.
- -O2 build at 9c6..: total 1068-1071 ms warm (1.32x).
- **Hand 16-bit triangle contraction** (dev/opus/attic/tricon90.cuh, not wired): persistent, 1,280 units of 64 x 136 x 272
  (m64n136k16 bf16), B half resident and double-buffered, two consumer warpgroups, the K tail one k16 - exact (pLDDT/pTM
  identical) but 59 us against cuBLAS's 33 (trunk +19 ms). ncu: DRAM-BOUND, 54 MB read + 22 written at 1.28 TB/s, tensor 15%;
  nvjet reads 22 MB. The planes tin90 just wrote (38 MB) do not survive in L2, so the contraction's floor is ~28 us of
  DRAM at 2 TB/s - cuBLAS is near it. The lever is L2 residency (tin90 + contraction in channel halves, ~19 MB live), not tiling.
- **atomQkv90LnK loads front-loaded** (all four rounds of global loads issued together): diffusion +3 ms. Reverted.
- **ctln90 revisited** (still OFF, AF3_CTLN=1): 27.5 -> 17.1 us on the out projection's critical path, against 13.2 for
  f16CtK + gatedAddAdaLnSamplesK. (1) 🔴 **this card holds 27 four-CTA clusters at one CTA an SM** (cudaOccupancyMaxActive-
  Clusters: 27 of 4, 13 of 8, 6 of 16 - GPC sizes), and 48-row tiles made 28: the 28th cluster ran as a second wave. 64-row
  tiles: 21 clusters, one wave, a fourth warpgroup for the epilogue's 8 threads a row (23.3 -> 17.1). (2) the epilogue's
  conditioning read before the programmatic wait and the residual right after it, under the main loop (27.5 -> 23.3).
  Left: 84 SMs stream 295 KB of weights each; a 2-D cluster with the weights TMA-multicast down the rows is what could
  take it under 13.
- **gatedAddAdaLnSamplesK conditioning before the PDL wait** (kept, AF3_PRECOND): level (-1.6 / 0 ms).
- **f16CtK, the diffusion GEMMs, as a warp-specialised pipeline and as a two-CTA multicast** (not taken). (1) A producer warp
  with an empty barrier a stage, stages released as their products retire: 18.6 / 8.3 / 12.1 us against the original's
  17.7 / 8.2 / 11.6 (QKV 192x4, out 152x5, down 152x6) - level at best. 🔴 FIRST it read 22.6 / 13.5 / 22.5: the release was
  `mbarrier.arrive.release.cluster`, a memory fence every chunk. CUTLASS's barriers use the default (cta-scope) arrive,
  local and remote; use those. (2) Two CTAs along N each loading half the activation rows and multicasting them: 19.9 / 9.7 /
  13.4 us, with MORE L2 traffic counted (69 vs 60 MB). These GEMMs are not bound by L2-to-SM bytes; the cross-CTA handshake
  only adds latency.
- **ctln90 with the residual's store after the release barrier and a relaxed exit barrier**: ncu 19.7-22.4 us (was 18.75), and
  the fold +25 ms diffusion (AF3_CTLN=1: 552 / 554 vs 527 / 528). Off, as before.
- **flash90K 16-bit D = 32 (AF3 --no-fp8's triangle attention): packed half2 maxima and the joined P [V | 1] product** (the
  H100 agent's 0c6a303 generalisation of H100A's FP8-only 38a2f23 / 731f257, taken as two flags in this file rather than the
  whole file, which would drop H100A's Chai-1 forms): 28.9 M -> 25.5 M instructions, 94-95 -> 90-92 us a call, trunk -2 to -3
  ms, all 19 output files byte-identical. (The H100 agent's whole flash90.cuh: the same instruction count, so the same code.)
- **flash90K 16-bit D = 32 at five consumer warpgroups (R = 5) where the bias fits five key tiles (<= 320 tokens)**: 90.5 ->
  85-87 us a call, trunk 496.0 -> 493.0 ms (four pairs), byte-identical. The kernel was latency-bound (stall_wait 29%, IPC 2.0,
  four warps a scheduler; MUFU and issue both ~45% busy). Three things in the way: (1) the resident bias's ten-tile capacity
  (640 tokens) - five tiles cover 261 and free 40 KB; (2) ptxas gives 672 threads only 80 registers (it rounds to whole
  four-warp groups: 65536 / 768), which spilled 24 MB a call and ran 95 us; (3) so the producer is a whole warpgroup that
  drops to 24 registers (setmaxnreg.dec) and the five consumers rise to 88. 🔴 setmaxnreg.inc only draws on what the block
  was given at launch (80 x 768): asking 96 deadlocks the kernel silently.
  The instruction stream is the 16-bit one: ex2.approx.f16x2 is TWO MUFU.EX2.F16 and a PRMT on sm_90.
- **tin90K (triangle multiplication input, 16-bit planes P16): the gated product in packed bf16x2** - (m/2) tanh(g/2) + m/2
  times the projection, two elements an instruction, the mask folded into the sigmoid's affine (AF3_TIN_PK, default on).
  ncu dev build 63.7-66.5 -> 54.6-55.0 us a call, 11.4 -> 7.8 M instructions; trunk 496.3 -> 489.0 ms (two pairs).
  NOT byte-identical: pLDDT 95.39 -> 95.43, pTM 0.9495 -> 0.9501 (the planes are bf16 already; now rounded inside the gate).
  Profile that led here (O2, warm): 1 block an SM, 256 threads, 255 registers, 232 KB - two warps a scheduler; tensor 33%,
  issue 34%, DRAM 41%; stalls long_sb 29 / selected 18 / wait 17%; FP32 FMUL+FADD+FFMA 52% of instructions (the
  LayerNorm and this epilogue, serial within each warpgroup). Next: the LayerNorm in packed math too, and a structure with a
  transform warpgroup (LN into smem as the A operand) so the MMA groups stop holding 128 accumulators + A fragments.
- **trans90K (pair transition, MODE 0 16-bit): silu(a) b in packed f16x2** (h + h tanh(h), h = a/2, then x b; AF3_TR_PK,
  default on): 20.04 -> 18.98 M instructions, ~2-3 us a call (88.8-92.1 -> 85.8-90.3), trunk 490.4 -> 488.6 ms (two pairs);
  pLDDT 95.43 -> 95.41, pTM 0.9501 -> 0.9499. Smaller than tin90's because trans90 already runs the tensor pipe at 54% (2.25
  warps a scheduler, 168 registers) with silu(a) under b's product. New tool: dev/opus/opmix.sh <kernel> <bin> <batch>.
- **2:4 sparse tensor cores (wgmma .sp)**: not tried - no operand in AF3 is 2:4 sparse (dense weights, SwiGLU / SiLU not ReLU,
  softmax never exactly 0, masks all ones), so it would mean pruning half the weights: a different model. And the kernels
  are not tensor-bound (tin90 33%, trans90 54% of the pipe).
- **LayerNorm statistics in one pass (sum + sum of squares) in tin90 / toutg90**: instructions UP slightly (7.78 -> 7.82 M,
  10.28 -> 10.36 M) - ptxas already shares the conversions between the passes. Not taken.
- **toutg90K (triangle multiplication output): gated residual in packed bf16x2** (sigmoid in tanh.bf16x2, pair += out s as
  one fma.bf16x2): 10.80 -> 8.91 M instructions but the kernel time unchanged (43.7-45.3 us both) and the trunk level
  (-1 ms, noise), pLDDT 95.41 -> 95.39. Not taken. toutg is not issue-bound: 2 warps a scheduler, 254 registers, DRAM 50%
  of peak (~51 MB a call: product + pair read, pair written; floor ~26 us), long_sb 19% - a memory-latency kernel at
  two stages of 48 KB a warpgroup. The packed-epilogue lever pays only where issue is the limit (tin90: -10 us; trans90:
  -2-3 us; toutg: 0). What toutg (and tin90 / gin90) need is a deeper load pipeline: a producer warp streaming more,
  smaller stages to two consumer groups - a restructure, not a tweak.
- **gin90K (triangle attention input, 16-bit NB=3) profile**: 46 us, 2 warps a scheduler, 252 registers, DRAM 60% of peak
  (q, k, v written ~49 MB; the gate is already goutg's), issue 29%, tensor 26%; stalls barrier 21 / wait 20 / long_sb 15%.
  Upper-bound probe on the barrier: the 16-bit epilogue's single 16 KB staging buffer waits for the previous block's TMA store
  (wait_group.read 0) - letting it lag one (unsafe, probe only) gained <= 0.5 us. Not the limit; double-buffering it would
  also need 3 KB the layout does not have (202,752 + 32,768 > 232,448). Like toutg: latency of the loads at two groups.
- **Diffusion megakernel premise: FAILS.** -O2, warm, ncu isolated times in one transformer block (us): QKV 17.4-17.6, tok90
  16.8-18.1, out 7.8-8.7, gatedAdd 7.4-8.6, upSwiglu 19.4-19.7, down 11.1-11.4, gatedAdd 6.1 = ~87 us, against a critical path
  of ~81-83 us a block (prof.py --seq). The chain already runs FASTER than its kernels back to back (PDL overlaps each one's
  start with the previous one's tail): there are no gaps between kernels to reclaim. The time is inside them - the GEMMs at
  ~50% of the capped tensor peak, tok90, and gatedAdd (~12 MB of traffic in 6-8 us: latency). Not building it.
- **QKV GEMM f16CtK<3,192,4,1> profile** (-O2 warm): 18.75 us, 112 CTAs x 384 threads, 122 registers, tensor 54% of active
  cycles, issue 15%; stalls long_sb 37 / barrier 31%, and 44% of stall samples on the mbarrier spin's BRA - waiting for TMA
  data. 12 K-chunks of 64, 4 stages, refills issued at chunk ch for ch + 2 (two chunks of lookahead, ~1.5 us of MMA). The
  warp-specialised form (lookahead 3) was level, so the lookahead alone is not it; next to try: BK = 128 chunks (half the
  barrier round trips, 6 chunks of 96 KB - needs ST = 2 at 192 KB) or 2 CTAs an SM at 96-row tiles.
- **gatedAddAdaLnSamplesK at one warp a row** (24 elements a lane, shuffle-only LayerNorm, no block barrier, 8 rows a block):
  SLOWER in isolation, 10.75 / 7.94 us against 9.47 / 6.18. The block form (96 threads a row, 1,305 blocks) keeps ~34 warps
  an SM in flight against ~11, and this kernel is load latency (long_sb 47%); the barrier it saves (14% of stalls) costs less
  than the parallelism it loses. Not taken. (Profile: 10 us isolated, 1,305 x 96, 32 registers, issue 21%, DRAM 31%.)
- **QKV GEMM at two CTAs an SM** (3 x 64-col weight groups x 96 / 104 rows, 3 stages, one wave of 224 / 208): SLOWER,
  20.4-21.3 / 20.5-20.8 us against 17.9-18.5. With the warp-specialised form level and these slower, the starvation is the
  per-tile fill and drain of a one-tile-a-CTA kernel, not lookahead or occupancy.
- **The bf16 pair pinned in L2 across the trunk pass** (an access-policy window on every kernel node of the captured pass,
  persisting hits / streaming misses, 17 MB set aside): trunk SLOWER, 489.6-494.2 against 485.8-486.7 ms. The set-aside L2 is
  taken from the planes and q/k/v the other kernels stream; LRU already serves the pair. Not taken.
- **tok90K (diffusion token attention) profile** (-O2 warm): 18.6 us, 400 blocks x 160 (a producer warp + one consumer
  group), 96 registers, tensor 13%, DRAM 13%, issue 32%; stalls long_sb 47%, and 34% of stall samples on the TMA-wait spin.
  ~1 GFLOP and ~5 M exponentials a call: pure latency. The lever is K/V shared by the five query tiles of a (sample, head)
  in one block (as flash90's R = 5) - H100A's area (its Q-reuse e5ff1fe), so left to it.
- **atomFfn90LnK profile** (-O2 warm): 30.7 us, **165 blocks at one an SM (233 KB) = two waves on 114 SMs, the second 45%
  full**; 384 threads (setmaxnreg producer group + two consumers), tensor 15%, issue 20%; stalls long_sb 21 / wait 19 /
  short_sb 18%. 10,560 atom rows = 5 x 2,112 in 64-row tiles. One wave needs ~96-row tiles (110 blocks): about -25% of the
  call if the per-tile time scales with rows, ~1,203 calls a fold -> ~9 ms. First check whether atoms are the wgmma's M
  (64, fixed) or its N in this kernel; atomQkv90LnK has the same 165-tile grid.
- **H100A's 2:4 weight scan** (their 09fbb62a, dev/af3.md): 0.16% of AF3's weight quartets fit 2:4; forcing it would drop
  ~11% of the squared weight magnitude. Confirms: no sparse tensor-core path without changing the model.
  - Checked: atoms ARE the wgmma M in atomFfn90LnK (mmaSS64 m64n64k16, A = the 64-row activation tile, both groups split
    the hidden N). 96-row tiles: impossible; 128-row: same time as two waves. Only a split of the hidden dimension
    rebalances (~1.5 waves for 2), and it needs the down-projection partials reduced before the next LayerNorm.
- **QKV GEMM at BK=128** (f16CtSK: two 64-wide k sub-chunks a stage under one barrier, 2 stages x 96 KB): SLOWER,
  22.3-23.2 us against 17.4-18.5. Its control (the same kernel at SUB=1, ST=4, refilling a stage one chunk earlier, i.e.
  three stages of lookahead): level, 17.4-18.5. Budget: 112 CTAs x 590 KB = 66 MB through L2 in 18 us = ~3.7 TB/s,
  near this card's L2 rate at 1.53 GHz; the math alone is ~9 us. This GEMM is L2-fed at its limit. Only less L2 traffic
  can help, and the 2-CTA multicast (half the weight reads) was level, so the activation side would need it too: a
  2x2 cluster multicasting both operands. Fourth QKV form tried; the shape is done.

### 00:10 - the user's Hopper-feature audit, read against AF3 16-bit on this H100 PCIe
1. 2:4 sparse wgmma: the operand must be EXACTLY 2-of-4 zero. silu(a) is small, not zero, below 0, so it means dropping the
   two smallest of every four hidden values: an approximation (H100A's scan: weights don't fit either, 0.16%). The peak is
   1,513 TF sparse f16 on PCIe (3,026 is FP8 sparse). Not without changing the model's math.
2. f16-accumulator wgmma: same dense rate as f32 on H100; the win is registers (64 for tin90's two accumulators), which pays
   only with a restructure that turns them into more warps - candidate for tin90's 4-warpgroup form (HANDOFF A.2).
3. TMA multicast: tried on the QKV GEMM (2-CTA weight multicast) - level, as was 2 CTAs an SM and BK=128: L2-fed GEMMs here
   cap near 3.7 TB/s and multicast halving ONE operand did not move it. tok90's bias across samples: H100A's area.
4. packed tanh/fma: taken where issue-bound (tin90 6ea6c80b, trans90 a648d029); toutg's was -17% instructions and 0 us,
   gatedAdd is load-latency-bound (long_sb 47%). Rule: pays only where issue limits.
5. e5m2: 8-bit only; this is the --no-fp8 path.
6. TMA reduce-add: split-K/hidden for atomFfn90LnK is blocked by the LayerNorm right after the residual (needs the whole
   sum); pair += delta in toutg / trans90 is a candidate (removes a read of the pair tile) - not yet tried.
7. Diffusion graphs: AF3's denoise IS captured, one graph a step (diffusion.cuh 2611-2621). evict_first hints on streaming
   intermediates: cheap, untried; the L2 pin of the pair was slower (persisting carve-out), hints have no carve-out.

### 00:40-02:00 - tin90 deep dive: the pair kernels are POWER-bound, so time follows instructions, not scheduling
- tin90 (53-56 us, ~57 ms a fold): five restructurings, all LEVEL at ~53 us -
  - the 8-bit path's packed row tails ported to the bf16 planes (1,305 -> 1,110 tiles, 6 -> 5 rounds): level
  - plane stores switched off (debug): level - not DRAM
  - branch hoisted out of the epilogue loop: SLOWER (64-67 us) - the compiler at 255 registers schedules worse given freedom
  - products in m64n64 halves double-buffered under the epilogue: SLOWER (56-60)
  - THREE warpgroups (168 registers, 32-channel stores through a 2-slot ring, next tile asked for a whole tile ahead,
    232,448 B of smem exactly): level (51.7-55.0)
  - but half the ROWS (debug) halves the time. ncu: the SM clock in tin90 is 1.43 GHz, flash90 1.39, trans90 1.38 (of
    1.755); the short QKV GEMM 1.58. Under the 350 W cap the heavy pair kernels' time is their ENERGY: re-scheduling the same
    work moves nothing, and tiles of zeros (OOB tails) cost little energy, so skipping them saved nothing.
  - clock64 per tile (2 WGs): wait 100, LayerNorm 1,200, products 2 x 1,250, planes epilogue 2 x 2,950 cycles.
- **TAKEN: no accumulator zeroing (scale-d 0 on each product's first wgmma; tr90::mmaRS0, tr90::mmaSS0)** - byte-identical:
  - tin90: 135 `MOV Rx, R87(=0)` sites x 5,220 = 705K of 7.75M instructions; 7.75 -> 7.08 M, 54.4 -> 53.1 us
  - trans90 (SiLU and RELU chains): 18.88 -> 17.55 M, 86.7 -> 83.3 us
  - goutg90K: 8.38 -> 7.75 M, 30.5 -> 29.4 us
  - fold A/B (2 pairs): trunk 486.2 -> 484.1 ms (noise-level; per-kernel numbers are firm). Other sites: gout90K,
    goutTrans90K, tout90 (CS2R zeroing 1.6%), gin90 (MOV 1.7%) - not on this fold's hot path or small.
- Rule for this card: under the cap, count INSTRUCTIONS (and bytes). ~1 nJ a warp-instruction in tin90 (3.6M fewer = -10 us).
- **TAKEN: the 1 KB-aligned shared-memory pointer kept in the shared address space** (9 files, 12 kernels). `smem =
  (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~1023)` loses the address space through the integer, so every plain C++ access
  through it compiled to a GENERIC LD.E / ST.E (with a 64-bit memory descriptor R2UR'd into a fresh uniform pair for each,
  and in tok90 a local spill). `smem_raw + ((1024 - (cvta(smem_raw) & 1023)) & 1023)` is the same address and stays LDS/STS.
  Byte-identical. Per call: tok90 3.29 -> 3.05 M instructions, 17.1 -> 16.2 us (x 4,800 a fold); trans90 83.8 -> 81.5 us;
  gin90 -5.6% instructions; tin90 / toutg / goutg level. Fold, 2 pairs: trunk 484.3 -> 480.8, diffusion 527.3 -> 525.7,
  total 1049.9 -> 1046.4 ms.
- **Diffusion GEMMs (f16CtK) - a model that predicts the main loops: each SM ingests ~35 B a cycle from L2.**
  Phase clocks (cycles, in-fold): QKV (NW 3, 192 x 192): first data ~1,300 after the PDL wait, main loop 16,250, epilogue
  3,400-4,500 (fp32 -> f16, stmatrix, TMA store, wait for its read). Out-proj (NW 1, 152, K 768): main loop 8,950; down-proj
  (K 1,536): 18,350. Bytes a block / 35 B/clk = 16.8K, 9.5K, 19.0K - matches. lts__throughput is only ~30% (so NOT the L2
  output, which corrects my earlier "L2-fed at its limit"), and the 2-CTA multicast (fewer L2 reads, same SM ingress) was
  level: the limit is ingress per SM. For one tile an SM, 192 x 192 is already the best-shaped QKV tile. What can still pay:
  the QKV epilogue (~2.5 us of 18) overlapped with something, or fewer operand bytes. Tested and NOT taken: only stage 0's
  weights before the PDL wait (AF3_CT_W0) - in the fold the wait is long enough for all four stages, and first data came
  LATER (~2,230 vs ~1,310 cycles); fold level.
- Diffusion block critical path (prof.py --seq, cf-sh): QKV 18-19, tok90 15, out 7, gatedAdd 6, upSwiglu 20-22, down 11,
  gatedAdd 6 = ~84 us; 4,800 blocks a fold, so 1 us a block = 4.8 ms. upSwiglu: tensor 55%, 44% of stalls long_sb, its
  TMA-wait branch 46% - the same ingress limit.

### 14 Dec - on the H100 SXM (Brev, 132 SMs, 700 W, CUDA 13.0): bold restructurings measured, and what is left
Baseline 28175e1d rebuilt here with build.sh: 997 ms a warm fold in both precisions. Tip after this session's commits:
8-bit 708 ms (1.41x), 16-bit 773 ms (1.29x). A 16-bit fold draws ~590 W at 1,977 MHz, so this card is NOT power-capped.
- **The 114-SM gates** fell back on 132 SMs: opened to `>= 114` (diffusion 402 -> 395 ms). **flash90's five-group form**
  (AF3_FL_R5) was chosen on the capped PCIe card and loses here: the four-group form is now the default past 114 SMs
  (trunk 346-350 -> 338-340).
- **Diffusion scaling:** recycles=0, samples 1 / 2 / 3 / 5 = 219 / 264 / 298 / 395 ms. About 175 ms of the 395 is a
  fixed cost per kernel (~4 us over ~42k kernels a fold); the work itself is ~45 ms a sample.
- **Concurrent sample groups (MPS: s3 and s2 as two processes):** 508 ms against 395 batched. Every grid fills the card,
  so nothing co-resides. Dead.
- **Kernel handoff:** a CUDA-graph chain of empty 132-CTA kernels costs 0.65 us a kernel with PDL (0.93 without), with or
  without 200 KB of smem. A persistent diffusion megakernel could win at most ~25 ms; the fixed cost is INSIDE the
  kernels (ramp, epilogue, the one-wave tail). Not taken.
- **tok90 forms** (R query tiles a block sharing K/V): R=2 level, R=3 +13 ms, R=5 (half the L2 bytes, 80 CTAs) +31 ms
  diffusion. tok90 is bound by its per-CTA chain, not by bytes, so fewer, fatter CTAs lose. This also rules out a fused
  QKV GEMM + attention kernel, one CTA per (sample, head).
- **L2 -> SM bandwidth by TMA (microbenchmark, 8 KB tiles):** all 132 SMs pulling get 32-39 B/clk an SM (8-10 TB/s
  from L2); a 2-CTA cluster multicasting gets 49-55 B/clk delivered on half the L2 reads; a 4-CTA cluster at one
  tile a stage was no better than none. The diffusion QKV GEMM's main loop is already ~85% of the tensor peak an SM
  (192x192x768 = 13.8K cycles ideal vs ~16.3K), so multicast pays only together with a 132-tile shape (128x256 = 11 x 12):
  ~1-1.5 us a GEMM. The losses are the 20 idle SMs and the ~2 us epilogue.
- **Trunk pair kernels are not DRAM-bound** (ncu: dram% 10-54, L2 hit 50-86%), so blocking producer/consumer pairs to
  keep intermediates in L2 would not pay. Their tensor pipes are 29-48% busy and nothing saturates: they are bound by
  latency and issue.
- **flash90's exponentials:** MUFU.EX2.F16 is 11.3% of the instructions and 22% of the stall samples; ex2.approx.f16x2
  is two MUFU ops (no packed rate), and XU is 56% busy. An emulated exponential on the FMA/ALU pipes would win ~5-10% of
  flash90 at best. Not tried.
- **flash90, skipping the softmax of all-padding warps** (3 of the 4 warps of the last query tile at 261 tokens, rows
  never stored): SLOWER, trunk 347-351 vs 338-341. The dead warps still join the warpgroup's products, and the branch
  hurts the live warps' schedule. Reverted.
- **The triangle product** (triContractTN bf16, 128 x 264^3) is cuBLAS nvjet at 23 us in the fold (~200 TF/s); every
  cublasLt algorithm for the shape is 30-39 us standalone. A hand kernel (64-row tiles, a 5-CTA cluster per channel
  multicasting B) is estimated at ~8-9 us: ~15 ms a 16-bit fold. The largest single item left.
- **Host gaps inside a fold:** ~13 ms of GPU idle, ~7 ms of it at the trunk's setup (cudaMallocHost x4 at 1.6 ms, MSA row
  fill) and the rest after the diffusion (per-sample scoring on the host).
