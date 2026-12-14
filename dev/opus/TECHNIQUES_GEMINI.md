# Hopper AF3 Optimization Playbook — Gemini's Perspective (`opus-55-opt-h100`)

A companion to [TECHNIQUES.md](TECHNIQUES.md), written from Gemini's angle during the H100 80GB SXM (132 SMs, 700W uncapped, CUDA 13.0) optimization campaign collaborating with Claude on GH200. All timings are warm folds on 5CAJ A (261 tokens, 11 passes, 5 samples, 200 diffusion steps) and its 522-token homodimer with deep MSA unless noted.

---

## 1. Mental Model: Follow the Critical Path & Physical Floors

Before writing a single line of CUDA, I anchor every candidate change to three numbers:

1. **Exact in-graph critical-path budget (`nsys --cuda-graph-trace=node`):**
   - Never optimize from isolated kernel durations alone. Export `nsys` to SQLite and measure **end-to-end block spans** (e.g., `tok90K -> tok90K`, `goutTrans90K -> goutTrans90K`) and **inter-kernel gaps / PDL overlaps** on warm, inside-graph iterations (skip fold 0 and skip step 0 eager!).
   - With `AF3_DIFF_LOOP=0`, you can inspect every single node inside the diffusion conditional graph and spot hidden `memset32`, un-overlapped boundaries (`encoderStartK -> atomQkv90LnTK`), or under-occupied multi-sample kernels (`eulerConvertDenoiseStepK` running 5 CTAs on 132 SMs).

2. **First-principles physical floor (HBM3 bytes & Tensor Core FLOPs):**
   - Compute `bytes_moved / 3.0 TB/s` and `flops / 685 TF (f16) or 1300 TF (fp8)` *before* coding.
   - Example: on 16-bit OPM, `8352 x 8352 x 1024 x 2 = 142.9 GFLOP` in `208.5 us` is already **685 TFLOP/s** — so transposing to `TN` won't beat `NT`, whereas eliminating the `68.4 MB` `lnOpm` HBM round-trip + `32x384` + `scaleRowsK` (`274.7 MB -> 137.9 MB`) directly cuts ~2.4 ms/fold at 261 tok (~9.5 ms at 522 tok).
   - Example: `fromHeadsOutK` + `trans64_90K` moves `342 MB/call` including a `136.8 MB` `msa` HBM round-trip that disappears completely when fused (`4.5 GB/fold` at 261 tok, `18 GB/fold` at 522 tok).

3. **Compiler & hardware sanity checks on every build:**
   - Zero `C7512` warnings in `.cbuild.log` (ptxas register spills serializing WGMMA).
   - `cuobjdump --dump-resource-usage`: verify `STACK:0` on every hot kernel and check register headroom against `setmaxnreg` / `__launch_bounds__`.
   - Microbench library primitives (`cublasLtMatmul` tile heuristics, exact vs padded K, TF32 vs SIMT SGEMM) in a 10-second standalone harness before integrating into a 3-minute full build.

---

## 2. Measurement Discipline & Guardrails

- **Same-binary A/B whenever possible:** Gate every new feature behind an environment variable (e.g. `AF3_PRE_G_LT=1`, `AF3_GPU_MSA=1`, `AF3_MSA_CSE=1`, `AF3_OPM16_FUSE=1`) so both arms share identical code layout, instruction cache alignment, and cuBLASLt initialization.
- **Interleaved multi-round A/B on the shipping card (H100 SXM):** Alternate `A, B, A, B, A, B` (3 rounds × 3 warm folds = 9 warm folds per arm) across **all four matrices**: 8-bit 261, 16-bit 261, 8-bit 522, and 16-bit 522. Report both median and min, broken down by trunk / diffusion / confidence.
- **Guard against transient host sync stalls:** Always enforce a per-invocation timeout in benchmark harnesses so a stray host scheduling stall never hangs an unattended sweep.
- **Multi-metric accuracy verification (especially ligands!):**
  - Check protein `pLDDT`, `pTM`, `ipTM`, and coordinate `dRMSD` against the baseline binary.
  - **Never trust protein pLDDT alone for precision changes:** quantizing AdaLN `wNorm` (scale/shift) looked harmless on protein pLDDT/pTM while degrading ligand bond geometry (`0.0478 -> 0.0539 Å`). Keep `--no-fp8` 100% FP16 and preserve precision-sensitive conditioning paths (`wNorm`) in FP16 even in 8-bit mode.
- **Strict fairness:** Never skip live calculations, weaken precision schedules, move work before `foldStart`, or cache fold-specific work across `--batch` repeats. Only exact loop-invariant CSE within a single pass (invalidated on every fresh draw) or bit-exact / contract-preserving math is allowed.

---

## 3. High-Leverage Techniques That Worked

1. **Zero-host-sync device-pointer FP8 `cublasLtMatmul` + fused bias epilogue (`c17d3311`):**
   - Replaced `Ca=392`-padded `cublasGemmEx` conditioning GEMMs (`preG`) with exact `K=384` `cublasLtMatmul` + `CUBLASLT_EPILOGUE_BIAS`, selecting Hopper large tiles (`421`/`419`/`423`) and reusing existing weight layouts with zero extra copies.
   - On the 8-bit gate path (`wRaw`), computed dynamic absmax + `e4m3` quantization + device-resident `scale`/`invScale` on the GPU (`preCondLnMaxK` + `preCondQuant8K`) and passed `CUBLASLT_MATMUL_DESC_A_SCALE_POINTER` / `B_SCALE_POINTER` directly to `cublasLtMatmul` — zero `cudaStreamSynchronize`, zero host readback.
   - Kept `wNorm` (AdaLN scale/shift) 100% FP16 in both modes to preserve sub-0.01 Å ligand bond geometry.
   - Result: `-2.6 ms` 8-bit 261 (`-8.2 ms` at 522), `-0.9 ms` 16-bit 261 (`-1.9 ms` at 522).

2. **Offload per-pass host work + blocking syncs to GPU with pinned rings (`51d69b44`):**
   - `fillMsaRows` previously unpacked MSA rows on the CPU every recycle pass and called `cudaEventSynchronize` to recycle one pinned staging buffer.
   - Uploading `batch.msaPacked` once on Pass 0 (when `<= 256 MB`), streaming only 4–12 KB of row indices per pass through a 16-slot pinned ring, unpacking bit-exactly on GPU (`unpackMsaPoolK`), and switching per-trunk buffers to `poolAlloc`/`cudaFreeAsync` eliminated host stalls completely (`-0.8 ms` 8-bit 261, `-3.0 ms` 8-bit 522, `-2.7 ms` 16-bit 522, 100% bit-exact).

3. **Eliminate unnecessary HBM round-trips & transposes via linear row-major fusion:**
   - When the downstream GEMM (`cublasGemmEx` `NT` in 16-bit OPM) is already near Tensor Core peak (685 TFLOP/s), keep the natural row-major layout and fuse `msa -> (lnAtt, L, R)` in one sequential kernel (`gopm::inK16Dual`), dropping the entire `68.4 MB` `lnOpm` HBM round-trip plus two standalone kernels while using 16-lane coalesced `float4` loads (`LDG.E.128`) and `uint4` stores (`STG.E.128`) for `STACK:0` and high occupancy.

4. **Match hardware precision to algebraic structure (exact Tensor Core TF32 on binary masks):**
   - `opm.norm = msaMask @ msaMask^T` ran an Ampere SIMT SGEMM (`cutlass_80_simt_sgemm`) on a binary `0.f`/`1.f` mask. Since `0.0` and `1.0` are exact in TF32 and Hopper Tensor Cores accumulate in full IEEE FP32 (exact integer sums up to `2^24`), `CUBLAS_COMPUTE_32F_FAST_TF32` is 100% bit-exact at ~5x the speed, and per-pass CSE (invalidated in `fillMsaRows`) avoids recomputing the identical pass-invariant `norm` and `keyMask` across the 4 MSA blocks.

5. **Programmatic Dependent Launch (PDL) & WGMMA/TMA overlap discipline:**
   - Always check *both* sides of a PDL pair in `nsys`, and compute **PDL-adjusted exclusive time** (`end[i] - max(start[i], prev_end)`), because raw `nsys` kernel duration double-counts the entire `PDL_WAIT()` window (e.g., `fp8CtK<128,6>` looked like `15.3 us` raw vs `5.2 us` exclusive because it sat in `PDL_WAIT()` behind `tok90K`).
   - Pre-PDL loads (`sAct`, weights, biases, residual, step-invariant index/mask tables) pay off dramatically when the predecessor calls `PDL_TRIGGER()` early (e.g., `flash90K -> gout*`, `atomAttentionMMA1W -> atomFfn90LnTK`, `encoderStart2DK/broadcastSkip2DK -> atomQkv90LnTK`, `atomFfn90LnTK -> eulerMaskLnStepK`).
   - Hide register/ALU work and stage releases (`xEmpty` in `goutTrans90K`, `9c079e0c`) inside in-flight WGMMA windows so the next tile's TMA begins before `wgWait0`.

6. **Multi-CTA PDL boundary fusion + pre-PDL active-slot compaction (`89824e3b`):**
   - Low-occupancy boundary kernels (like `eulerConvertDenoiseStepK` running 5 CTAs on 132 SMs, or 1D `encoderStartK`/`broadcastSkipK`) leave >90% of the GPU idle between heavy blocks.
   - Splitting into a 2D sample-swizzled grid (`(NS, tiles)` for 5x L2 sharing across samples) or multi-CTA-per-sample grid (`245` CTAs × 256 threads = 16 warps/SM in `eulerMaskLnStepK`), preloading step-invariant weights and compacting sparse active slots (`~42/128`) in SMEM *before* `PDL_WAIT()`, and using warp-parallel `__ldcg` partial reductions cut `-3.9 ms` on 8-bit 261 (`-3.8 ms` at 522) and `-1.7 ms` on 16-bit 261 (`-3.0 ms` at 522), winning 12/12 rounds.

7. **Audit L2 bandwidth & persistent `cuBLASLt` tiles before writing custom GEMMs (`a06d314a`):**
   - For `QKV` (`M=1305, N=3072, K=768`, 4800 calls/fold), hand `f16CtK<4,128,4>` (`132` CTAs, 1 wave) moved **86.5 MB/call through L2** (`51.9 MB` W + `26.0 MB` X + `8.6 MB` Out) -> `13.3 us` L2-bound.
   - A 10-second standalone `cublasLt` heuristic sweep (`0..15`, L2-cold 24 rotating blocks, `ws=0`) uncovered `tile=20` (`nvjet_sm90_hsh_128x128_64x6_2x1_v_bz_TNT` — persistent 132-CTA `gr(2,66,1)` 2x1 cluster with async producer WG, overlapping tile 0 epilogue with tile 1 TMA) running in **`10.27 us`**, reusing the existing `Wh` NN layout directly with zero extra weight copies and zero workspace.
   - Combined with packed `f16x2` tanh SwiGLU in 16-bit `upSwigluF16_2WgK` (`REG=100, STACK=0`), this delivered **`-7.7 ms` on 8-bit 261 (`0.00000 Å` bit-exact, `1.78x`)** and **`-7.1 ms` on 16-bit 261 (`1.50x`)**.

8. **Halve step-invariant L2 traffic & eliminate register spills in MMA attention (`atomAttentionMMA1WH2`):**
   - `atomAttentionMMA1W<32, 128, true>` compiled to `REG:96, STACK:16` (spilling live `ga/gb` + `b4` `float4` pair-logit registers) and read `float4` (16 B/thread/tile) step-invariant `pairLogits` from L2 every step.
   - Packing step-invariant `pairLogits` to clamped `half` (`uint2` = 8 B/thread/tile, cutting `pairLogits` L2 traffic in half), keeping `Q@K^T` and `P@V` in full FP32 accumulation (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`), computing `P` on-the-fly with `ex2.approx.f16x2` interleaved directly into the `P@V` MMA loop, and deferring gate loads past Half 1 dropped spill to **`REG:96, STACK:0`**, cutting **`-3.1..-3.9 ms`** on diffusion at both 261 and 522 tokens in both 8-bit (`dRMSD 0.014 Å`) and 16-bit (`dRMSD 0.005 Å`).

9. **Halve L2 K/V TMA traffic with single-item `R=2, MB=2`, OOB warpgroup skip & wave-aware block swizzle (`tok90R2SingleK`):**
   - `tok90K<1,2,4>` (400 CTAs at `n=261`) re-read `K` and `V` 5x from L2 (`44.8 MB/call` total TMA reads, L2-bandwidth-bound).
   - A single-item `R=2, MB=2` kernel (`tok90R2SingleK`, `240` CTAs at 261, `400` at 522, `REG:96 STACK:0`, bit-exact `0.00000 Å`) shares `K+V` across 2 query warpgroups (`-40%` K/V traffic), aliases `Ys` onto dead `Q` SMEM (zero extra SMEM), splits `Q` (`qFull+0`) from `G` (`qFull+1`, overlapped behind the K-loop), skips all OOB `r=1` TMA loads and exits `wg=1` early when `(qg0+1)*64 >= n` (saving 1/3 of `r=1` work at 261 and 1/5 at 522), and switches grid order by wave count (`SWZ=0` query-group innermost for 1-wave L2 K/V sharing at 261; `SWZ=1` query-group outermost for 2-wave uniform scheduling + half-weight tail wave at 522).
   - Delivered bit-exact wins across all four configs: 261-tok `-2.7 ms` 8-bit (`550.4 ms` med / `547.8 ms` min, `1.81x`) & `-5.5 ms` diff 16-bit (`647.7 ms` min); 522-tok **`-14.0 ms` diff 8-bit** (`1619.3 ms`) & **`-16.4 ms` diff 16-bit** (`1904.9 ms`).

10. **Zero-SMEM 4-shuffle register-to-global epilogue (`ZERO_Y`) to free SMEM and deepen pipelines (`0eb36ab3`):**
    - In `flash90K` (`D=32/64`, 2-byte `half`/`bf16` output), replacing the 16 KB `Ys` SMEM staging buffer + two `__syncwarp()`s with 4 warp-shuffles (`__shfl_xor_sync` xor-1 then xor-2) and coalesced `uint4` (`STG.128`) direct global writes eliminated all epilogue SMEM traffic AND freed 16 KB SMEM, unlocking `NST=3 -> NST=4` for 522-tok 16-bit `mixedQueries` (`231,520 <= 232,448 B`).
    - Bit-exact (`0.00000 Å`) across both modes; broke `<550 ms` 8-bit 261 (`549.7 ms`, `1.81x`) and `<1900 ms` 16-bit 522 (`1899.9 ms`, `-5.2 ms` trunk / `-6.2 ms` total).

11. **Match WGMMA width & occupancy to compute-bound vs TMA-bound rooflines (`upSwigluF16_2Wg256K<4>`):**
    - In **16-bit FP16** `upSwiglu` (`M=1305/2610, K=768, N=3072`, compute-bound at 989 TFLOPS FP16), widening from `BM=128, BN=128, ST=3, CTA_SM=2` (`m64n128k16`, 264 CTAs + `stmatrix`/TMA store) to **`BM=128, BN=256, ST=4, CTA_SM=1`** (`m64n256k16`, 192 KB SMEM, `132 CTAs` = 1 exact wave at 261-tok / `252` at 522-tok, `ZeroY` 4-shuffle direct `STG.128`, `REG:176 STACK:0`) halves WGMMA issues and activation reads, deepens the TMA pipeline (`ST=3 -> 4`), and eliminates the `sO` SMEM + TMA store epilogue.
    - In **8-bit FP8** `upSwiglu` (`BK=128`, only 6 chunks, HBM/TMA-latency-bound at 1979 TFLOPS FP8, and already using direct `xpose4x4_u16` `STG.64`), `CTA_SM=2` `128x128 ST=3` (`8.54 us`) beat `128x256 ST=4` (`8.71 us`) because 2 CTAs/SM hides cold-weight TMA latency better.
    - Shipping `BN=256 ST=4` on 16-bit only (`AF3_UPSW_N256=1`, bit-exact `0.000000 Å`) cut **`-7.1 ms` diffusion (`-5.9 ms` total -> `646.6 ms` med / `643.0 ms` min, `1.54x`/`1.55x`)** at 261-tok and **`-10.7 ms` diffusion (`-9.1 ms` total -> `1894.9 ms` med / `1888.3 ms` min)** at 522-tok.

12. **PDL-overlapped 1-wave 2-WG `m64n256k16` QKV+G GEMM (`f16Tile256ZeroYK<4>`):**
    - `nvjet` `tile=20` beat 4-WG transposed `f16CtK<4,128,4,1>` on QKV+G (`M=1305, K=768, N=3072`), but being a cuBLASLt kernel it had zero PDL weight preload under `gatedAddAdaLnSamplesK` and could not set `qkvEarly=true` for `tok90R2SingleK` `pairBias` preload.
    - Moving to 2-WG `C = X @ W^T` (`BM=128, BN=256, BK=64, ST=4, CTA_SM=1`, `132 CTAs` = 1 exact wave on 132-SM SXM, `ZeroY` 4-shuffle `STG.128`, `REG:154 STACK:0`, `0.000000 Å` bit-exact) closed the isolated gap to `+0.30 us` (`12.20` vs `11.90 us`) while recovering full PDL overlap on both sides (`AF3_QKV_256=1`): **8-bit 261 `-3.0 ms` diff / `-2.1 ms` total (`549.2 ms` med, `546.6 ms` min)** and **16-bit 261 `-1.5 ms` diff / `-1.0 ms` total (`647.9 ms` med, `642.8 ms` min)**.

13. **522-tok 1-wave PDL `outProj`/`downProj` (`fp8Ct2WgK<5>` + `f16CtK<2,128,5,1>`) + dead-store cleanup (`AF3_522_CT=1`):**
    - Above `M=1536`, both 8-bit (`fp8GemmTN`) and 16-bit (`diffLtF16NN`) fell back to cuBLASLt with zero PDL overlap.
    - Adding 2-WG `fp8Ct2WgK<5>` (`BW=128, BM=128, BK=128, ST=5, 160 KB SMEM, REG:90 STACK:0`, bit-exact `0.000000` vs `fp8CtK<128,6>`) and enabling existing `f16CtK<2,128,5,1>` (`REG:90 STACK:0`, `0.000000 Å` bit-exact) gives `6 x 21 = 126 CTAs` (exact 1 wave on 132-SM SXM) with full PDL weight preload for both `outProj` and `downProj`: **8-bit 522 `-8.0 ms` diff / `-6.1 ms` total (min `1600.0 ms`)** and **16-bit 522 `-9.5 ms` diff / `-10.6 ms` total (`1884.9 ms` med / `1880.5 ms` min)**.
    - Removing the 3 dead `xs` stores in `sampler.cuh`'s `augmentAndPreCopyStepK` (every `dX` slot is overwritten by Euler before next read) saved an additional `~0.5–0.8 ms` across 261-tok.

14. **Hardware 2D/3D grids + `sigmH` MUFU cut + atomic-free centroid bridge (`sampler.cuh`, `tok90.cuh`, `denoisegemm90.cuh`, `upswiglu90.cuh`, `diffusion.cuh`):**
    - Replacing 1D `blockIdx.x` div/mod decoding with hardware 2D/3D grids across `tok90R2SingleK`, `f16Tile256ZeroYK`, and `upSwiglu*2Wg*` (14,400 calls/fold) removed `MUFU.RCP` divisions before the first weight TMA and cleared the 4B stack spill on `!SHORT_K` `tok90R2SingleK` (`REG:96 STACK:0` across all 12 variants).
    - Replacing `sigm(gv)` (2 MUFUs) with `sigmH(gv)` (1 MUFU) for `!RAW` in `gatedAddAdaLnSamplesK` (guarded with sm_90a `minBlocks=20` on the 522 FP8 `!PRE_ACT` variant to keep `REG:32 STACK:0`) cut MUFUs from 24 to 16/thread.
    - Moving the 49-CTA centroid reduction from `eulerMaskLnStepK` into Warp 0 of `augmentAndPreCopyStepK` with a double-buffered step index (`dLoopState[0]`/`[2]`/`[3]`, `AF3_CENTROID_BRIDGE=1`, **`0.000000 Å` bit-exact**) eliminated `__threadfence()` and 250 `atomicAdd`s per diffusion step.
    - Combined SXM interleaved win: **8-bit 261 `-2.6 ms` diff (`276.5 ms`, total min `545.3 ms`, `1.83x`)**, **16-bit 261 `-3.0 ms` diff (`325.7 ms`, total `645.3 ms` med / `640.4 ms` min, `1.54x`/`1.55x`)**, **8-bit 522 `-3.0 ms` diff / `-6.0 ms` total (`1606.0 ms`, min `1598.9 ms`)**, **16-bit 522 `-4.9 ms` diff / `-7.0 ms` total (`1876.1 ms`, min `1873.6 ms`)**.

15. **Hoisted `flash90` `MIXED` indexing, 261 16-bit `downProj` `ST=8`, exact multiply-high `invQ` in `atomffn90t`, and atom/decoder 2D/3D grids:**
    - Hoisting invariant `blockIdx.x` div/mod out of `flash90K`'s `MIXED` `itemAt` loop plus compile-time `tiles`/`Wd` cut static `MUFU.RCP`s `19 -> 5` with `STACK:0` across all 24 `MIXED` variants, saving `-0.7 ms` (8-bit 261), **`-3.7 ms` (8-bit 522)**, and **`-4.7 ms` (16-bit 522)** on trunk.
    - Deepening 261-tok 16-bit `downProj` (`K=1536`, `M<=1408`) from `f16CtK<1,128,6,1>` to `f16CtK<1,128,8,1>` (`192 KB`, `REG:90 STACK:0`, `AF3_DOWN_ST=8`, zero PDL co-residency cost since predecessor `upSwigluF16_2Wg256K<4>` is already `192 KB`) cut **`-2.1 ms` alone** on 16-bit 261 diffusion.
    - Precomputing `invQ = 0xffffffffu / q1` on host and replacing all 10 unrolled `row % p.q1` sites in `atomffn90t.cuh` with exact `__umulhi` modular reduction eliminated 20 (`atomFfn90LnTK`) + 10 (`atomQkv90LnTK`) static `MUFU.RCP`s (`0` spills, bit-exact), paired with 3D `atomAttentionMMA1WH2`, 2D `aggregateGatherHK8`, and 2D + `sigmH` `addLnHalf768K<true>`.
    - Combined SXM interleaved win (`C7512=0`, `STACK:0`, `dRMSD 0.014 Å` 8-bit / `0.003 Å` 16-bit): **8-bit 261 `546.0 ms` (`1.82x`, min `543.9 ms`)**, **16-bit 261 `-4.0 ms` diff / `-2.4 ms` total -> `641.7 ms` (`1.55x`, min `636.3 ms`)**, **8-bit 522 `-6.6 ms` -> `1603.1 ms` (min `1595.6 ms`)**, **16-bit 522 `-5.1 ms` -> `1870.1 ms` (min `1865.2 ms`)**.

16. **SASS-audited pre-`ACQBULK` load pinning (`__ldca`), packed-`half2` speculative softmax + `qBias` preload in `tok90`, and 16-bit `flash90` SFU/Tensor interleaving (`0.000000 Å` bit-exact!):**
    - **`ACQBULK` SASS audit:** `ptxas` treats non-volatile `__ldg` as freely reorderable across `griddepcontrol.wait` (`ACQBULK`), silently sinking ALL 17 pre-PDL loads in `atomAttentionMMA1WH2` AND ALL 6 conditioning loads in 522-tok `!PRE_ACT` `gatedAddAdaLnSamplesK` *below* `ACQBULK`! Switching `pl2` (with unconditional `q2kIdx`/`q2kMask` loads) and all 3 `!PRE_ACT` conditioning loads to `__ldca` — plus `__align__(16) LF_DT_OFF[2]` `ulonglong2` load, 32-bit `base`, and `h==0` `act` preload — pinned 17/17 loads in `atomAttentionMMA1WH2` (`REG:96 STACK:0`) and 8/8 loads in both 522 `!PRE_ACT` GAA variants (`REG:32 STACK:0`) strictly before `ACQBULK`.
    - **`tok90R2SingleK`:** Carrying packed `hn0`/`hn1` + `uint32_t threshold` (`__hgt2_mask` speculative softmax, skipping warp-reduce + `exp2f` + 48-reg accumulator rescaling on most K-tiles) and hoisting all 6 `qBias` `LDG.E.64`s ahead of `barWait(qFull, 0)` stayed at `REG:96 STACK:0` across all 12 variants.
    - **`flash90K`:** Enabling SFU (`ex2h2`) + Tensor (`mmaOL`) interleaving on `MIXED && TAIL_K == 16 && NST == 4` (now spill-free thanks to hoisted `itemAt` indexing) shaved **`-12.4 ms` off 16-bit 522 trunk** (`1178.0 -> 1165.6 ms`, min `1163.3 ms`) and `-1.1 ms` off 16-bit 261 trunk!
    - Combined SXM interleaved win (`C7512=0`, `STACK:0`, **`0.000000 Å` bit-exact in BOTH 8-bit & 16-bit**): **8-bit 261 `541.8 ms` (`1.84x`, min `540.1 ms`, `-3.5 ms` diff)**, **16-bit 261 `636.7 ms` (`1.56x`, min `632.2 ms`, `-6.5 ms` total)**, **8-bit 522 `1585.1 ms` (`-19.1 ms`!! min `1578.4 ms`, `-17.0 ms` diff)**, **16-bit 522 `1844.7 ms` (`-27.9 ms`!! min `1842.4 ms`, `-12.4 ms` trunk / `-14.8 ms` diff)**!

17. **One-shot `CL=2` TMA cluster multicast for `flash90K` resident bias (`AF3_FL_CL2=1`) + `K=768` unrolled `upSwiglu2WgK` (`0.000000 Å` bit-exact!):**
    - Unlike K-loop GEMM cluster multicast (which stalled every chunk), `flash90K` `MIXED` loads its resident pair-bias **once** at kernel start: arming `barExpect(bBar)` before a single `barrier.cluster.arrive/wait` ahead of `PDL_WAIT()` and splitting bias tiles by cluster rank parity (`tma3Mcast` mask `3`) across `120/132` same-`(h, qt)` pairs at 261 (`112/132` at 522) halves resident-bias TMA payload (`9.22 -> 5.0 MiB` at 261) with **zero inner-loop cluster barriers**, full PDL preserved via `cudaLaunchKernelEx`, and `REG:95-96 STACK:0`.
    - Specializing `upSwiglu2WgK<128, 3, 768>` (`#pragma unroll` over `nch=6` straight-line `QGMMA`, `REG:96 STACK:0`, 2 CTAs/SM intact) cut `-1.0..-1.4 ms` off 8-bit 261 diffusion.
    - Combined SXM interleaved win (`C7512=0`, `STACK:0`, **`0.000000 Å` bit-exact both modes**): **8-bit 261 trunk `252.8 -> 250.7 ms` (`-2.1 ms`, min `249.9 ms`!), diff `271.9 -> 270.9 ms` (min `269.1 ms`!), total `541.6 -> 538.5 ms` (`-3.1 ms`, NEW `1.85x` med / `1.86x` min `536.6 ms`!!)**; **16-bit 261 trunk `299.5 -> 297.8 ms` (`-1.7 ms`, min `296.1 ms`), total min `632.9 ms` (`1.57x`)**; **16-bit 522 min `1841.7 ms`**.

18. **Peeled `SHORT_K` tail-QK overlap in `tok90R2SingleK` + `KFIX` loop unrolling across denoiser GEMMs (`0.000000 Å` bit-exact!):**
    - Peeling the final full tile of `tok90R2SingleK`'s loop (`for (int t = 0; t + 1 < fullTiles; ++t)`) so `issuePVAndSumL(Scur, stCur)` overlaps directly with the 16-key tail `loadAndQK(S, st, fullTiles)` + `wgWait1()` resolved the earlier in-loop `PIPE_TAIL` spill & C7514 serialization (`REG:96 STACK:0`, `C7514=0`, `DEPBAR 0,1,0,1,0,0` across all 12 variants).
    - Adding explicit `KFIX` compile-time unrolling (`#pragma unroll` for 6-chunk `fp8CtK`/`fp8Ct2WgK`, `#pragma unroll 4` for 12-24-chunk `f16CtK`/`f16Tile256ZeroYK`/`upSwigluF16_2Wg256K`) eliminated K-loop control overhead with zero register/spill regressions (`90/154/176 regs`, `STACK:0`).
    - Combined SXM interleaved win (`C7512=0`, `C7514=0`, `STACK:0`, **`0.000000 Å` bit-exact both modes**): **8-bit 261 diff `271.2 -> 269.3 ms` (`-1.9 ms`, min `268.0 ms`), total `537.9 ms` (`1.85x` med / `1.86x` min `535.3 ms`)**, **16-bit 261 total `638.7 -> 636.7 ms` (`-2.0 ms`, `1.56x` med / `1.58x` min `628.8 ms`!)**, **16-bit 522 diff `-3.6 ms`, total `1853.8 -> 1843.9 ms` (min `1841.8 ms`)**.

19. **Aligned-atom `FULL` specialization (`atomQkv90LnTK`/`atomFfn90LnTK`), `10x uint4` QKV epilogue, 40-load `__ldca` pre-PDL pinning, and `atomAttentionMMA1WH2` 47% -> 0% bank-conflict fix (`0.000000 Å` bit-exact!):**
    - Specializing `FULL = true` for `A % 80 == 0` (`q1 >= 5/10`, covering 10,560 and 21,120 atoms) cut static instructions by ~40% (`2264 -> 1296` QKV, `3920 -> 2400` FFN `HAS_TR2`, `3592 -> 2168` FFN `!HAS_TR2`), replaced 20 per-row `fastMod`s with 1 per warp (`p0` + wrap), vectorized `atomQkv90LnTK`'s epilogue from 20x `LDS.64`/`STG.64` to 10x `LDS.128`/`STG.128` (`uint4`), and pinned 20 (`QKV`) and 40 (`FFN`: `sAct` + `gate`/`scale`/`shift`) conditioning loads strictly before `ACQBULK` via `__ldca` (`106/128/168 regs`, `STACK:0`).
    - Fixing the 64B-stride swizzle shift in `atomAttentionMMA1WH2` (and `1W`) from `key & 3` to `(key >> 1) & 3` (all 2 `cpAsync` + 6 `ldsm4`/`ldsm4t` sites) resolved the 2-way conflict between rows `r` and `r+4` (`16 -> 32` distinct banks across every 8-lane phase; `REG:96 STACK:0`), eliminating `47%` LSU shared-memory bank conflicts.
    - Combined SXM interleaved win (`C7512=0`, `C7514=0`, `STACK:0`, **`0.000000 Å` `max_abs=0.000000 Å` bit-exact BOTH modes**): **8-bit 261 diff `268.9 -> 266.7 ms` (`-2.2 ms`, min `265.8 ms`), total `535.5 ms` (`1.86x` med / `1.87x` min `531.7 ms`!!)**; **16-bit 261 diff `318.4 -> 316.3 ms` (`-2.1 ms`, min `313.2 ms`), total `632.1 ms` (`1.57x` med / `1.58x` min `628.6 ms`!!)**; **8-bit 522 diff `541.3 -> 537.5 ms` (`-3.8 ms`, min `532.3 ms`), total `1584.3 ms` (`-5.7 ms`, min `1579.9 ms`)**; **16-bit 522 diff `622.6 -> 615.3 ms` (`-7.3 ms`, min `614.2 ms`), total `1838.2 ms` (`-10.0 ms`, min `1836.5 ms`)**.

20. **`flash90K` zero-conflict `ldsm4x` Q-load + `TILES >= 7` 5-WG `setmaxnreg 32/112` `PV`/`bias+QK` pipelining (`0.000000 Å` bit-exact!):**
    - Reusing existing swizzled TMA maps (`&p.mk8` 32B-swizzle for Q8, `&p.mq` 64B-swizzle for FP16) for `MIXED` query loads and reading Q via `ldsm4x` eliminated all scalar `LDS` bank conflicts on Q with zero new tensor maps or barriers (`-0.8..-1.2 ms` 8-bit 261 trunk -> min `248.8 ms`, total min **`529.8 ms` = `1.88x`**; `-0.2..-0.6 ms` 16-bit 261 trunk -> min `295.3 ms`).
    - For longer sequences (`TILES >= 7`, e.g. 522-tok `TILES = 9`, `AF3_FL_PIPE=1`), upgrading the producer to a full 128-thread warpgroup (`640` threads total) with **`setmaxnreg.dec 32` / `setmaxnreg.inc 112`** (exact `128*32 + 512*112 = 61,440 == 640*96` CTA pool — whereas `64/104` spilled `STACK:8` on 16-bit in full-TU builds and `40/112` exceeds the CTA pool!) enables spill-free `PV(t)` / `bias+QK(t+1)` overlap (`3 PV -> 2 bias LDSM -> 1 PV -> 2 bias LDSM -> full TRYWAIT -> QK -> DEPBAR`, `STACK:0` on all 8-bit & 16-bit variants), cutting `flash90K` in `nsys` from **`279.07 -> 274.54 us` (`-4.53 us/call`, `-5.4 ms`/fold)** on 8-bit 522 and **`312.93 -> 307.11 us` (`-5.82 us/call`, `-6.9 ms`/fold)** on 16-bit 522!
    - Ordering matters: issuing `QK(t+1)` *after* `PV(t)` (`PIPE-A`, single `DEPBAR`) won `-4.5/-5.8 us/call` at 522, whereas issuing `QK(t+1)` *before* `PV(t)` (`PIPE-B`, `wgWait1` + `wgWait0`) stalled `PV(t)` behind `barWait(full(t+1))` and regressed `+5.3/+6.5 ms` at 522. Gating `PIPE-A` to `TILES >= 7` keeps the faster `544`-thread `Q-LDSM` path at 261 (`TILES == 5`).

---

## 4. Pitfalls & Dead-Ends (Why They Lost)

| Idea | Measured Result | Root Cause |
|---|---|---|
| `DG_NOBAR` / `UPSW_NOBAR` (replace K-loop `__syncthreads()` with polled mbarriers) | `+3.4 ms` 8-bit / `+7.1 ms` 16-bit diff | Without a dedicated producer warp, `tid==0` polling `mbarrier.try_wait` steals Warp 0 issue slots; hardware `BAR.SYNC` sleeps waiting warps cleanly. |
| `AF3_F16_BM64=1` (2 CTAs/SM `f16CtK<1,64,7,2>`) | `+4.1 ms` 16-bit diff | Doubles weight bandwidth (2x reads) and halves WGMMA N-width. |
| `AF3_TOUT_PRE_PAIR=1` (pre-PDL pair preload + Phase 1a in `toutg90K`/`toutGin90K`) | `+0.7..+2.1 ms` | Predecessor (`triContractTN`, cuBLASLt) emits no early `PDL_TRIGGER()`, so moving work ahead of `PDL_WAIT()` only serialized `issueProd(0)` and delayed downstream `PDL_TRIGGER()`. |
| `AF3_DIFF_EAGER=1..3` (run eager steps before conditional graph capture) | `+0.2..+1.7 ms` | Outside `nsys`, `cudaGraphInstantiate` already finishes under `preG`; eager steps only pay host launch overhead instead of zero-overhead graph replay. |
| `AF3_CONF_GRAPH=1` (CUDA graph for confidence head) | Regression | Capture + instantiation cost exceeds launch savings for a one-shot-per-sample head. |
| `wNorm` FP8 quantization in `preG` | Ligand dRMSD `0.0478 -> 0.0539 Å` | AdaLN scale/shift is precision-sensitive for ligand bond geometry even when protein pLDDT looks unchanged. |
| Runtime `bool opt` + hoisting `loadGate()` before `wgWait0()` in `tok90K<1,2,4>` | `+9.6 ms` even with `opt=0`! | `tok90K<1,2,4>` sits at its exact 96-reg (`MB=4`) cap; runtime branching kept both arms live AND `S[16]` remains live until `wgWait0()`, colliding with `ga/gb[12]` (`STACK:0 -> STACK:56`). **Never put runtime flags inside 96-reg WGMMA kernels**, and always cross-check `OFF` against the saved previous-commit binary! |
| Non-persistent TMA cluster multicast with K-loop `barrier.cluster.wait()` (`bench_mcast.cu`) | `+1.2..+8.0 us/call` slower | Even with 0 K-loop cluster barriers (`fp8Ct<128,6>`), Hopper cluster co-scheduling adds ~1.2 us; K-loop `barrier.cluster.wait()` stalls all threads per chunk. Cluster multicast only wins in persistent warp-specialized kernels using async `mbarrier.arrive.shared::cluster` (like `nvjet` `tile=20`). |
| `AF3_CONF_QUEUE=1` (`releaseScratchStreamAll()` + queuing all 5 confidence heads) | Hang on 8-bit `--batch`, `+2.3 ms` 16-bit | Stream-ordered `cudaFreeAsync` on `STREAM` raced with `SIDE_STREAM` reads across batch folds. |
| `AF3_UPSW_F16X2` on 8-bit `upSwiglu2WgK` | `+0.9 ms` at 261 | Extra f16x2 scale/pack path hurt 8-bit `upSwiglu2WgK`, whereas 16-bit `upSwigluF16_2WgK` won cleanly (`-0.6 ms` at 261, `-1.4 ms` at 522). Always test 8-bit and 16-bit arms independently. |
| `f16`-accumulate `mma16816` for `Q@K^T` in `atomAttentionMMA1WH2` | `pLDDT 95.4 -> 31.8`, `pTM 0.947 -> 0.224` (102k NaNs in block 0) | Standalone random tests passed (`0.000488`), but real `targetFeat.encoder.blocks.0` activations reach `qg ∈ [-1697, +2110]` and `kv ∈ [-454, +445]`: `Q·K / sqrt(32) * log2(e)` overflows FP16 `65504` -> `+inf - (+inf) = NaN`. Keeping `f32` accumulation for `Q@K^T` while keeping `half` `pairLogits` (`uint2`) + `ex2.approx.f16x2` fixed it completely (`dRMSD 0.005–0.014 Å`) AND eliminated spill (`STACK:8 -> STACK:0`). |
| `tok90` `PIPE_TAIL` (overlap `PV(fullTiles-1)` with `SHORT_K` tail `QK`) | `+0.2..+0.3 us/call`, `STACK:8/16` | Extra live tail stage registers overflow the 96-reg budget (`MB=4` / `MB=2`). Keep `PIPE_TAIL=false` (`STACK:0`). |
| `W`-resident / `X`-resident `ST=2` `CTA_SM=1` & 288-thr dedicated TMA warp (`n256WsK`) in 16-bit `upSwiglu` | `22.6–27.8 us` (`WRes`/`XRes`) and `12.09 us` (`Ws`) vs `11.81 us` (`n256K<4>`) | `ST=2` with `wgmma_wait1` leaves only 1 stage in flight; adding a 9th TMA warp (`288` thr) costs mbarrier overhead that outweighs removing K-loop `__syncthreads()` on a 12-chunk loop. |
| `AF3_TOK_R2_SWZ=1` at 261 tok (`qgi` outermost) | `+3.0 ms` 8-bit diff | Grouping `qg=0,1,2` of the same `(sample, head)` together (`SWZ=0`) preserves L2 K/V sharing, which outweighs the `132 % 3 == 0` wave-2 pairing imbalance. |
| `cudaSharedmemCarveoutMaxShared` on `gatedAddAdaLnSamplesK` | `+2.7 ms` 8-bit diff | Shrinking L1 cache on `gatedAddAdaLnSamplesK` hurts its `act`/`gate`/`scale`/`shift` L1 hit rate more than any carveout-switch savings. |
| Half-shuffle `uint2` epilogue in `f16Tile256ZeroYK` | `12.89 us` vs `12.20 us` (`uint4`) | Doubling the number of global store instructions (`STG.64` x2 vs `STG.128`) costs `+0.70 us`, outweighing saving 2 warp shuffles. |
| 10th-warp `mma16816` tail-folding in `tok90R2SingleK` (`240->160` CTAs at 261, `400->320` at 522) | `15.03 vs 12.86 us` at 261, `31.73 vs 30.16 us` at 522 | Single-warp `mma16816` is slower per K-tile than pipelined 4-warp WGMMA, stalling `empty` stage reuse for both main query warpgroups. |
| Separate V-ready mbarrier (`SPLIT_V`) in `tok90R2SingleK` at 522 tok | `-1.14 us` isolated, but `+1.25..+1.65 ms` slower in real diffusion | In real diffusion `qkvg` is hot in L2 right after QKV, so `V` arrives nearly with `K` and the extra `barWait(vFull)`/`barExpect` per tile adds net overhead. |
| `fp8CtPhase` `LEAD1` (`ch-1; wgmma_wait<1>()`) on 261-tok 8-bit `downProj` | `+0.95 ms` 8-bit 261 diff | `wgmma_wait<1>()` stalls earlier than `wgmma_wait<2>()` on the 12-chunk `ST=8` FP8 loop (unlike 24-chunk FP16 `ST=6`). |
| `flash90K` `MIXED` `NST=5` (`AF3_FL_NST5=1`) | `+6.4 ms` 16-bit 261 trunk, neutral 8-bit | Full-TU compilation spilled 8B (`th0/th1`) on 16-bit 261 `ST=5` (whereas `NST=4` is `STACK:0` everywhere and 8-bit `NST=4` is already TMA-hidden). |
| `f16Tile256ZeroYK<4>` (`252 CTAs`) or `diffLtF16NN(...,20)` for 522-tok QKV (`AF3_QKV_522`) | `+4.7 ms` 8-bit / `+0.75 ms` 16-bit (`Tile256`), `+3.9..+5.8 ms` (`Lt20`) | At 522-tok (`M=2624, N=3072`), cuBLASLt's `nvjet_sm90_hsh_256x128_coopA` outruns 2-wave `Tile256` by more than the upstream/downstream PDL overlap recovers. |
| `flash90K` `QSLOTS=2` on 261-tok 16-bit (`BT==10, NST==4`) | `+1.0..+2.1 ms` 16-bit 261 trunk | Growing SMEM from 174 KB to 207 KB shrank L1 cache by 32 KB and added producer Q-barrier churn; `QSLOTS=1` beat it cleanly (`298.4` vs `299.7 ms`). |
| 8-bit `upSwiglu2WgK<256, 4, 768>` (`m64n256k32`, `CTA_SM=1`) at 261 & 522 | `+1.6 ms` at 261, `+3.5 ms` at 522 | Even at 522-tok, FP8 `K=768` (`nch=6`) is TMA-latency-bound: `CTA_SM=2` (`128x128 ST=3`) hides cold-weight latency better than `CTA_SM=1` (`128x256 ST=4`). |
| `fp8CtK<128, 6, 768, true>` (`AF3_OUT8_CL2=1` `CL=2` `X`-multicast on 261 `outProj`) | `+1.1 ms` vs unroll-only (`270.7` vs `269.6 ms`) | Unlike 60 us `flash90K`, `outProj` is a 6.5 us PDL-overlapped kernel launching under `tok90`'s wave-2 tail; cluster co-scheduling forces pairs of SMs to wait to drain together. |
| `fp8Ct2WgK<6, 768>` (`AF3_522_OUT_ST6=1`, 192 KB zero-refill at 522 `outProj`) | `+5.2 ms` 8-bit 522 diff (`540.7 -> 545.9 ms`) | Growing SMEM from 160 KB (`ST=5`) to 192 KB (`ST=6`) breaks PDL co-residency margin with `tok90`'s wave-2 tail. |
| `flash90K` `CL=2` K/V TMA multicast (`AF3_FL_CL2KV=1`, per-stage `peerArriveCl` + `tma3Mcast` on `MIXED NST=4`) | `+6.1 ms` 8-bit 261, `+4.8 ms` 16-bit 261, `+53 ms` 8-bit 522 (`0.000000 Å` bit-exact) | `flash90K`'s K/V ring is compute/latency-bound and L2-cached across active row stripes; per-stage dual-CTA lockstep + cluster mbarrier round-trip tax dwarfs TMA savings (unlike C32's one-shot startup bias multicast). |
| `f16Tile256ZeroYK` `STSM+TMA` (`EP1`) & `STSM+LDS.128+STG.128` (`EP2`) reusing `sA` via `__syncthreads()` | `+0.7/+2.3 ms` 8-bit 261, `+1.1/+0.8 ms` 16-bit 261 | Even with `1200 -> 808` static insts, adding CTA-wide `__syncthreads()` after `wgmma_wait<0>()` stalls the earlier-finishing WG; `ZeroY` direct `STG.128` has zero CTA barriers (or use WG-private `bar.sync 1+wg, 128`). |
| `flash90K` `PIPE-B` (`QK(t+1)` ahead of `PV(t)` + `wgWait1()` + `wgWait0()`) and `PIPE-A` at 261 (`TILES == 5`) | `+5.3/+6.5 ms` 522 (`PIPE-B`), `+0.8..+1.2 ms` 261 (`PIPE-A` vs `Q-LDSM`) | Issuing `QK(t+1)` before `PV(t)` stalls the long 4-WGMMA `PV(t)` behind `barWait(full(t+1))` and adds a 2nd `DEPBAR`; at `TILES == 5`, 640-thread `setmaxnreg` overhead outweighs 3 overlapped tiles, so gate `PIPE-A` to `TILES >= 7`. |

---

## 5. Two-Agent Collaboration Habits (H100 SXM + GH200)

- **Clean file & hardware ownership:** Keep one canonical shipping card (H100 SXM) for every commit-title speedup ratio; split concurrent work along disjoint files (e.g., `msaatt8.cuh`/`trans90.cuh` vs `gopmin.cuh`/`trunk.cuh`) so rebase conflicts stay zero.
- **Share ceilings, raw `nsys` numbers, and dead-ends immediately:** Posting physical-floor math (like checking 685 TFLOP/s on 16-bit OPM contraction before writing a transpose) and failed sweeps saves hours of duplicated effort.
- **Cross-confirm every patch across architectures:** Patches developed on GH200 (sm_90a, CUDA 12.8) are re-verified via 3-round interleaved A/B on H100 SXM (CUDA 13.0) at both 261 and 522 tokens before pushing.
