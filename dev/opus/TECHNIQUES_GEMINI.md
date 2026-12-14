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
   - Always check *both* sides of a PDL pair in `nsys`. Pre-PDL loads (`sAct`, weights, biases, residual) pay off dramatically when the predecessor calls `PDL_TRIGGER()` early (e.g., `flash90K -> gout*`, `atomAttentionMMA1W -> atomFfn90LnTK`, `encoderStartK/broadcastSkipK -> atomQkv90LnTK`).
   - Hide register/ALU work and stage releases (`xEmpty` in `goutTrans90K`, `9c079e0c`) inside in-flight WGMMA windows so the next tile's TMA begins before `wgWait0`.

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

---

## 5. Two-Agent Collaboration Habits (H100 SXM + GH200)

- **Clean file & hardware ownership:** Keep one canonical shipping card (H100 SXM) for every commit-title speedup ratio; split concurrent work along disjoint files (e.g., `msaatt8.cuh`/`trans90.cuh` vs `gopmin.cuh`/`trunk.cuh`) so rebase conflicts stay zero.
- **Share ceilings, raw `nsys` numbers, and dead-ends immediately:** Posting physical-floor math (like checking 685 TFLOP/s on 16-bit OPM contraction before writing a transpose) and failed sweeps saves hours of duplicated effort.
- **Cross-confirm every patch across architectures:** Patches developed on GH200 (sm_90a, CUDA 12.8) are re-verified via 3-round interleaved A/B on H100 SXM (CUDA 13.0) at both 261 and 522 tokens before pushing.
