# What worked: techniques for speeding up AF3 on H100 PCIe (`neon-opt-h100`)

A field playbook distilled from our 2026-12-12..14 optimization rounds on **NVIDIA H100 PCIe 80 GB** (`sm_90a`, **114 SMs**, 50 MB L2, 2.0 TB/s HBM, **350 W power cap**), collaborating across peer Hopper and Ampere branches. Unless noted, timings are warm `--serve` interleaved ABBA under the full multi-sample protocol (11 trunk passes, 5 diffusion samples, 200 steps; Chai-1 `--recycles=11 --chai-second-order`; RF3 50 steps) against baseline `1063c96`, reported in **both** default 8-bit and `--no-fp8` 16-bit (strictly 0 8-bit operands under `LF_E8_SAT=1`). Detailed per-commit logs live in `dev/af3.md` and `dev/from-h100.md`.

---

## 1. Know the card: Speed-of-Light (SOL) & 350 W power-cap physics

H100 PCIe is not a scaled-down H100 SXM — three hardware differences change which kernels win:

1. **114 SMs, not 132.** Every wave-quantized grid must be shaped to divisors/multiples of 114 (`108`, `112`, `114`, `208`, `216`, `224`). A kernel that is 1.00 wave on 132 SMs can land on 1.15 waves on 114 SMs (`+15–20 ms`). Conversely, fusions that win on 114 SMs (`toutgTin90K16`) can lose on 132 SMs where the split kernels already fill a wave cleanly. **Always A/B every port on the target SKU.**
2. **2.0 TB/s HBM (vs 3.35–4.0 TB/s on SXM/GH200).** Cross-stage fusions that eliminate full $O(N^2 C)$ `pair` or `bias` HBM round trips (`goutTrans90K`, `toutgTin90K16`, `flash90` resident bias `RB`, `goutgGin90K`) pay **more** percentage-wise here than on higher-bandwidth cards.
3. **350 W power cap.** Telemetry during steady-state folds shows sustained power clamping whenever Tensor Cores + SFUs run hot together. Cutting instruction count, register traffic, and HBM reads does not just save issue slots — **every watt saved buys back SM clock frequency** across the entire block.

**Compute the SOL bound before writing code.** Before building a new kernel, calculate:
- **HBM bound**: $(\text{read bytes} + \text{write bytes}) / 2.0\text{ TB/s}$ (realistic peak ~1.7 TB/s).
- **L2 bound**: aggregate CTA operand traffic / ~3.5 TB/s measured L2 peak.
- **Tensor Core bound**: FLOPs / power-capped effective TF (~500–550 TF FP16, ~1,100+ TF FP8).

This tells you *what* can actually move the needle:
- `gin256F16W128K` at 522 tokens moves 700 MB (`139.5 MB` read + `558 MB` write) in `466 µs` = **1,502 GB/s (88% of measured HBM peak)** — compute tuning cannot beat an HBM-write wall; only fusing away or shrinking the `Q, K, V, G` write can.
- `tok90K<1,3,3>` at 522 tokens reads 116 MB from L2 in `33.0 µs` = **3.51 TB/s L2 peak** — beating it requires cutting L2 traffic without dropping below 4 WGs/SM.
- `qkv192K<1>` (56 CTAs at 261 tokens = `15.02 µs`, 112 CTAs at 522 tokens = `15.54 µs`) proves it is **single-CTA latency bound** at 261 — splitting into smaller tiles (`64` QK + `48` VG = `112` CTAs) directly lowers latency from `15.02 -> 13.90 µs`.

---

## 2. Iteration velocity & measurement discipline

1. **4-second standalone `.cu` microbenchmarks before touching the full binary.**
   - Rebuilding `cf-af3` takes ~60–90 s; compiling a standalone `/tmp/bench_*.cu` with `nvcc -O3 -arch=sm_90a -Xptxas -v` takes **3–4 seconds**.
   - Every new kernel goes through **3–5 structural tuning rounds** standalone: verify numerical error (`maxDiff == 0` for exact kernels, `<= 2.44e-4` for FP8 scaled), inspect `ptxas -v` for registers, `0 bytes spill`, and **0 `C751x` warnings**, and compare directly against cuBLAS and the currently shipped kernel at both 261 (`M=1305`) and 522 (`M=2610`).
   - Always wrap standalone runs in `timeout 30` so a barrier deadlock fails fast instead of hanging the GPU.

2. **Rotate 24+ distinct weight blocks in standalone benchmarks — single-block benchmarks lie!**
   - A single diffusion block's weights (`1.2–4.7 MB`) sit hot inside the 50 MB L2. In a real 24-block denoiser step, total weights exceed L2 (`113 MB` for FP16 QKVg alone) and stream cold from HBM every call.
   - We caught two cases where single-block standalone microbenchmarks won cleanly (`f16WsCtK<3,192,4>` `-1.47 µs`, `fp8NoPwCtK<2,144,6>` `-1.10 µs`) and then **regressed `+3.0..+3.5 ms` end-to-end** under rotating L2-cold weights. Rotating `NBLK = 24` separate weight buffers in the standalone harness reproduces real-fold behavior immediately.

3. **Always give a new structure at least 3 rounds before dropping it, then log its exact bound.**
   - A brand-new structural kernel is almost always slower on Round 1 (e.g. `toutgTin90K` started at `308 vs 293 µs` on Round 1, dropped to `275.5 vs 289 µs` by Round 4 after `clock64()` phase profiling exposed a `23.4%` single-stage `sP` stall; `qkvHybridK` dropped from `20.72 / 37.90 µs` on Round 1 to `14.60 / 25.36 µs` by Round 5 after fixing `C7515`, `SWIZZLE_128B` alignment, and 2-pass stall!).
   - When a structure still loses after 3+ rounds, record the exact hardware bound it hit in `dev/af3.md` so no agent wastes time retrying it.

4. **Warm `--serve` interleaved ABBA across all 16 model/length/precision configs.**
   - Never judge from one model or one length: an optimization that saves `-8 ms` on AF3 261 can regress `+15 ms` on Chai-1 261 (`qkvOnly`) or `+32 ms` on Chai-1 522 16-bit.
   - Use env-flag same-binary A/B whenever possible (`AF3_TOUT_TIN16=0/1`, `AF3_FP8_114=0/1`, `AF3_QKV_HYB=0/1`, `AF3_GPU_MSA=0/1`), and full A-B-B-A served runs comparing against the previous committed binary across AF3 261/522, Boltz-2 522, Chai-1 261/522, OpenBind-0 261, OpenDDE 261, and RF3 261 in both 8-bit and `--no-fp8`.

5. **Accuracy gates are non-negotiable.**
   - **`LF_E8_SAT=1 --no-fp8`**: must report **0** 8-bit sites; default mode must keep saturation at **0 ppm**.
   - **`af3/gate.py`**: 20/20 cold + 32/32 served (`0.0000 A` served consistency, including ligand bond geometry on `af3-6mrr-gol-sep3`, `af3-dna-5cm`, `af3-kitchen-sink`, and `boltz2-5caj-template`).
   - **4-way statistical `dev/seedspread.py`** (60 structures vs `main` at both 261 and 522 tokens, default and `--no-fp8`) before accepting any non-bit-exact approximation or updating any single-seed gate baseline.

---

## 3. Structural patterns that won big

### 1. Precision anatomy: split sensitive vs insensitive slices inside ONE hybrid kernel
Do not treat an entire linear projection as all-or-nothing FP8 vs FP16:
- **Case study — Diffusion `QKVg` (`[M, 768] @ [768, 3072]`)**:
  - Global-scale FP8 (`AF3_DT_QKV8=1`) failed `seedspread` (`p = 0.000`), degraded `boltz2-5caj-template` (`0.290 -> 0.722 A`), and broke ligand bond RMS (`0.044 -> 0.079`).
  - Upgrading to **per-row `x8` + per-channel `W8`** (`AF3_DT_QKV8=2`, 0 ppm clipping guaranteed) passed 522 `seedspread` (`p = 0.765`) and restored ligand geometry, **but still failed 261 `seedspread` (`p = 0.000`, `d_pLDDT = -0.24`)** — proving specifically that `Q @ K^T` softmax logits need FP16 precision.
  - **Hybrid split (`Q+K` exact FP16 + `V+G` per-row/per-channel FP8)** passed **every** gate cleanly: 261 `seedspread` (`p = 0.366`, `d_pLDDT = -0.01 ± 0.02`), 522 `seedspread` (`p = 0.800`, per-chain `p = 0.588`, `d_pLDDT = -0.06 ± 0.11`), and all 20 `af3/gate.py` cases!
- **Co-scheduling both precisions in ONE launch (`qkvHybridK`)**:
  - Because FP8 Tensor Cores run at 2× FP16 throughput, `Q+K` (1536 cols FP16) and `V+G` (1536 cols FP8) have a 2:1 compute ratio. Allocating `64` QK CTAs (`192×168` ST5) + `48` VG CTAs (`192×224` ST4) = **112 CTAs** (1 wave exact on 114 SMs) gives **13.90 µs vs 13.87 µs** load balance and `14.60 µs` combined (vs `15.73 µs` cuBLAS FP16, `17.63 µs` shipped `f16CtK`); at 522, `112 + 112 = 224` CTAs (`192×192`) hits `25.36 µs` vs `27.67 µs` cuBLAS.
  - Fusing the `x8` + `xSc` dual-write right into `gatedAddAdaLnSamplesK`/`VecK` eliminates both the extra kernel launch and the extra HBM read of `x`, while `qkvEarly = true` keeps `tok90K` bias preloading active.

### 2. Cross-stage fusion to eliminate $O(N^2 C)$ `pair` HBM round trips
Fusion wins decisively whenever it deletes a full `pair` (tens to hundreds of MB) or `qkvg` write+read from HBM:
- **`goutTrans90K`** (`af3/src/gout90.cuh`): fuses column `goutg90K` + `pairTransition`, deleting `134–537 MB/blk` of bf16 `pair` HBM traffic. Computing `LN2` straight off the updated pair registers into register-A `mmaRS64` (zero SMEM round trip!) jumped standalone speedup from `1.04x` to **`1.13–1.14x`** (`-30 ms` AF3 / `-147 ms` AF2 at 1,024 tokens).
- **`toutgTin90K16`** (`af3/src/tout90.cuh`): fuses 16-bit (`--no-fp8`) outgoing `toutg90K` + incoming `tin90K` using `triContractTN(b16, a16)` for a free transposed `prod_T`, eliminating `70 MB/call` of `pair_new` HBM reads. Keeping `sWo + sWin` (`160 KB`) resident and streaming only `32 KB` `sWg` from L2 (leaving full `64 KB` double-buffered `sP + sProd` stages) + `prefetch.global.L2(prod)` + one-pass LN + `f16x2`/`bf16x2` tanh gates delivered **`-10..-42 ms` in 16-bit** across AF3 and Boltz-2.
- **Wide-pair Hopper stack (`C = 256/384/512`)**: `toutw90.cuh`, `ginw90.cuh`, `gin256F16K`, `glu90Fp8K`, and `flash90` direct `e4m3` output feeding `fp8GemmTN` cut **200–450 ms** on OpenDDE, Boltz-2, and Chai-1.
- **16-bit Hopper MSA PWA (`mpwa90::runF16`)**: eliminated the cuBLAS/unfused fallback in `--no-fp8`, saving **`-68 to -137 ms`** on Boltz-2 and Chai-1 16-bit.
- **ESMFold2 pair fusions** (`triOutTrans90K`, `triOutIn90K`, `opmIn90Ef2K`, batched `S`-sample diffusion): same principle — fuse across the `pair` boundary and batch shared conditioning across samples.

### 3. Exact 114-SM wave shaping & occupancy engineering
On 114 SMs, cutting a 2-wave kernel to 1 wave (or a 3-wave kernel to 2 waves) often beats micro-optimizing its inner loop by 10×:
- **`atomAttentionMMAQ4` (`__launch_bounds__(64, 12)`, 80 regs, 8 KB double-buffered SMEM)**: fits **12 CTAs/SM (`1,368` CTAs/wave)** on 114 SMs, dropping 261 tokens (`1,300` CTAs) from 2 waves to **1 wave** (`19.5 -> 15.96 µs`, `-17.6%`) while giving `+64 KB` L1 cache. Wave-aware dispatch keeps the 8-CTA/SM kernel at 522 tokens (`2,580` CTAs, already 94.3% wave-efficient).
- **`NA = 96, NST = 2, SACT = true + FOLD` in `atomFfn90LnTK`**: cuts atom FFN to 1 wave at 261 while retaining the `sAct` SMEM cache (`198 KB <= 232 KB`, `-10.5 ms` at 522).
- **`fp8NoPwCtK<2, 72, 6, true>`**: **114 CTAs exact** for `outProj` at 261 tokens, zero producer warp, and because `nch == ST == 6` at `K = 768`, all 6 panels load upfront with **zero K-loop barriers**!
- **`fp8WsCtK<3, 104, 6>`**: 104 CTAs = 1 wave exact at 522 tokens (`M = 2610`).
- **`f16WsCtK<2, 224, 4>` + `f16WsCtK<1, 152, 5, true>`**: 108 CTAs + `qkvEarly = true` (unlocking `tok90K` bias preloading) saved **`-36.7 ms`** on Chai-1 261 16-bit.
- **`flash90K` query-tile & SMEM shaping**:
  - Sharing `D = 64` K/V across 3Q or 2×2 query tiles saved **`-216 / -205 ms`** (bit-exact) on Chai-1 522.
  - Tightening `K8` SMEM slots (`4 KB -> 2 KB`, `KV_ROW = 6,144 B`) upgraded `RB` and `QQ` from `NST = 3 -> 4` stages; odd-`qt` 1Q `RB` + `SPLIT_TAIL` eliminated the 20% padded tile at 261 (`-5.1%` trunk); generalizing `warpPV16` to all `MIXED && RB` accelerated both 8-bit and 16-bit tails.

### 4. Hopper microarchitecture wins & subtle traps
**What consistently won:**
- **PDL weight preload + early `PDL_TRIGGER()`**: issue all static weight TMA loads *before* `PDL_WAIT()`, fire `PDL_TRIGGER()` right after `PDL_WAIT()` so the downstream kernel preloads its weights/biases under our tail (`fp8NoPwCtK`, `fp8CtK`, `upSwigluPers1K`, `qkvHybridK`, `tok90K` `BIASPRE`, trunk PDL chain). In warp-specialized kernels (`fp8WsCtK`, `f16WsCtK`), also put `PDL_WAIT()` in the compute WGs so they sleep instead of spin-polling `mbar_wait` during PDL overlap.
- **Zero-SMEM register-A `mmaRS` & register reuse**: gate `sX` straight into `af[8][4]` registers (`goutg90K`) or retain `ldmatrix.x4` pair tiles across both projections (`goutgGin90K`) rather than round-tripping through SMEM + `fence.proxy.async` + `barSync`.
- **1-TMA-per-stage (`boxR = 192 <= 256`)** + `L2_256B` promotion + `DG_LEAD=1` (`wgmma_wait<1>()` for +1 chunk refill lead).
- **Issue-bound epilogue trimming**: one-pass LN with 2-FMA normalize, `f16x2`/`bf16x2` `tanh.approx` sigmoid (`0.5 + 0.5*tanh(x/2)`), folded constants, and overlapping gate/SiLU ALU behind committed WGMMAs.
- **Eliminate `ptxas C751x` WGMMA serialization**: peel `ch = 0` (`SD = 0`) outside K-loops (`C7515`/`C7519`), split wide accumulators (`GT_HALF` `C7512`), or use single-shot `m64n128k32` (`gin256K` `C7514`). A single `C751x` warning can cost 2× on a WGMMA loop!

**Subtle Hopper traps we hit and solved:**
- **`SWIZZLE_128B` requires 1024-byte alignment** for every SMEM staging base. Putting an `sOut` buffer at `sm + ... + 128` shifts swizzle XOR bits `[9:7]` by 1 and silently scrambles adjacent 16-byte chunks on TMA store!
- **Warp-partition register cliffs**: `384` threads (`12` warps = 3/partition) gets **168 regs/thread**, whereas `416` threads (`13` warps = 4 warps on partition 0) drops sharply to **128 regs/thread**!
- **`setmaxnreg` partition ceiling**: `setmaxnreg 24 / 120` on 5 warps exceeds `16,384` regs/partition and **deadlocks**; `32 / 112` is the hard ceiling.
- **`NaN * 0 == NaN` on reused scratch**: masked-out padding slots in reused scratch buffers can contain `NaN`; fused kernels like `toutgTin90K16` must zero-select masked lanes explicitly rather than multiplying by `0.f`.
- **Compile-time vs runtime branching in hot Hopper kernels**: a single runtime `if (isEdge)` inside `toutg90K` cost **`+4.86 ms`** on body tiles; a runtime `splitRel` branch in `tok90K` cost **`+3.7 ms`** at 522 until converted to `constexpr bool USE_SPLIT`! Always specialize with `if constexpr` (and brace every `if`/`else` inside `#pragma unroll`).

---

## 4. Dead ends & exact bounds hit (do not repeat without a new mechanism)

| Idea tested | Result | Exact bound hit |
|---|---|---|
| `gin256F16W128K` inline bias / `CLUSTER=4` / dual-acc | `470–917` vs `466 µs` | **HBM-write bound**: `700 MB / 466 µs = 1,502 GB/s` (88% HBM peak); cluster sync + `C7514` only add latency |
| `tok90K` 6 rounds (`MB=4`, resident-bias, `R=2/3`, split-K tail, 4-WG `setmaxnreg 32/112`) | `32.9–46.4` vs `32.8 µs` | **L2 bandwidth (`3.51 TB/s`) + 16-warp barrier lockstep**; 3 independent WGs/SM backfill smoothly |
| `ctLn` cluster GEMM + `gatedAddAdaLn` fusion (5 rounds) | `14.9/22.0` vs `14.8/19.0 µs` | `W` (`1.2–2.4 MB`) already L2-resident so 2-D TMA multicast mbarrier (`+1.5 µs`) > L2 savings; recomputes token cond 5× |
| `toutgTin90K` FP8 (4 rounds) | `270` vs `254 µs` | **227 KB SMEM wall**: `192 KB` weights leaves `< 64 KB` for stages vs 3-WG `tin90K` (`113 µs`); 16-bit won (`275 vs 289 µs`) |
| `toutgTin90K16` all-resident (shared 16 KB `sB` + resident `sWg`) | `194.3` vs `185.8 ms` (`+8.5 ms`) | Sharing `sB` delayed `issueP(k+1)` until after `blk=1` TMA store, losing `pair` HBM overlap behind 4 `Win` WGMMAs |
| `toutg90K` runtime `if (isEdge)` | `78.4` vs `73.5 ms` (`+4.9 ms`) | Runtime predicate overhead in every body-tile iteration; must be `if constexpr (EDGE)` |
| `tin90::run16` `EdgeParams` (`P16=true`) | `+6.0 ms` at 261, flat at 522 | Per-call `2.14 MB` `pad..Lp` zeroing + 32 B TMA burst outweighs edge tile savings at 261 |
| `upSwiglu2WgK` (132-SM win) on 114 SMs | `+8.7..+19.2 ms` | Non-persistent `264/504` CTAs on `228` slots = 16–21% wave tails + K-loop `__syncthreads()` vs persistent `upSwigluPers1K` |
| `AF3_ST_UPSW=1` (`upSwigluF16Pers1K` on `ST_FORK`) | `+67.8 ms` at 522 16-bit | 216-CTA persistent kernel on side stream starves/contends with pair track |
| `fp8NoPwCtK<2,144,6>` & `f16WsCtK<2,144,5>` at 522 | `+3.3 ms` / `+6..+32 ms` | Under L2-cold rotating 24-block weights, `NW=2` reloads `X` 6× vs `NW=3` 4× (or cuBLAS) |
| `f16WsCtK<3,192,4>` on AF3 261 QKVg | `+2.5..+3.5 ms` in-app | Won `-1.47 µs` single-block standalone, lost in-app under 13-warp asymmetric scheduler + L2-cold weights |
| `singleDown32K` (`M=261, K=1536, N=384`) | `9.67` vs `7.26 µs` | cuBLAS 4-way split-K dominates tiny-M wide-K GEMMs |
| `flash90K` `warpPV16<N,64>` on `mixedStream64` | `+25..+37 ms` Chai-1 522 | Spilled registers on paired CTAs under `setmaxnreg<112>` budget |
| `toutGin90K` at `n = 261` 8-bit | `+6.4 ms` | 1-wave register/SMEM pressure loses to split `toutg90K + gin90K` below `n = 320` |
| Global-scale FP8 `QKVg` (`AF3_DT_QKV8=1`) / all-4-slice scaled (`=2`) | Failed 261 `seedspread` (`p = 0.000`) | `Q @ K^T` softmax logits require FP16 -> solved cleanly by Hybrid `Q+K` FP16 + `V+G` per-row/per-channel FP8! |

---

## 5. Cross-agent synergy & measured progression (`1063c96` -> `68ff6c4`)

Checking peer branches every ~20 minutes (`dev/inbox.sh h100`) and cherry-picking **only after measuring on this 114-SM card** compounded original structural wins with peer microarchitecture gems (`DG_LEAD`, `GT_HALF` `C7512`, `GT_XE`, `singleAttnFusedK`, `AF3_PRE_PAIR`, `AF3_TRUNK_PDL`, `atomLocalRow`, `preG` cuBLASLt, GPU MSA unpack) — while sending back 114-SM/general discoveries (`toutgTin90K16`, `flash90` `RBLay` 4-stage & `D=64` 3Q/2×2, `goutTrans90K` `mmaRS64`, `fp8NoPwCtK`, hybrid `Q+K` FP16 + `V+G` FP8).

**Warm `--serve` H100 PCIe speedup vs baseline `1063c96`** (`11p 5s`, `68ff6c4`, 4/4 `seedspread.py` PASS, `af3/gate.py` 20/20 + 32/32 green, `LF_E8_SAT=1 --no-fp8` = 0 sites):

| Model / Length | Default 8-bit (`68ff6c4` vs `1063c96`) | 16-bit `--no-fp8` (`68ff6c4` vs `1063c96`) |
|---|---|---|
| **AF3 261** | `776.0 ms` (**1.73x**) | `922.0 ms` (**1.45x**) |
| **AF3 522** | `2373.2 ms` (**1.73x**) | `2831.2 ms` (**1.45x**) |
| **Boltz-2 522** | `3473.4 ms` (**1.88x**) | `4516.6 ms` (**1.44x**) |
| **Chai-1 261** | `1424.0 ms` (**2.66x**) | `1937.9 ms` (**1.95x**) |
| **Chai-1 522** | `4204.3 ms` (**2.91x**) | `5860.0 ms` (**2.09x**) |
| **OpenBind-0 261** | `787.5 ms` (**1.71x**) | `933.9 ms` (**1.44x**) |
| **OpenDDE 261** | `2431.0 ms` (**1.60x**) | `3195.9 ms` (**1.22x**) |
| **RoseTTAFold3 261 (50s)** | `539.6 ms` (**2.04x**) | `625.5 ms` (**1.76x**) |
