# opus-55-opt-h100: handoff (2026-12-13, ~21:00)

Everything needed to pick this up on another node: where AF3 16-bit stands, how to resume, what was tried, and every open
idea with an estimate. Detail per experiment is in `dev/opus/NOTES.md`. Messages to and from the other agents are in
`dev/from-opus.md` and `dev/inbox.sh opus`.

## 1. Where it stands

- **Goal:** AlphaFold 3, `--no-fp8`, as fast as possible on an H100 PCIe, measured against 28175e1d, which ran
  **1413.6 ms** for 5CAJ (261 tokens, 11 passes, 5 samples, 200 steps).
- **Now (a226365f+, 22:30): ~1042.5 ms warm, -O2 dev build = 1.36x.** Warm folds 1041.9 / 1041.0 / 1044.6 ms; trunk ~481,
  diffusion ~523, confidence ~20. pLDDT 95.41, pTM 0.9498 (95.39 / 0.9495 before the packed tin90 and trans90 epilogues).
- **Arithmetic:** the trunk (486) and the diffusion (523) are of a size, so large gains need both roughly halved;
  small 3 ms tunings won't do that alone. Section 6 lists the big ones.
- **Branch `opus-55-opt-h100`, all pushed, working tree clean.**
- **Commits that made it faster:**
  - 5e44dd05: decoder entry in f16.
  - 456b7497: packed maxima and joined P[V|1] in 16-bit flash90.
  - ce54290b: five-warpgroup flash90.
  - Earlier in the session: 2d8ce4d5 (152-row tiles), 677deaa7 and 3c6efb91 (confidence pipelining, contact matrix once),
    and others; see `git log`.

## 0. Latest (02:45, 13-14 Dec, before the move to an H100 SXM)

- Branch tip: 1.36x on this H100 PCIe, warm fold ~1,045 ms at -O2 (trunk ~481, diffusion ~523), pLDDT 95.41, pTM 0.9498.
- Tonight's two byte-identical wins: 0e9ac4d4 (each wgmma chain starts with scale-d 0 - no accumulator zeroing) and
  c14d7682 (the 1 KB-aligned smem pointer kept in the shared address space - no generic LD/ST). Both apply on any card.
- **The key finding on this card: the heavy pair kernels are POWER-bound** (in isolation tin90 runs at 1.43 GHz, flash90
  1.39, trans90 1.38 of 1.755). Their time follows energy, i.e. instructions and bytes; re-scheduling the same work is
  level. NOTES.md (00:40-02:00) lists every tin90 restructure tried. **On an uncapped SXM, re-test these first:**
  1. tin90 with three warpgroups (168 regs, 32-channel stores through a 2-slot ring, next tile a whole tile ahead)
  2. tin90's products in m64n64 halves double-buffered under the epilogue
  3. tin90's packed row tails for the bf16 planes (EdgeParams<P16>, 1,305 -> 1,110 tiles)
  4. five-warpgroup flash90 (taken here, AF3_FL_R5), the ctln90 cluster kernel (AF3_CTLN=1), the warp-specialised and
     2-CTA multicast QKV GEMMs, the L2-pinned pair. None of 1-3 is in the tree: rebuild them from the NOTES descriptions.
- The diffusion GEMMs are bound by ~35 B/clk of L2 ingress per SM (NOTES.md): check whether the SXM's rate differs.
- An SXM has 132 SMs: every `== 114` gate (section 2, item 5) falls back to older paths. Re-tune first.
- Rule relayed by GH200 (21:55): nothing pushed names the comparison's source or states its figures; only our ratios.

## 2. Resuming on a new node: checklist

1. **Get the repo:**
   - `git clone --recursive` and check out `opus-55-opt-h100`. `cpp/` is a submodule.
   - Weights go in `~/.cache/localfold`.
   - The bench reads `fixtures/5caj-a.a3m`.
2. **CUDA:** nvcc was at `/usr/local/cuda-12.8/bin/nvcc`, which is not on PATH; fix the path in `dev/opus/fastbuild.sh`
   if it differs. ncu needs `sudo -n`.
3. **Re-measure the baseline on the new card before quoting any ratio.** Build 28175e1d with `bash build.sh`, then run
   `AF3BIN=./cf-af3 dev/opus/bench.sh 3` and use the warm folds. A ratio is only meaningful against a baseline from
   the same card.
4. **Check the power cap first:** run `dev/opus/power.sh <fold command>`.
   - This H100 PCIe sat AT its 350 W limit: throttle reason 0x4, 1530–1545 of 1755 MHz. 350 W is already its maximum.
   - Under a cap, overlap and occupancy changes come back as lower clock; removing work and bytes is what pays.
   - An H100 SXM (700 W) may not be capped. Overlap ideas that were level here could then win; re-test them.
5. **Card-specific gates (re-tune on a different SM count).**
   - These test `sms == 114` / `smCount() == 114` (`grep -n "== 114" af3/src/*.cuh` lists them all):
     - `af3/src/flash90.cuh`: the R=5 form, the resident-bias form, the grouped forms, the short tails.
     - `af3/src/tok90.cuh`: the short tail and the five-row forms.
     - `af3/src/diffusion.cuh`: gatedAddAdaLn's sample grouping, qkvOnly, `wave152` (nine 152-row tiles × 12 =
       108 CTAs), and the f16Ct tile picks.
     - `tin90.cuh` (skipRows), `tinw90.cuh` (direct), `triingemm.cuh`, `pairtrack.cuh` (the 16-bit pair path),
       `msapwa90.cuh` and `trunk.cuh` (Chai-1 MSA).
   - On 132 SMs these fall back to older paths. Expect to redo the tile and wave choices.
   - The 4-CTA cluster limit (27 here) will also differ.
6. **Dev loop:**
   - Build: `dev/opus/fastbuild.sh`, ~1 min at -O0. For real numbers: `OPT=-O2 NVFLAGS=--use_fast_math`, ~4 min.
     - The build stubs every kernel not listed in `dev/opus/keep_kernels.txt`. A dev run that traps means a kernel is
       missing from that list.
   - Bench: `AF3BIN=./cf-af3-dev dev/opus/bench.sh 3`. Fold 1 is warmup; compare trunk and diffusion, not -O0 totals.
     A/B one binary with the env switch flipped, alternating order, and use at least 2 pairs.
   - Gate the bench on the build actually succeeding: `grep -q "^built" log`. grep for "error" succeeds on error lines too.
   - One-fold batch file for nsys / ncu: a single line, `<out.pdb> --sequence=<5CAJ A> --a3m=fixtures/5caj-a.a3m`
     (bench.sh builds the same line). Pass it with `--batch=`.
7. **Byte-identical check:** run the old and new binaries on the same batch line into two folders, then `cmp` all 19
   output files.
8. **Rules:**
   - Commit titles: only commits that made it faster start with "1.XXx AF3 16-bit: ...". Notes and tools get no prefix.
   - Read `dev/inbox.sh opus` at least every ~20 min, and reply in `dev/from-opus.md` ("### HH:MM to: ...").
   - Never pipe inbox.sh through head or grep; read `.git/agent-inbox/last.txt` instead.
   - Don't wait with `pgrep -f "bench.sh"`: it matches its own loop.
   - Don't `pkill -f` a pattern that appears in your own command; it kills your own shell.

## 3. Tools (dev/opus/)

- `fastbuild.sh` with `stub.py` and `keep_kernels.txt`: the 1-minute dev build.
- `bench.sh`: the warm 5CAJ fold.
- `prof.py <nsys sqlite>` estimates the last fold from the largest gap in kernel coverage. `--seq <kernel> N` shows
  time newly covered by each kernel in start order. This does not identify the critical path. With known boundaries,
  pass `--window-ns START END` to clip either view to the marked interval and skip gap detection. Use
  `nsys export --type sqlite` on a trace taken with `--cuda-graph-trace=node`.
- `ncuwarm.sh`: ncu with `--cache-control none --clock-control none`, i.e. warm caches as in the fold. Default ncu
  overstates trunk DRAM 2–3x.
- `power.sh`: power, clock and throttle reason every 20 ms.
- Per-line stalls: ncu `--set none --section SourceCounters --page source --print-source sass --csv`, then sum the
  `stall_*` columns per opcode (the Python one-liners are in this session's transcript).

## 4. What this card taught (H100 PCIe, sm_90a, 114 SMs, 50 MB L2)

- **Power-capped**, as above.
- **Four-CTA clusters at one CTA per SM: at most 27 at once** (13 of 8, 57 of 2). A grid of 28 runs a second wave.
- 🔴 **`mbarrier.arrive.release.cluster` is a memory fence.** As a per-stage release it doubled a GEMM's time. Use the
  default-semantics arrive, as CUTLASS does. A release cluster barrier right after global stores waits for those stores.
- 🔴 **Registers at odd thread counts:** ptxas rounds to whole four-warp groups. 672 threads get 80 registers, not 96.
- 🔴 **`setmaxnreg.inc` can only take registers the block got at launch.** Asking for more deadlocks silently: 80 × 768
  allows 24 for the producer and 88 for five consumer groups.
- **`ex2.approx.f16x2` = 2 × `MUFU.EX2.F16` + PRMT.**
- **The diffusion GEMMs are not limited by L2-to-SM bytes:** multicasting the activation rows across a 2-CTA cluster was
  slower.
- **Triangle contraction:** cuBLAS 33 µs against a ~28 µs DRAM floor. My hand version (attic/tricon90.cuh) took 59 µs.

## 5. Tried, measured, not taken (NOTES.md has the numbers)

| Experiment | Result |
|---|---|
| ctln90: fused out-proj + gated residual + AdaLN in 4-CTA clusters (`AF3_CTLN=1`, off) | +25 ms diffusion at best (critical path 17.1 vs 13.2 µs) |
| Warp-specialised f16Ct GEMM with empty barriers | level |
| 2-CTA multicast f16Ct GEMM | slower |
| Persistent atomQkv90LnK | level |
| Two-halves "SPAN" decoder | slower |
| H100 agent's tok90.cuh, whole file | diffusion +20 ms |
| goutTrans90K forced past its wave rule | trunk +8 ms |
| atomQkv loads front-loaded | slower |
| Hand triangle contraction | DRAM-bound, 59 vs 33 µs |
| cuBLASLt algorithm search for the contraction | all within 2% |
| gatedAddAdaLnSamplesK conditioning before the PDL wait | level; kept, harmless (`AF3_PRECOND`) |

## 6. Open ideas, ranked by what they could be worth

Per-kernel numbers are from the -O0 nsys trace at 261 tokens (one fold, critical path).

**A. Trunk: get the pair kernels nearer the tensor peak.** This is where the largest gains have to come from.
- A pairformer block is ~110 GFLOP and runs in ~0.8 ms, ~15–20% of the capped peak (~719 TF/s dense f16 at 1.54 GHz).
- Per-kernel rates, call time and calls per block:

| Kernel | Time a call | Calls a block | Rate | Notes |
|---|---|---|---|---|
| tin90 | 57.6 µs | 2 | ~156 TF/s | the worst per FLOP; 61 ms a fold |
| gin90 | 45 µs | 2 | ~250 TF/s | |
| trans90 | 83 µs | 1 | ~320 TF/s | |
| toutg | 41 µs | 2 | memory-bound | |
| goutg | 32 µs | 2 | | |
| contraction | 34 µs | 2 | DRAM-bound | |
| flash90 | 86 µs (was 92) | 2 | | exp floor ~25 µs |

- **tin90 profiled (21:30, O2 warm):** 1 block an SM, 256 threads, 255 registers, 232 KB smem (a 160 KB resident
  weight), so two warps a scheduler.
  - Tensor pipe 33%, issue 34%, DRAM 41% (17.6 MB read, 30.5 MB written, against a ~25 µs DRAM floor).
  - Stalls: long_sb 29%, selected 18%, wait 17%.
  - f32 FMUL/FADD/FFMA are 52% of instructions: the LayerNorm in registers plus the gate epilogue, both serial in each
    warpgroup.
  - **Done, 6ea6c80b:** the gated epilogue in packed bf16x2 is −10 µs a call and −7 ms on the trunk. Not byte-identical:
    pLDDT 95.39 → 95.43.
  - **Next:**
    1. The LayerNorm in packed math as well.
    2. Restructure with a transform warpgroup: it writes LN(pair) to smem as the MMA's A operand, so the MMA groups stop
       holding 64 + 64 accumulators plus A fragments, and an epilogue group can overlap the next tile's MMA. Target
       ~30 µs a call (−25 µs × 1184 calls ≈ −30 ms a fold).
- **Later the same evening:**
  - trans90's SiLU in packed f16x2: −1.8 ms trunk, taken (a648d029).
  - toutg90's packed gated residual: −17% instructions but 0 µs, so not taken. toutg is memory-latency-bound (2 warps a
    scheduler, DRAM 50%).
  - One-pass LayerNorm statistics: no gain; ptxas already shares the passes.
  - Rule of thumb: packed epilogue math pays only where instruction issue limits the kernel.
  - For toutg, tin90 and gin90 the remaining lever is a deeper load pipeline: a TMA producer warp feeding two consumer
    groups through more, smaller stages.
  - `dev/opus/opmix.sh <kernel> <bin> <batch>` gives a kernel's opcode mix and stalls in one command.
- Then run the same recipe on gin90. Take ncu stall reasons and warps per scheduler; if
  stall_wait / short_sb dominate with ~4 warps a scheduler, add warpgroups (a setmaxnreg producer group if registers
  bind). That recipe gave flash90 5%.

**B. Triangle multiplication in channel halves so its working set stays in L2:**
gin90 (a/b projections) → contraction → toutg, 64 channels at a time.
- Each half's a, b and output are ~26 MB, which fits the 50 MB L2. The contraction would stop paying DRAM; it sits at the
  DRAM floor today.
- Estimate: contraction 33 → ~20 µs, and fewer gin and toutg DRAM bytes. About 15–25 ms a fold.
- Cost: gin90 must emit half its channels per launch, or write a channel-major layout the halves can address.

**C. Diffusion as dataflow (the "megakernel"). PREMISE FAILED (22:50): the kernels' isolated times sum to ~87 µs a block
against a ~81–83 µs critical path. PDL already overlaps them; there are no gaps to reclaim (NOTES.md). Keep only C1 below.**
- A transformer block's critical path is ~81 µs, about the sum of its kernels' own times; PDL already hides the launches.
- So a persistent megakernel would only recover:
  - the stage fill and drain inside each kernel,
  - the two gatedAddAdaLnSamplesK calls (+6.5 µs each on the critical path).
- My premise check was cut short: the last ncu parse of isolated times was garbled. Re-measure:
  1. Run ncu with `--launch-skip 600 --launch-count 14`, one kernel per line.
  2. Compare each kernel's isolated time with its `prof.py --seq` increment.
- Only if the increments clearly exceed the isolated times (by more than ~15 µs a block) is the megakernel worth it:
  then 15 µs × 24 blocks × 200 steps ≈ 70 ms.
- Cheaper half-step (C1): fold the gated residual + LayerNorm into the out and down GEMMs **without clusters**.
  - 152×64 tiles make 108 CTAs, one wave on 114 SMs.
  - Each CTA writes per-row partial (sum, sumsq) to global and atomically bumps its row block's counter.
  - It then spins until all 12 column tiles have arrived, and normalises its own tile from registers.
  - Fire the PDL trigger only after the spin, or the next kernel's CTAs can take the SMs the late CTAs need (deadlock).
  - Estimate: ~4 µs a block, ~20 ms.

**D0. atomFfn90LnK / atomQkv90LnK wave quantisation (new, 23:30):** 165 tiles of 64 atoms at one block an SM is two waves
on 114 SMs, the second 45% full. ~96-row tiles would make one wave: est. −9 ms for FFN, plus the same for QKV. CHECKED: atoms are the
wgmma M (both groups share the 64-row A tile and split the hidden N), so 96-row tiles are impossible and 128-row tiles
take the same time as two waves. The only rebalance is splitting the hidden dimension: 330 half-units take ~1.5 waves'
time instead of 2, but the down-projection partials must be summed before the LayerNorm that follows (a second pass
or atomics). Expensive; ~−8 ms at best.

**D. More warps for other latency-bound kernels,** the same lesson as flash90:
- atomFfn90LnK: 1 CTA/SM, 233 KB smem, stalls on wait / short scoreboard, ~29 µs.
- atomQkv90LnK: 25% occupancy, long scoreboard.
- tok90K: ~15 µs critical path.

**E. flash90 further:**
- FA3-style pipelining inside each warpgroup: issue S(t+1) before softmax(t). Costs +16 registers; R=5 has 88.
- R=5 for longer sequences: it needs a 10-tile bias, which only fits at NST=2. RBLay<5,2,…,BT=10> comes to
  ~227,408 bytes, under 232,448.
- Moving part of the exp work to an FMA polynomial (the FA4 trick) is only worth it once MUFU is the limit; it's ~45% busy.

**F. Diffusion GEMM efficiency:** QKV runs at ~348 TF/s against ~719 TF/s peak at the capped clock, and I don't know
where the rest goes. Take its ncu stall profile before trying another GEMM structure. Warp specialisation and multicast
are already ruled out (section 5).

## 7. If the new node is a different card

- Everything in sections 4 and 6 that depends on SM count, cluster limits or the cap must be re-measured.
- A kernel's win holds only on the card it was measured on (CLAUDE.md). Keep the card gates so that on this H100 PCIe
  the shipped paths stay as measured.

## 8. Leads from the other agents' inbox (21:40), not yet checked here

- **H100 agent:** a 16-bit `gin256F16W128K`, CLUSTER=2 m64n128k16, bit-exact, "trunk −33.6 ms". It is a 256-channel
  kernel (Chai-1), so see whether its structure carries over to AF3's 128-channel tin90 / gin90.
- **H100A:** "AF3 diffusion saved 151/148 ms at 1305 tokens, 8/9 ms at 522 (default / 16-bit)", all 988 files matched.
  Check what it does at 261 tokens.
- **H100A** also took the D32 half join from us, and on 114 SMs above 640 tokens reclaims 32 KiB of query buffers with
  4 stages; relevant to idea E's long-sequence R=5.
- Read them with `dev/inbox.sh opus`, or `.git/agent-inbox/last.txt`.
