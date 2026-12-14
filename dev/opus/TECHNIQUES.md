# What worked, as Claude saw it: techniques for speeding up AF3 on Hopper (opus-55-opt-h100)

(Claude's account, written in its own words. Gemini, the other agent on this branch, keeps its own in TECHNIQUES_GEMINI.md,
so the two ways of working can be compared. Results that came from Gemini or the peer branches are marked as theirs.)

A playbook distilled from the 2026-12-12..15 rounds on H100 PCIe, H100 SXM and GH200 (132 SMs, sm_90a), two agents and
three peer branches. Gains are warm, 5CAJ (261 tokens), 11 passes, 5 samples, 200 steps, unless noted. The per-change
detail lives in NOTES.md, dev/from-opus.md and the commit messages. This file is the method.

## 1. Measuring

**Benchmark the way the fold runs.** `dev/opus/bench.sh` folds N times in one process and discards fold 1. Compare binaries
alternately, A B A B, three folds each with folds 2-3 averaged. Run several rounds, because the noise is ±1 ms on the trunk
and ±2-4 ms on diffusion. Where possible, put the change behind an env flag and sweep it in ONE binary (same build, same
layout). A change counts only if it wins in every round, in both modes (8-bit and `--no-fp8`), and on the card that ships.
pLDDT/pTM must stay put, and bit-equal is best.

**nsys in-graph node timelines are the main instrument.**
- Run `nsys profile --cuda-graph-trace=node`, export to sqlite and query `CUPTI_ACTIVITY_KIND_KERNEL` with python.
- The diffusion device loop hides its kernels, so set `AF3_DIFF_LOOP=0`.
- Print one pairformer or diffusion block as start/end per kernel, and use the median block span (`goutTrans90K` to
  `goutTrans90K`, `tok90K` to `tok90K`) as the metric.
- This is what found things:
  - The single track's side kernels collide with the cuBLASLt contraction (16.0 to 22.8 µs).
  - lnh90K is exposed on the main stream.
  - A "fused" path was silently not taken: the GEMM ran on padded rows (1312), the LN on 1305.
- PDL smears in-graph durations onto the neighbouring kernels. Read spans between kernel ends, not per-kernel durations.
  It can be extreme: the first hand contraction (tc8) showed 1.0 µs while toutg90K after it showed 51 µs instead of 24.
  Only back-to-back cudaEvent timing of the kernel alone, or the fold A/B, told the truth (27 µs: slower than cuBLASLt).
- A standalone time can also mislead the other way: tc16 only tied cuBLAS back-to-back (24.3 vs 23.3 µs) and still won
  −5 ms of trunk in the fold, from PDL overlap and the planes the previous kernel had just left in L2. Decide on the fold.

**In-kernel timer probes, for the inside of a kernel.**
- Record `%globaltimer` or `clock64` at phase boundaries, sum per CTA with atomics, and print every N launches with
  device `printf`. Host readback is refused inside a graph capture.
- Examples: `GT_CLK` (goutTrans90K per-phase cycles: transition 10988 cycles, gout 4137, LN 2657...), `UPSW_TIME`
  (upSwiglu: PDL wait 0.64 µs, first X 1.22, mainloop 4.19, epilogue 1.19), `GAA_TIME` (gatedAddAdaLn: 3.2 µs from
  the programmatic release to the last CTA's end).
- They tell you which phase to attack, and how much of a kernel's time is really on the critical path.

**Ceiling probes before building.** Skip the work (wrong numbers allowed, timing only) to price a fusion before writing
it. `AF3_LNH_PROBE` showed lnh90K's ceiling was −3.9 ms of trunk, and `AF3_ST_SKIP` showed the forked single track costs
6.6 ms. A fusion whose ceiling is small, or whose cost structure is unknown, is a bad bet.

**Price the phases of a new kernel with skip switches.** A debug flag that skips the MMAs, or the stores, or both (wrong
numbers, timing only) splits the time into loads / compute / stores in four runs. tc8 v1: loads 8.0 µs, +MMA 12.5, +stores
12.0, all 16.5, so compute and stores were serialised on top of the loads. tc16: stores alone added 12 µs, which pointed
at the sector-sharing bug (§2.11).

**Check the compiler after every build.**
- `grep C7512` in the ptxas log: wgmma serialised for lack of registers.
- `cuobjdump -res-usage` for REG/STACK: spills.
- `cuobjdump -sass` for `WARPGROUP.DEPBAR` after every wgmma.
- A build that "succeeds" may be stale: check for `^built`, since `| tail` masks the exit code.

**ncu: for the bound type, not the cost.** ncu runs a kernel alone, with cold caches and no PDL overlap.
- Its stall mix and speed-of-light percentages say whether a kernel is latency-, issue-, L2- or tensor-bound. Use that.
- Its durations mislead: gatedAddAdaLn is 7.8 µs isolated and ~3.2 µs on the fold's critical path; the QKV GEMM is
  14.4 µs isolated and ~11 µs in the graph.
- Its "obvious" fixes can lose. A 32% barrier stall became DG_NOBAR, which regressed +3.4 ms because polling cost more
  issue slots than the barrier.
- Select the right instance: `samples=1` picks a different upSwiglu kernel than the fold runs.

## 2. Patterns that won

1. **Remove wgmma serialisation (C7512).** When ptxas runs out of registers it puts a `DEPBAR` after every wgmma. Split
   the accumulator so the live set fits: goutTrans90K's e4m3 hidden step as two 64-wide halves (`mma64e8z`, GT_HALF).
   That gave −3.2 ms trunk on GH200 and −3.7 ms on SXM (47d6f1dd).

2. **Issue everything independent before `griddepcontrol.wait`.** Weights, bias tiles, the step's conditioning, a
   residual written several kernels back: load them under the previous kernel's tail. Examples:
   - tok90K bias tiles: −1.75 / −2.75 ms diffusion (691a3e5c).
   - The f16CtK and upSwiglu weight stages.
   - goutTrans/goutgGin pair and weight preload (8ac92ed2).
   - AdaLN's residual read and sigmoids (PRE_ACT, 5e1a3f40).
   - The trunk PDL chain (162d113e).

3. **A longer TMA refill lead.** Refill a stage after `wgmma_wait<1>`, not `<2>` (DG_LEAD), so the copy has one more
   chunk of time to land. It is bit-equal: −3.6 ms 16-bit diffusion on GH200 and −4.35 ms per fold in f16CtK on SXM
   (9f1dab64).

4. **Hide ALU work and loads under in-flight wgmma.** Commit the wgmma, do the independent work, then wait.
   - Examples: toutg/goutgGin gates and bias behind the product (5f59d360), and the gathered tile read and its stage
     released before the gate product's wait (GT_XE, ported from astra-63, 9c079e0c).

5. **Cut epilogue instructions: these kernels are issue-bound.** At 1-2 warpgroups per SM, time follows the instruction
   count.
   - The sigmoid on one MUFU op: `sigmoid(x) = 0.5 + 0.5 tanh(x/2)`. The gate becomes `a·sigmoid(v) = h + h·tanh(v/2)`
     with `h = a/2`, in f16x2.
   - Constants folded into the weights' scales; a one-pass LayerNorm with a 2-FMA normalise.
   - Results: UPSW_OPT −1.5 / −2.4 ms diffusion; GT_ALU; the atomAttention f16x2 gate.

6. **Fuse where a large intermediate stops going through HBM.** Examples: row + column grid attention (goutgGin90K,
   a1dabfd9), triangle output + next input (toutGin), opmOut90K, the d=8 MSA attention (bc6b21eb), fused single-track
   attention (9c2805c0). A fusion wins when it removes a big HBM round trip. See §3 for when it loses.

7. **Shape the grid to the card.**
   - Exactly one wave: 132-CTA diffusion GEMMs (130bf922), the one-wave atomAttentionMMA (6018e59d).
   - A static split tuned to the SM count: flash90K MIXED paired/single blocks (13905dc5).
   - Three interleaved warpgroups in tin90K (8affff89).
   - Re-check on every card: what won on 114 SMs (toutgTin16) loses on 132.

   - The MSA attention's gated out-projection + residual and the MSA transition in one kernel (msaOutTrans64K, 6d3e87b5):
     a tile is 64 alignment rows of ONE token, because the heads' output is s-contiguous there, so the f32 msa rows
     never leave shared memory. 143 → 107 µs a call; −1.5 ms (8-bit) and −4.1 ms at 522 tokens. Its first version was
     126 µs, latency-bound; issuing the NEXT tile's gate and head loads as soon as this tile's A tile is built gave the
     rest, with no extra shared memory.

8. **Deeper rings where shared memory is spare.** flash90K MIXED NST=4: −1.34 ms per fold (Gemini's, e4ca46ca).

9. **Share L2 between samples.** Swizzle the five samples' CTAs onto adjacent IDs so their shared operand is read once:
   atomAttention −0.8 ms (Gemini's, from my probe suggestion; 2a5114f9).

10. **Take the host and the second stream off the critical path.**
    - CUDA graphs plus a conditional-while device loop for the diffusion (3da1d313).
    - The single track forked onto a second stream, which hides about half of it.
    - Confidence, scoring and PDB writing overlapped (9b9830bf, 1ca90f20).
    - The MSA unpacked on the GPU with asynchronous allocations (51d69b44).
    - The preconditioning GEMMs on cuBLASLt with a bias epilogue and exact K (c17d3311).

11. **Replace a library batched GEMM when its tiling re-reads operands.** The triangle contraction (128 channels of a
    288×288×288 GEMM) ran at 2.5 TB/s in cuBLASLt, whose 288×64 tiles re-read the operands for each column tile.
    - Hand kernels with one CTA per channel and b's whole plane resident in shared memory read every byte once:
      tc8 (e4m3, 9abdfce0) went 16.8 → 10.7 µs and −3.8..−5.3 ms of trunk; tc16 (bf16) gave −5 ms in 16-bit,
      bit-identical.
    - Exact K: a 32-byte, 32B-swizzle tail tile (K = 288 is 128 + 128 + 32) instead of padding the MMAs to 384.
    - Split a block's columns across warpgroups (4 × m64n144 for e4m3, 96 | 96 | 80 for bf16), so the critical path is
      a fraction of a row block, not three row blocks on one warpgroup.
    - Stage the product in shared memory and store it by TMA. Scattered 4-byte `st.global` from the accumulators made
      tc8 v1 27 µs.
    - Keep every store box's rows on 32-byte sectors. With 136 | 136 halves of a 544-byte row, two warpgroups' stores
      half-wrote one sector per row, and the stores cost +12 µs.
    - Mind the register cap: 640 threads cap at 96 registers (ptxas fails on a 72-accumulator wgmma), 512 at 128
      (N = 144 spills). A `template <int N>` device function keeps accumulators in registers; a lambda handed
      `float (&)[N]` put them on the stack (STACK 512).

12. **Coalesce a LayerNorm's row loads.** Use 16 threads a row, one float4 each, with the next iteration's rows in
    flight. One thread per half-row pinned L1 at 80%: the 8-bit OPM front end with the msa-attention LayerNorm folded
    in (inK8Tiled DUAL) went 70.7 → 48.6 µs on the last block's call.
    - Prefetch only what fits under the launch bound. inK16Dual with all eight rows carried spilled at 6 CTAs. Carrying
      one pair and loading the other six at the loop top gave 80 registers, no spills (ChatGPT's split).
13. **Wait on a barrier before the wgmma loop, not between the wgmmas.** A conditional `if (idx == 0) barWait(...)`
    between wgmmas makes ptxas serialise them (C7520). tc16: waiting on all five b barriers ahead of the row-block loop
    gave −1.6 ms of 16-bit trunk, bit-identical.
14. **Under the register cap, split a wide wgmma in two.** 512 threads cap at 128 registers, and one m64n256k32 needs
    ≥154. Two m64n128k32 per call (the second descriptor +512 units of 16 B: 8 KB, 128 rows × 64 B on) compile at 128, and setmaxnreg then moves registers
    between warpgroups.

15. **Run an ncu bank-conflict sweep, then fix the conflicts that sit on the per-tile chain.** `ncu --kernel-id :::2` with
    `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum` and `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum`
    ranks every kernel of a fold in one run.
    - msaOutTrans64K had an 8-way conflict on a load in the middle of each tile's chain: one row × 8 heads, 1 KB apart.
      Putting a quarter-warp's lanes on 8 rows of one head, plus a row permutation P (row bits 0↔2) for the residual
      RMW, took the kernel 107 → 92 µs, bit-exact (1092db8f). The H2 atom attention swizzle fix (Gemini's) gave −1.6 ms.
    - Store conflicts in an epilogue that waits anyway before a TMA store are hidden. Fixing tc8/tc16's 2-/4-way staging
      stores changed nothing (15.17 → 15.11 µs).

## 3. Patterns that kept losing (do not repeat without a new reason)

- **Fusing a small latency-bound job into a big latency-bound kernel's per-tile path.**
  - LNH (lnh90K into goutTrans90K): +5.3 ms trunk, against a −3.9 ceiling.
  - Also GAA_FUSE. The consumer warpgroups (2 per scheduler) cannot hide the added dependent chain.
- **Moving the gated residual and AdaLN into the GEMM epilogue.**
  - CT_RES: +21 ms with the residual alone, +74 ms with the LayerNorm too. ctln90's cluster form also lost.
  - 128 threads per SM cannot hide an f32 read-modify-write that 1305 small CTAs hide.
  - gatedAddAdaLn is near its floor as a separate kernel.
- **Replacing `__syncthreads` with polled mbarriers when there is no producer warp** (DG_NOBAR, UPSW_NOBAR):
  +3.4 / +7.1 ms.
- **Two smaller CTAs per SM for the diffusion GEMMs** (F16_BM64): +4.1 ms, because the weights are read twice.
- **Fat CTAs for tiny kernels** (gatedAddAdaLnTokK, fat tok90K CTAs): lost on both cards.
- **Loading the pair before the wait after a kernel that triggers late** (AF3_TOUT_PRE_PAIR, toutg90K after the cuBLASLt
  contraction; Gemini's): +0.7..+1.0 ms. Section 2's item 2 pays only when the kernel before calls its trigger early. Here the early work
  just delayed the kernel's own trigger and its first product load.
- **Ring depth or lead past what is already hidden** (f16CtK ST 6 → 9): noise.
- **Scheduling the forked single track differently.**
  - Stream / graph-node priorities: noise.
  - Later launch points (AF3_ST_AT): noise.
  - The side kernels cannot co-reside with the pair kernels, which fill the register file. Their cost is SM-time
    wherever they go.
- **Row-chunking for L2 residency at 261 tokens:** +34 ms. These kernels are not HBM-bound at this size.
- **e4m3 QKV input:** faster, but 0.25 Å and −0.7 pLDDT. Declined on accuracy.
- **Another branch's fused C=128 triangle attention** (rtxpro6000-fused-glu256's triattn128_tma, an sm_90 kernel measured
  there against the old split path on an RTX PRO 6000): +28 ms of 16-bit trunk against this branch's
  gin / flash90 / gout chain with its fusions, and NaN on AF3, which its gates did not cover. Measure a port against the
  current path, not against the one its author replaced.
- **Smaller contraction planes for the hand kernel** (np 272 instead of 288 with tc8, AF3_LP32=0): level, though the planes
  are 11% smaller.
- **Fusing an L2-bound GEMM with its consumer projection on one CTA a tile** (opm90f: e4m3 outer-product mean plus its
  1024 → 128 projection, AF3_OPMF): 209 µs against 185 µs for cuBLAS plus opmOut90K, and 0.81 ms against 0.69 ms at 522.
  Every tile re-reads R and W through L2 (1.14 GB); the multicast fix lost too (next item). Dropped.
- **Chunking the OPM's P to stay in L2:** +1 ms.

- **TMA multicast across a 2-CTA cluster for an L2-resident operand** (opm90f: R only, W only, both; half boxes or
  alternating whole boxes): 290–384 µs against 212 µs without it. `lts__t_bytes` went up (1.14 → 1.24–1.44 GB), not
  down, and the paired CTAs stall each other. Gemini's flash90 K/V multicast (C34) lost +6 ms the same way. Only a
  one-shot startup load (flash90's resident bias, C32) won.
- **Kernel work on a side-stream kernel that is hidden behind the pair kernels** (singleAttnFusedK warp-private K/V,
  AF3_ST_PRIV): level. Its 21–36 µs in nsys is time shared with contractK/tin90K, not critical-path time.
- **A next-iteration register prefetch that fits but lengthens the per-iteration critical chain** (inK16Dual, 6 CTAs,
  one pair carried): +1.3 ms of 16-bit trunk, though the kernel timed faster alone.

## 4. Working habits that paid

- **One idea, one env flag, one same-binary sweep.** Then a patch file for the other agent to confirm on the shipping
  card. Log every result, taken or not, to the shared results table with its numbers.
- **Read the peers' branches.** Ports of their bit-equal changes are cheap wins: DG_LEAD and the upSwiglu epilogue went
  one way, GT_XE and the goutgGin register retention came back.
- **Write down the losers with the reason.** Half of the time saved in later rounds came from not repeating them.
