# What worked: techniques for speeding up AF3 on Hopper (opus-55-opt-h100)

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

**Check the compiler after every build.**
- `grep C7512` in the ptxas log: wgmma serialised for lack of registers.
- `cuobjdump -res-usage` for REG/STACK: spills.
- `cuobjdump -sass` for `WARPGROUP.DEPBAR` after every wgmma.
- A build that "succeeds" may be stale: check for `^built`, since `| tail` masks the exit code.

**Check ligand bond geometry, not only protein pLDDT/pTM.** Precision regressions (e.g., quantising AdaLN scale/shift
weights) can leave protein pLDDT flat while visibly degrading ligand bond dRMSD (`0.0478 -> 0.0539 Å`).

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
     released before the gate product's wait (GT_XE + goutgGin reg residual, 9c079e0c).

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

8. **Deeper rings where shared memory is spare.** flash90K MIXED NST=4: −1.34 ms per fold (e4ca46ca).

9. **Share L2 between samples.** Swizzle the five samples' CTAs onto adjacent IDs so their shared operand is read once:
   atomAttention −0.8 ms (2a5114f9).

10. **Take the host and the second stream off the critical path.**
    - CUDA graphs plus a conditional-while device loop for the diffusion (3da1d313).
    - The single track forked onto a second stream, which hides about half of it.
    - Confidence, scoring and PDB writing overlapped (9b9830bf, 1ca90f20).
    - The MSA unpacked on the GPU with a 16-slot pinned index ring and async pool allocations, removing the per-pass
      host unpack and `cudaEventSynchronize` stall (51d69b44).
    - The preconditioning GEMMs on cuBLASLt with a fused bias epilogue, exact K (384 vs 392-padded), Hopper large-tile
      heuristics, and zero-host-sync device-pointer FP8 scaling (`A/B_SCALE_POINTER`) on the gate path while keeping
      AdaLN scale/shift (`wNorm`) in FP16 (c17d3311).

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
  contraction): +0.7..+1.0 ms. Section 2's item 2 pays only when the kernel before calls its trigger early. Here the early work
  just delayed the kernel's own trigger and its first product load.
- **Ring depth or lead past what is already hidden** (f16CtK ST 6 → 9): noise.
- **Scheduling the forked single track differently.**
  - Stream / graph-node priorities: noise.
  - Later launch points (AF3_ST_AT): noise.
  - The side kernels cannot co-reside with the pair kernels, which fill the register file. Their cost is SM-time
    wherever they go.
- **Row-chunking for L2 residency at 261 tokens:** +34 ms. These kernels are not HBM-bound at this size.
- **e4m3 QKV input and AdaLN `wNorm` quantisation:** faster, but e4m3 QKV cost 0.25 Å and −0.7 pLDDT, and e4m3
  `wNorm` (AdaLN scale/shift) degraded ligand bond geometry (`0.0478 -> 0.0539 Å`). Declined on accuracy.
- **Eager diffusion steps before conditional graph capture (`AF3_DIFF_EAGER=1..3`):** +0.2..+1.7 ms. Without profiler
  overhead, `cudaGraphInstantiate` already finishes under `preG`, so eager steps only trade zero-overhead graph replay
  for host launch latency.
- **CUDA graph capture on one-shot heads (`AF3_CONF_GRAPH=1`):** capture/instantiate overhead outweighs the launch
  savings when a head only runs once per sample.

## 4. Working habits that paid

- **One idea, one env flag, one same-binary sweep.** Then a patch file for the other agent to confirm on the shipping
  card. Log every result, taken or not, to the shared results table with its numbers.
- **Read the peers' branches.** Ports of their bit-equal changes are cheap wins: DG_LEAD and the upSwiglu epilogue went
  one way, GT_XE and the goutgGin register retention came back.
- **Write down the losers with the reason.** Half of the time saved in later rounds came from not repeating them.
