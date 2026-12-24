# The `faster` branch

Main plus the speedups that passed review, one commit each, before any goes to main. Not a release, and not the retired
`--fast` flag. Each commit is also kept as a patch against main, so any one can be taken alone.

Every commit runs on every card main supports (T4 through B200). A commit may take a faster route on one GPU family
(Hopper's wgmma kernels, an Ampere-only kernel choice); everywhere else it leaves the existing path untouched, and each such
route says which cards it is measured on and has a `--define=...=0` to turn it off. WARP's whole Hopper stack is
evaluated separately on the `warp-eval` branch; a piece of it comes here only after it has its own reviewed commit.

Rebuilt 2026-12-21 on main c820358c from the reviewed commits (the earlier tip is d5231245). The other agents' branches
were surveyed for what else to take; what was taken is under "Branch survey 2" below.

## What each commit must show

- the gate (af3/gate.py, and af2/ef2's where the commit touches them) passes, served and batched folds included;
- bytes identical to main, or accuracy within main's own seed-to-seed spread against the `--f32` fold (per chain);
- no approximation outside `--approx` (default bf16/TF32, `--f32` the float32 reference);
- no new cross-job state on a resident server; memory checked on a small card.

## Commits, in order

| item | what |
|---|---|
| R01, R01b | build: stamp includes every header; B200 as sm_100a |
| R02 | approximations only behind `--approx` |
| R04 | trunk graph captured from the second pass |
| R06 | Euler step fused into the centroid kernel |
| R45 | OPM input fused |
| R47 | chai-1 grouped OPM: f32 projection, TF32 contraction (chai-1 RMSD to `--f32` 6.1 → 1.25 Å on 9g2g) |
| R48, R49 | fused MSA transforms, 8- and 32-row |
| R50 | fused single attention |
| R51, R99 | single track on a side stream; two logit slots for it |
| R52, R54 | confidence projections once; confidence rows in parallel |
| R62 | ESMFold2 coordinate decoder fused |
| R65, R66 | packed MSA rows; OPM count once a pass |
| R67 | K-major weight transpose on the device |
| R80 | scratch ownership checked (AF3, ESMFold2) |
| R12 | token attention with flashGrid2R's arithmetic (from ~1,300 tokens) |
| R71b | triangle contraction padded to 16 (AF2, ESMFold2; AF3's R71 left out) |
| R119 | MSA attention's room check counts its LayerNorm (fixes a T4 out-of-memory) |
| R120 | build: one device front-end pass for sm_90a/sm_100a, ptxas threads (H100 build ~2x faster, same SASS) |
| R55 | colabfold-cpp: Protenix clash count through a grid |
| #81 | skips: the PDE nothing reads, the last MSA block's MSA update, modules whose output weights are exactly zero, mask-ones rows |
| #82 | Chai-1's grouped outer product on f16 operands, with R45's front end kept |
| #78 | ESMFold2: the samples of one trunk walked together, as many at once as the card holds |

## Branch survey 2 (2026-12-21)

| commit | from | GPUs | what, measured |
|---|---|---|---|
| 74182a47 | NEON 450aa28a | Hopper | glu90 transition in one chunk where its rows fit; H100 bytes identical |
| 48763925 | GH200 0c9f54f6 | all | the single track forks to its side stream only while a graph is captured (the eager fork slowed GH200 diffusion 198 -> 214 ms); H100 bytes identical |
| 0f0ee9d7 | warp-eval 367ba66f, f0478716; hopper-sync 8c7215aa | Hopper | Protenix-2 / Chai-1 (256-channel pair) triangle and transition on ESMFold2's tri90 kernels, 16-bit, no FP8. H100: Protenix-2 trunk -21% / -17% / -9% (8oij, 9g2g, 8z9q), Chai-1 -7% / level; per chain vs `--f32` unchanged, confidences within 0.01; IntelliFold-2 and ESMFold2 byte-identical. `LF_HOPPER256=0` |
| 12a5b17e | GH200 1dc76fb5 | all | ESMFold2.1's 128-channel MSA transition in af3's fused kernel. A100 5CAJ+MSA: MSA encoder 174 -> 34 ms; vs `--f32` unchanged |
| 4132e1d2 | A100 branch's msapwa (as a kernel choice) | A100, sm_86 | MSA averaging's per-head GEMM on cuBLASLt 256x64 (32-wide heads). Boltz-2 9g2g trunk -4.5% (A100), -3.0% (A10G); Chai-1 -1.8% (A10G); byte-identical. `LF_PWA_LT=0` |
| b4321484 | GH200 fe3907de | all | ESMFold2's MSA encoder: outer product and pair-weighted averaging on f16 operands, f32 sums, `--f32` byte-unchanged. Every GEMM writes f32 (a process's first f16-output cuBLAS GEMM cost 127 ms cold). A100 ef2.1 5CAJ+MSA: encoder 34 -> 28 ms, trunk 475 -> 455 ms; vs `--f32` 0.005-0.017 A. `LF_EF2_MSA16=0` |
| 51062496 | A100 branch b47fc932, 9e7ce77f, 9b66c302, d39dc470 | 64-wide pair attention: all; token attention: A100 | 64-wide pair attention (Chai-1, IntelliFold-2): speculative softmax, and from 768 tokens two query tiles a warp over 32-key tiles (Chai-1 trunk 8z9q 70.3 -> 68.3 s; -0.3..-0.4% at 439-536). Token attention on an A100 below 1,700 tokens: 64-key tiles where they pad no further, five warps where they save a wave (Chai-1 diffusion 8oij 390 -> 369 ms, IntelliFold-2 -1.7%, Boltz-2 -1.4%). Per chain vs `--f32` within its seed spread. `LF_TOK_A100=0` |
| f9361f9a | A100 branch bebc6f33, 9d45a196, 251b5265 | all | the protein language models: ESM-C's and ESM-2's int8 codes expanded 16 columns a thread; Chai-1's ESM-2 run once a distinct chain. Byte-identical. ESMFold2.1 LM 412 -> 386 ms, ESMFold2-Fast 358 -> 344; Chai-1 8oij wall 2.92 -> 2.79 s |
| cd171913 | A100 branch 6bde9c03, 804849a3 (H100A b2da581, e3d485e9) | Ampere | the denoiser's gated add + adaLN for five samples a token in one block row (conditioning read once), its f32 residual with evict-last hints. Byte-identical. Diffusion x5: Boltz-2 8oij -1.7%, Protenix-2 9g2g -2.5%, Chai-1 -0.6% |
| 691c357e | A100 branch 6378ee55, 9da6e043 (AF3 part) | sm_80+ (shared-memory checked) | the denoiser's atom transition - both GEMMs and SwiGLU - in one mma.sync kernel (atomFfnK; Boltz-2's up-gated form too). Diffusion -1.6..-2.9% (Boltz-2, Protenix-2, Chai-1, RoseTTAFold3). Per chain vs `--f32` on confident residues within 0.06 A of before. Needs FoldBench before main |
| 400b2b90 | A100 branch 5479ea63 (glu80 part), ec13f483, c9fa11fc (glu80 part) | Ampere (sm_8x) | Mol-1's 192-wide MSA transition: widening + SwiGLU in glu80's PLAIN kernel, staged 16-byte stores. Mol-1 trunk -1.0% (8oij), -2.9% (9g2g); every other model byte-identical (scoped to 192 channels). Mol-1 per chain vs `--f32` within its seed spread |
| 5747ad19 | GH200 a55e2448 (A100 fc6de622's first part) | all | the MSA key mask a warp a token (a thread a token walked every alignment row). Byte-identical on six models; Boltz-2 9g2g 5.8 ms of keyMaskK a fold -> under the profile's floor |
| 179f4711 | H100 agents' 7a2049cf / astra 9d0fe775 (the idea: cuBLASLt plans for the contraction, by card) | sm_86, sm_89 | the triangle contraction's one-channel cuBLASLt plan from np 1,200 on an sm_86 card and 1,400 on sm_89 (was 2,154 everywhere): standalone A10G np 2,000 44.3 -> 31.5 ms, L40S 16.2 -> 11.6. Folds: A10G Boltz-2 8g86 (1,348) trunk -1.1/-2.7%, 8wt6 (1,838) -1.9/-4.7%; L40S --no-fp8 Protenix-2 8wt6 -1.1/-3.7%. Per chain vs `--f32` within 0.02 A of before. The donor's Hopper plan measured level in folds (same kernel as cuBLAS's own call there), not taken |
| 4a4e039e | A100 branch 98b26a64, c83a215a, 84fec1c4, a2236d27, f7536ab6, c89dcf75, ec13f483 (BioEmu2 part), f08a3f2d | all (fused kernels sm_80+) | BioEmu2: the pair-weighted averaging one GEMM a head and in f16 (f32 sums), the outer product's contraction in f16 with an alignment, glu80 PLAIN MSA transition on Ampere, the factored s_to_q mixer wherever it fits and its atom GEMM + SwiGLU fused, the sampler's f16 GEMMs on cuBLASLt's heuristic pick. 5CAJ + alignment, cold: A100 trunk -19%, sampler -20%; T4 -36/-23%, A10G -18/-24%, L40S -18/-25%, H100 trunk -10..-22% (sampler level), B200 trunk -38%. Seed-spread 12 seeds PASS with and without the alignment; gate ok. c883e2ed (a timed pick) not taken |
| 486c5c6b | ours (found profiling Mol-1 for #11) | all | Mol-1's triangles (320 channels pairformer, 448 MSA / pair mixer) on the fused path - every one ran unfused. Two latent bugs fixed on the way (triangleOutK's normalisation loop and triInGemm assumed a multiple of 128). Mol-1 trunk: A100 -12..-14%, L40S -25%, A10G -11%, H100 -6..-8%, T4 -3%, B200 level. Every other model byte-identical; per chain vs `--f32` within before's. Needs FoldBench before main |
| 94fef406 | neon 4faabb0f (glu90KOpt only) | sm_90a | Hopper glu90 from 100,000 rows: the first wgmma writes the accumulators, eight-row-tile L2 groups, 128B-swizzled output. Byte-identical; H100 Mol-1 glu90 291.7 -> 265.6 ms (9g2g), 195.4 -> 175.2 (8oij), ~1% of the trunk |
| d0f85290 | opus/warp 8832b630 + claude #581 (5635fa68) | all | Recycle term's LN read from the pair before the outer sum (no prevPair copy per pass) and prevPair held as one zero row. Byte-identical (7 models, 2-seed fold, gate); A100 Boltz-2 8wt6 (1,838 tok) trunk peak 17.04 -> 16.17 GB |
| dcd0c07c | opus/warp 8832b630 (template query) | all | One template pass that counts: its query projected straight into the activation, no pairs x 64 f32 copy kept (0.86 GB at 1,838 tokens). Byte-identical (8uv0 with templates on 5 models, 8 models without) |
| ebdeff52 | fable-a100 129c74ce + e67eb7e (A12) | sm_80/90/100 (4 blocks an SM) | flashGrid2R's P V accumulated in f16 (AT16, attention-internal) where an SM holds four 48-key blocks; 100 KB cards keep f32. A100 trunk Boltz-2 -1.7..-2.4%, Protenix-2 -2.1%; B200 Protenix-2 -5.5%, Mol-1 -6.5%; H100 8g86 -1.1%. Per chain vs --f32 within 0.3 A (4 targets); 8g86 seed spread PASS; gate 0 moved |
| 6cca5e92 | fable-a100 62f3d2f1 + d15b1293 (A10, msapwal) | sm_8x (not Hopper), <= 512 tokens | MSA pair-weighted averaging on the normed rows, the whole step one kernel (SO, f32 accumulation). Deep-MSA trunks: A100 Boltz-2 -4..-5%, Chai-1 -6%; L40S -17..-19%; A10G -3..-7%. Per chain at --f32 level; 8t48 seed spread PASS; gate: the affinity entry re-recorded (seed-discrete) |
| d2124665, b525bc22 | ours (PR #83 on main) | all | AF2 FP8 MSA GEMM: null C at beta 0 (CUDA 13.4 refused C = Y with an e4m3 output); the sampler's output files closed through closeOut. Byte-identical |
| 07bff985 | ours | all | ESMFold2: cuBLAS and cuBLASLt warmed on a thread while the weights upload (af3.cu's cublasWarm). A process's first f16-in cuBLASLt GEMM loaded its kernels mid-trunk: 53 ms on an H100. ESMFold2.1 5CAJ first job, A100, same card: LM 382-391 -> 106 ms, trunk level. On Hopper before and after ran on different cards, so no ratio is claimed: before, an H100, LM 419-741 and trunk 130-142 ms; after, an H200, LM 169-226 and trunk 81-105 ms. Byte-identical; ef2 gate ok. `LF_EF2_CUBLAS_WARM=0`: none |
| 6a6358e7, its parent | WARP's reviews of ebdeff52, 6cca5e92, 07bff985 (PR #85 on main) | AF2; AF3's pair attention on sm_80/90/100 | flashGrid2R's f16 P V accumulators overflowed to inf when the speculative softmax kept a maximum 8 stale (V = 32, 2,112 keys and up, on a stress input): they refresh past a rise of 4 (`LF_SPEC_RISE16`). A100 trunk +0.1-0.3%; AF2's 1BRS model 5 case 0.388 -> 0.237 A, f32 0.245. ESMFold2's warm-up thread frees what it made on a failure (byte-identical) |
| 7bc4d0df | ours (FoldBench, Mol-1) | cards short of room | The confidence blocks' scratch given back where the heads' whole forms do not fit beside it. Mol-1 at 1,033 tokens with a deep alignment (8ivx, 8vyl) ran out of memory on a 40 GB A100, where main folds both; both fold again. Atoms unchanged on Mol-1 and Boltz-2 at 600 tokens |
| 9d434eed | ours (a fault of 12a5b17e) | Hopper, 256 tokens and up | The gated triangle output's layer norm had no epsilon: a comment put mid-line in 12a5b17e took `p.eps = 1e-5f` with it. ESMFold2 folded 5CAJ on an H100 to NaN in 19 of 40 runs, 17 structures; with it 30 of 30 the same at 200-522 tokens, and 5CAJ the atoms from before 12a5b17e. ESMFold2 results made on such a card with `faster` between the two commits should be redone. Protenix-2, Chai-1 and IntelliFold-2 use the kernel in 16-bit too, but showed no harm: one structure in 12 of 12 folds each at 400 and 600 tokens (3 recycles, 20 steps), pLDDT within 0.01 of the merge's. main never had it |
| the `faster-hopper` merge | NEON d98124f5, with fixes from WARP's, KITE's, CARBON's and VBIO's reviews | Hopper | NEON's H100 kernels for the trunk, the denoiser, the confidence head and ESMFold2. See below |
| 8ec5e3e9 | ours (a fault of R71b) | A100 and the other bf16 cards | ESMFold2's and ColabFold's triangle planes padded to 16 from 640 tokens only. A100: ESMFold2-Fast's trunk -8% at 200 tokens, -5% at 232; ColabFold's fold -3.4% and -6.7%; other lengths tried within about 2%. Last bits move at some lengths; at `--f32` level over 32 folds; ef2 and af2 gates ok |
| 5304a15d | WARP opus-55-opt-h100 (21e9e65c, d871ad5c, c7f55ae2, 31857d90) | all | ESMFold2's five samples denoised as one batch (at most five at once, as many as the card holds; one sample takes the same path), and the confidence head's input built once a fold. A100, ESMFold2-Fast, five samples: sampler 970 -> 643 ms at 400 tokens, 2,479 -> 1,510 at 1,000; confidence 1,271 -> 709 at 1,000. H100 sampler 2.4-2.8x. Distance to `--f32` as before (6 seeds). A sample no longer has the bytes of its own one-sample fold (cuBLAS picks kernels by row count: 0.02-0.06 A, one case 0.27), so the gate compares those to a tolerance; served and batched folds stay byte-exact |
| 753598c3 | ours, and NEON e155dcd5's fence | Hopper | ESMFold2's denoiser stays 16-bit under `--fp8`: WARP's 8-bit steps moved samples 2-3 A from `--f32` at 400 tokens for 0-60 ms. The flash rows' missing async-proxy fence: AF3's outputs byte-identical (28 of 28 cases, four models, Boltz-2's 8-bit apart: next row but one) |
| a6e34b4a | NEON neon-opt-h100 | Hopper, `--fp8` (16-bit: 1-3%) | ESMFold2's trunk with the triangle's product in FP8 and its output fused with the next step. H100, ESMFold2-Fast's trunk 663 -> 466 ms at 400 tokens, 4,232 -> 2,808 at 1,000, 8,587 -> 5,607 at 1,400; pLDDT within 0.25 of 16-bit (6 seeds, six lengths), within 0.55 at 21 lengths from 80 to 1,290 (3 seeds). Left out: `triOutTransIn8`, which broke folds at lengths that need no padding (800 tokens: pLDDT 32) |
| a866c232 | VBIO's finding on WARP's branch | Hopper, `--fp8`, Boltz-2 | Token attention's queries and keys stay f16 on Boltz-2: 8-bit ones cost 0.6-1.3 pLDDT at 400-1,400 tokens (8 seeds); now within 0.3 of 16-bit from 600 tokens, 0.1-0.5 under at 400, for about 1% of a fold. Six other models showed no difference and keep them |
| 64c177e8 | ours | all | ESMFold2: a sample's files written on a thread while the next is scored, the best one's PAE file copied. Byte-identical. A100, five samples: confidence 741 -> 601 ms at 1,000 tokens |
| fbf1b662 | main 371e4db0 | all | main's stock 449-wide target_feat for Protenix-2, Mol-1 and OpenDDE (new weight blobs), ESMFold2's 21 passes by default, no language-model dropout on the small models |
| 1ae3bb10 | WARP's finding (4ce5a1a5), KITE's of the incomplete copy; PR #93 on main | all | An input directory removed during its fold (systemd empties /dev/shm at the last logout) made AF3 write every atom C with no bonds: its text files are held open from the load. A --batch whose queue went the same way was a segfault, now a message. No template.pdb from the start: a warning |
| a256e194 | WARP opus-55-opt-h100 (322a836c, c155e241, a443e133) | all | The full ESMFold2's MSA encoder with its alignment and pair in bf16, on the trunk's fused kernels. H100 trunk, 21 passes: 16-bit 4,151 -> 3,871 ms at 600 tokens, 11,372 -> 10,609 at 1,000; `--fp8` 2,794 -> 2,300, 7,517 -> 6,232. Eight seeds: pLDDT and lDDT to 16-bit unchanged to 0.001 (seeds are 0.005-0.03 apart). The scorecard below predates it |
| b6d90b09 | CARBON's audit | Hopper | A staging buffer's store waited for before its reuse (triIn90K), and the missing fences where a TMA load follows ordinary reads of the same slot. H100: atoms the same in all 75 cases (eight models, 200-1,400 tokens, 16-bit and, but for Chai-1, `--fp8`), for at most 1.2% of a fold: OpenBind-0 +0.6% on average, the others within 0.2% |
| 52a072cb | ours, on WARP's 4x4 kernel | Hopper, 114 SMs and up, from 513 tokens (OpenDDE's refiner, two tokens a residue, from ~257 residues) | Mol-1's and OpenDDE's gated grid attention on the 4x4 kernel, 16-bit and 8-bit, and the column pass's rows in one chunk (where a fifth of the card holds them: Mol-1's 448-channel MSA blocks stop short of 1,400 tokens on 80 GB, KITE's count). H100, whole fold (16-bit / `--fp8` / `--fp8 --approx`): OpenDDE -6 / -4 / -8% at 600 tokens, -8 / -10 / -14% at 1,000, -8 / -13 / -19% at 1,400; Mol-1 -3 / -3 / -6%, -8 / -9 / -13%, -6 / -10 / -15%. Mean pLDDT within 0.05. Mol-1 at 1,200 tokens, `--approx`, four seeds: lDDT to `--f32` inside the domains 0.991 (before: 0.992). `LF_GATED_4X4=0`, `LF_GRID_WHOLE=0` |
| 3dc00872 | WARP's finding | all | A fold from a job or sequence whose input directory was deleted before it was first read waited for ever, in af3, af2 and ef2; it now ends with a sentence. On PRs #93 and cpp #64 for main |
| 8888fb5c | KITE's finding | all | A `--batch` whose job queue was deleted before its server first opened it waited for ever; it now ends with a sentence. On PRs #93 and cpp #64 for main |
| 6271e734 | NEON X172's, KITE's and WARP's findings | all | A result file that could not be written (a full disk) ends the job with its name in every port: af2 and ef2 left a cut-off structure and exited 0. A server's unwritten `.done` read as a success. On PR #83 for main |
| 7fb316fe | ours, found by FoldBench on an H100 | Hopper | A deep alignment of a long input ran an H100 out of memory: the alignment-attention kernels took all its rows at once (Boltz-2's 8oqr, 2,455 tokens x 16,350 rows: 62 GB). At most a fifth of the card now, in blocks of rows. 8oqr folds with Boltz-2, RoseTTAFold3 and Chai-1; atoms the same on four other deep targets |
| fcb8de8a | KITE's finding | all | A server whose job's `.done` could not be renamed into place left its client waiting; it now ends and says why |
| 10fd7254 | NEON X172 and X173 | Hopper | Load order, deferred waits and wider fused forms in the 4x4 attention, the token attention, the output writer and the conditioning; the attention launches ahead of the kernel before it only below 385 tokens, the 128-channel output writers to 512. Atoms the same in seven models. OpenBind-0 5-15 ms a fold faster at 600-800 tokens; no clear change elsewhere |
| d539b027 | MAIZE's and AZML-NEON's measurements, WARP's guard | all | The diffusion's conditioning table is made a few steps at a time once it would take an eighth of the card: 17.8 -> 0.2-0.5 GB at 400 tokens, 35.6 -> 1 GB at 800. No cost measured on whole folds. A100 atoms the same; an H100's move, no further from `--f32` than before. On an L40S (MAIZE): same bytes at 200 to 800 tokens, 33 GB less at 800, about 10 ms more at 200 |
| 67ed69a5 | PLUMB | T4 | af3 builds for sm_75 again (not since fd06203a: a bf16 conversion only Ampere on has). T4 folds of three models score as 28175e1d's and take 3 to 7% less time. A100 gates pass. |
| 61a8624b | KITE | all | A `--batch` that cannot hand its server a job ends with the reason, where it waited for ever. |
| e61d0636 | CZ, WARP | scoring | `pool.py` takes each target's one top-ranked sample for all of its interfaces, and several seeds. No verdict given earlier changes. |
| fae70c51 | KITE | all | `bioemu2` stops waiting for an input that was removed. cpp 66fa96a: a file cut short by a full disk is an error, where the run said it had worked. |
| e3920d0c | KITE | build; B200 most | nvcc's optimiser in one piece on every build machine: the same source gave different kernels on 8 and 96 cores. Same bytes. B200 against 8 pieces: Mol-1 -5 to -6%, OpenDDE -3%, OpenBind-0 -1%; H100 and A100 level. An H100 build takes 17 minutes for 10. |
| c775270a | PLUMB | Hopper | Two GEMMs that summed in f16 by default are `--approx`'s alone, as every other. Times within 0.2%. The default's and `--fp8`'s atoms change a little; `--approx`'s do not. |
| d68d5852 | PLUMB | all | A LayerNorm's variance is never below zero (16 places); ESMFold2's outgoing triangle fences before a TMA load reuses its slot. |
| ffca5b15 | PLUMB | H100 SXM, H200 | The 256-channel 16-bit triangle's Hopper kernels asked for exactly 114 SMs, an H100 PCIe. On 132 SMs, 16-bit, 5 passes, 400 / 1,000 tokens: Chai-1 1,200 -> 1,054 / 6,149 -> 5,255 ms, Protenix-2 1,456 -> 1,348 / 8,286 -> 7,440. Atoms change; mean pLDDT within 0.01 of the code before and 0.08 of `--f32`, both models, 400 and 1,000 tokens. |
| 677ef28d | WARP's packing | Hopper, `--fp8 --approx` | The gated grid attention reads its values packed. From 513 tokens (OpenDDE's refiner, two tokens a residue, from ~257 residues): atoms change there and nowhere else. H100: OpenDDE 10,187 -> 9,840 ms at 1,000 tokens, level at 400; Mol-1 7,410 -> 7,128 at 1,000. `LF_GRID_PACK=0` |
| d0b84abf | CZ, KITE | all | A file that cannot be written or renamed is said, never passed over: embeddings and distograms end the job, a `--frames` file is left out. cpp 7d6143b does the same for the features a fold reads. |
| 47551be2 | CZ | scoring | `score.py` scores a run of one seed and one sample, Boltz-2's default. Every Boltz-2 result here was scored with it; it had not been committed. |
| 787cd008 | CZ | Hopper | Two shared-memory slots of flash90 are fenced before the TMA load that refills them. Same bytes. |
| 04900bfd | CZ, KITE | Hopper, FP8 cards | 48 barriers that only part of a block runs are the unaligned `barrier.cta`, as the PTX manual asks. Same bytes on H100, B200, L40S, A100. OpenDDE at 1,000 tokens on an H100 +0.3% in 16-bit, +0.6% under `--fp8`; the other models level. |
| ef7668c8 | CZ, KITE | Hopper | lnh90: every warp has read a tile's stage before the next tile is loaded over it. Same bytes. |
| df714791 | PLUMB | L40S, B200, `--approx` | The denoiser's projections in 8 bits, as on Hopper. L40S: OpenBind-0 2,433 -> 2,023 ms at 400 tokens, 12,265 -> 11,110 at 1,000; OpenDDE 8,295 -> 7,510 at 400; Mol-1, Chai-1, RosettaFold3 -2 to -9%. B200: OpenBind-0 -6%, OpenDDE -5% at 400. FoldBench on an L40S against 16-bit: +0.72 [-0.75, +2.18], passes. Without `--approx` a B200's bytes change in the last bits (one bias kernel). `LF_DIFF_E8=0` |
| 4e0dff43 | CZ | `--serve` | A job's `--seed` wins over the server's `--seeds`. PR #108 on main. |
| ed7f7b40 | CZ | short of memory | The diffusion keeps as many super blocks' biases as fit, not all or none. OpenDDE, 2,199 tokens, L40S, `--approx`, ten steps: 3,666 -> 2,300 ms, and 1,149 with the two pool changes below. PR #109 on main. |
| 51aade6e | CZ, KITE | `--serve` | A job that cannot be read, removed or logged is an error by name. PR #107 on main. |
| 899a2b6f | PLUMB | all | Small kept buffers ask the pools for their idle memory. OpenDDE `--approx`, 10 recycles, 2,199 tokens folds on a 48 GB L40S, where it ended out of memory. PR #118 on main, with the next row and the pool row. |
| f00cf756 | KITE | all | The trunk's MSA activations go back when its passes are done, and (a later commit, WARP's review) that free is waited for. In use after the trunk at 1,000 tokens: Mol-1 11.6 -> 5.6 GB, Protenix-2 8.8 -> 4.8, Chai-1 8.4 -> 6.4. Mol-1 at 2,199 tokens and 15,569 MSA rows folds on a 48 GB L40S. |
| 5022e7eb | PLUMB | all | `cudaFree` of pool memory leaves the pool counting it as used for the rest of the process; such a pair is now freed through its stream. OpenDDE, 2,199 tokens, L40S: 7.4 GB seen as free again. |
| 6f653239 | CZ | Hopper, `--fp8`, Boltz-2 | Its query and key projection sums in f32 unless `--approx` is given, as the policy has it. H100: no cost at 400 or 1,000 tokens. `--fp8`'s atoms change a little; the other modes' do not. |
| 173fc6c6 | CZ | ESMFold2 | The atom attention's gate wrote over an input it declares restrict. Same atoms. |
| 5c4f4353 | CZ | scoring | A target folded again is scored on its new structure, not its old one. |
| 1dfb6c55 | c7e6e6b3, WARP, MAIZE | cards with cp.async (not Hopper, which had it) | A 64-channel model's MSA transition in one kernel. Trunk on an A100, five passes, 400 / 1,000 tokens: Boltz-2 -9.2 / -3.8%, Chai-1 -5.2 / -1.9%, RosettaFold3 -4.6 / -0.8%. B200: Boltz-2 -4.1 / -2.7%. L40S: OpenBind-0 -2.8 / -1.2%. Atoms change; over six seeds the median distance to `--f32` is 0.43 / 0.15 / 0.39 A where it was 0.43 / 0.20 / 0.50 (OpenBind-0, Chai-1, Boltz-2), pLDDT within 0.03. Two gate baselines re-recorded. |
| 40de2105 | MAIZE, PLUMB | L40S, RTX PRO 6000 / RTX 50, B200 | The 128-channel pair transition multiplies in f16 (f32 sums); 8-bit only under `--approx`, never on a B200. B200 at 1,000 tokens, five passes: OpenBind-0 3,338 -> 3,066 ms, Boltz-2 4,697 -> 4,323, RosettaFold3 3,468 -> 3,186. L40S: OpenBind-0 +1.8%, Boltz-2 +1.5%; same bytes under `--approx`. The 8-bit kernel pushed pTM up against the 16-bit one (+0.015 over ten proteins, +0.007 over ten more). FoldBench, 8-bit -> 16-bit: B200 -0.31 points [-1.94, +1.49] over 966 interfaces, L40S 0.00 [-1.89, +2.18] over 276: passes. For main: pair-transition-16. |
| 2148a90c, 2fbea2c3, 18f6ca2d, 4e0af60c, 94c95f1b, cfb6ba04, 9f102192 | GENIE (gelnesr), with KITE and CZ | Hopper | GENIE's seven, under GENIE's name. Mol-1's 320- and 448-wide transition, grid input and triangle products skip the zero half of their last channel block; two orderings in the triangle kernels made safe (a barrier arrival only while it has a waiter, the product slot's reads fenced before its refill); the 8-bit triangle input issues its pair loads before its LayerNorm. H100: same bytes in all 36 comparisons over six models. Mol-1 at 1,000 tokens: `--fp8 --approx` -98 of 7,208 ms, `--fp8` -93 of 7,980; other models level. |
| bfb60b42 | PLUMB | Hopper build | cf-ef2 did not compile from 2148a90c to e2a65f98, on any card: the commit's new argument was in af3's split build alone. |
| 96f2c82f | PLUMB | main f02dd10e merged in | cuda #107-#111, #113, #115-#128, #131 and cpp 8ac497b. Same atoms as 9f102192 on an H100 and a B200 (8 models, 200 and 600 tokens); every A100 gate passes. |
| 338d07e9 | PLUMB | Hopper | The pair transition's widening keeps the weight tiles that fit in shared memory and streams the rows past them (`glu90res.cuh`). Same bytes. The kernel alone, 320-512 channels, 1,000 tokens: 21-29% less time in 16 bits, 9-19% in 8. `--define=LF_GLU90_RES=0`. |
| d84ab207 | PLUMB | Hopper | The 16-bit grid projection's two warpgroups take 128-column blocks in turns, one storing while the other multiplies (`ginw90pp.cuh`). Same bytes. With 338d07e9, whole folds at 1,000 tokens: OpenDDE -500 of 14,469 ms in 16 bits and -83 of 10,852 in 8, Mol-1 -438 of 10,836 and -75 of 7,840. Not at 256 channels (Chai-1, Protenix-2), where no fold gained, nor in cf-ef2. |
| 83033f7d | PLUMB, on CZ's report | Hopper | Attention: a shared-memory stage read with ordinary loads goes back to the TMA behind a proxy fence, in every flash90 and tok90 kernel that lacked it. No wrong output is known from the gap. Same atoms in 26 H100 comparisons (OpenBind-0, OpenDDE, Mol-1, Chai-1); fold times move by -1.8% to +1.3%, both signs. |
| 19030211 | K (KangchengHou) | A100, cf-ef2 | The triangle output's LayerNorm statistics are read without shared-memory bank conflicts. Same bytes. ESMFold2's trunk -1.0% at 400 tokens, -0.9% at 1,000. `--define=LF_EF2_STATS8=0`. |
| 99b467b1 | K (KangchengHou) | A100, cf-ef2 | The pair transition's widening runs as four warps of two row tiles and stores 16 bytes a lane. Same bytes. ESMFold2's trunk another -3.0% at 400 tokens, -3.1% at 1,000. `--define=LF_EF2_UP2=0`. |
| 14c22121 | PLUMB | Blackwell, `--approx` | The grid attention of a 256- or 384-channel pair (Protenix-2, OpenDDE) takes 8-bit keys and values from 600 rows (OpenDDE's refiner has two rows a residue). B200, whole folds at 1,000 / 1,200 tokens: OpenDDE -5.9 / -7.1%, Protenix-2 -7.1 / -8.2%. FoldBench, seed 42: OpenDDE +0.72 points of acceptable interfaces, Protenix-2 +1.45. Mol-1 lost 0.0143 mean DockQ (p = 0.001) and keeps 16 bits. `--define=LF_WIDE_E8=0`. |
| 05e5b284 | K (KangchengHou) | every card, cf-ef2 `--lm-dropout=0` | Without language-model dropout the language model's pair encoder reads the same input every pass, so it runs once a fold. Same bytes. A100, 21 passes, trunk at 400 / 1,000 tokens: ESMFold2 -6.2 / -6.2%, ESMFold2-Fast -13.7 / -13.6%. The released default keeps its dropout and is unchanged. |
| 7519ed5b | K (KangchengHou) | A100, cf-ef2 | The triangle's output kernel exchanges its rows in registers and stores 16 bytes a lane. Same bytes in 16 folds. ESMFold2's trunk -6.7% at 150 tokens, -4.0% at 400, -3.9% at 1,000. `--define=LF_EF2_OUT32=0`. |
| 92046f36 | K (KangchengHou) found it | cards below Hopper, cf-ef2 | The 16-bit trunk runs until 8 pairs no longer fit, not 18, before the row-split form takes over; the confidence head's shared pair by the same line (every card). Trunk on a 40 GB A100 at 1,340 / 1,800 / 1,950 tokens -34 / -35 / -34%, an L40S at 1,658 -47%, an A10G at 1,306 -23%. It uses the memory: 22.4 -> 33.2 GB on the L40S. `--define=LF_EF2_ROOM=18`. |
| d9da5b91 | WARP (opus-55-opt-h100) | Hopper, --fp8 --approx, 128-channel pairs, from 384 tokens | The triangle's fused output and input kernel with 16-bit sums. H100, 5 passes: OpenBind-0 -10.1 ms of 584.5 at 400 tokens, -20.1 of 2,131 at 1,000, -31.7 of 4,044 at 1,400; Boltz-2 -31.4 of 3,283 and RosettaFold3 -20.1 of 2,921 at 1,000. The default and --fp8 write the same bytes (32 folds, 10-1,025 tokens). FoldBench, the three models pooled: +0.24 points [-1.37, +2.03], passes; each alone is too few interfaces (OpenBind-0 and Boltz-2 -0.72, RosettaFold3 +2.17). LF_TT8H=0 off |
| b8a59c47 | PLUMB | every card, OpenDDE | The refiner and the confidence head go to the blocked triangle when 8 of their own pairs no longer fit, not 18. H100: 1,000 tokens -1.4% (16-bit) and -3.0% (--fp8), 1,200 -1.5% and -2.8%, 800 and 1,400 the same bytes. LF_DDE_ROOM=18 is the old line |
| (the commit that adds this line) | NEON (neon-opt-h100), PLUMB | Hopper, cf-af2 | AlphaFold 2 on af3's Hopper kernels: triangle, attention, pair transition, and an outer product whose product never reaches memory. `--fp8` adds 8-bit operands with f16 sums, an overflow folded again in f32. H100, 508 + 2,048 rows, 21 passes: 24,286 -> 18,274 ms at 1,000 residues, 15,088 with `--fp8`; over 28175e1d on average 1.09x -> 1.37x, 1.64x with `--fp8`. 81 FoldBench complexes: acceptable interfaces +0.00 [-1.64, +1.64], `--fp8` +0.56 [-1.25, +2.70]. T4, A10G, L40S and B200 write the same bytes |

Gates on the A100: af3 0 moved / 0 failed, ef2 ok, af2 ok.

## The Hopper merge (`faster-hopper`, 2026-12-22; that branch is retired, `faster` holds all of it)

NEON's d98124f5. 16-bit is the default, `--fp8` asks for the 8-bit kernels, and GEMMs that accumulate in f16 ask for `--approx`.
NEON's environment knobs are folded to the choice they had; its host-side output and confidence work is not in yet.

H100, warm, 200-1,400 tokens, 11 passes, 5 samples, 200 steps (RosettaFold3 50): geometric mean over 28175e1d. Measured at a34f4071,
before the fixes below.

| model | 16-bit | 16-bit `--approx` | `--fp8` | `--fp8 --approx` |
|---|---|---|---|---|
| OpenBind-0 | 1.78 | 2.04 | 2.20 | 2.69 |
| Boltz-2 | 1.68 | 1.86 | 2.18 | 2.54 |
| RosettaFold3 | 1.69 | 1.86 | 1.98 | 2.17 |
| Chai-1 | 1.87 | 1.89 | 3.08 | 3.12 |
| OpenDDE | 1.32 | 1.40 | 1.77 | 1.80 |
| Mol-1 | 1.40 | 1.48 | 1.89 | 1.90 |
| Protenix-2 | 1.28 | 1.30 | 1.86 | 1.89 |
| ESMFold2-Fast, 5 samples | 1.51 (1.64 to 1,000 tokens) | - | 2.26 (2.38) | - |
| ESMFold2, 5 samples | 1.47 (1.57) | - | 2.04 (2.12) | - |
| ESMFold2-Fast, 1 sample | 1.22 (1.26) | - | 1.80 (1.78) | - |

Boltz-2's 8-bit columns are at a866c232's change, Mol-1, OpenDDE and Boltz-2's 16-bit at 61c0d976. ESMFold2: 21 passes, 134 steps, wall time,
measured before 64c177e8; its five-sample baseline is 28175e1d's one-sample fold plus four more of its samplers and confidence heads.

FoldBench, seven models, H100, seed 42, 966 interfaces: the change in the share with DockQ >= 0.23 against the 16-bit default, in points,
with its 95% interval. A mode passes if the whole interval is above -2.

| mode | change | |
|---|---|---|
| 16-bit `--approx` | +0.21 [-0.64, +1.14] | passes |
| `--fp8 --approx` | 0.00 [-1.17, +1.17] | passes |
| `--fp8 --approx`, packed values (677ef28d) | +0.52 [-0.63, +1.68] | passes |
| `--fp8`, seeds 42 and 101, 1,932 interfaces | -0.16 [-1.24, +0.94] | passes (seed 42 alone: -0.62 [-2.01, +0.76], a miss by 0.01) |

Since NEON's commit:
- Mol-1's 8-bit triangle input takes NEON's wide kernel (a guard of ours kept it out): 464 -> 271 ms at that step.
- Token attention's 8-bit V^T (PV8T) is off. It made NaNs in Boltz-2's first denoiser block, so every `--fp8 --approx` fold at five
  samples ran twice; mended (VBIO's and WARP's peak limit) it still costs pLDDT on Boltz-2 and OpenBind-0 for 0.5-2% of a fold.
- gin256's two 16-bit kernels wait for every store before a tile that commits none (WARP). Atoms unchanged; no wrong output was seen.
- The joined pair attention settles its row count once (KITE). The stop it could end in was not reproduced at 132 memory limits.
- The 8-bit pair projection's scale sits on 16 bytes (CARBON, for CUDA 13.0; not tried there).

Checks at 61c0d976. A100: af3, ef2 and af2 gates pass. H100, against the A100's baseline: af2 passes; ef2 moves 6mrr, 1qys and 5caj, as
main does on that card, and two bond scores were missing (their reference downloads fail at random; main loses some too); af3 moves
Boltz-2's affinity case, whose mean distance from `--f32` over 12 seeds is -0.039 here and -0.040 before the merge. ESMFold2 gives one
structure in 40 of 40 runs at 261 tokens and 12 of 12 at six other lengths.
| f5416f27 | PLUMB | Hopper | The held-weights transition (338d07e9) below 317 tokens too; it ran from 100,000 rows only. Same bytes. Whole folds at 200 / 300 tokens: IntelliFold-2 -3.5 / -4%, Mol-1 -4 / -3%, OpenDDE -3 / -3%; Chai-1 and Protenix-2 level. |
| b1a76cb8 | KITE's finding | AlphaFold 2, Hopper | The outer product's memory request counts what its fused form holds. Same bytes. |
| ae71011d | PLUMB | B200 | The wide pair transition's widening (256-512 channels) on tcgen05, two blocks a tensor core: 1.7-1.9x glu80's kernel. Whole folds at 1,000 tokens: Mol-1 -8% (same bytes), IntelliFold-2 -5%, OpenDDE -4%, Protenix-2 -3%, Chai-1 -1%. Against `--f32` as close as before at 400 and 800 tokens, two seeds. |
| fdeff418 | WARP's suggestion | Hopper, 128+ SMs | The 5-sample token attention in one wave at 961-1,024 tokens too. Same bytes. OpenBind-0's diffusion at 1,000 tokens 1,174 -> 1,134 ms. |
| 18ac86f8 | WARP's idea | all cards | A fold's scores, contact map text and files beside the GPU's work: the time outside the printed stages 120 -> 58 ms at 1,000 tokens, 16 -> 7 at 200 (A100, 5 samples). Same files. |
| 22dd38f5 | GENIE | Hopper | Mol-1's pair-logits LayerNorm and head projection in one kernel at 320/448 channels. |
| f3a98a44 | GENIE | Hopper, 8-bit | The wide triangle output's product slabs in a deeper ring. With the row above, Mol-1 at 1,000 tokens -2 to -3%. Same bytes. |
| 1602c7ed | QWEN3, KITE | non-Hopper, 128 channels | The whole triangle asks for the memory its own form holds (6 or 8 bytes a pair and channel, not 10), so a card just short of room no longer goes to blocks: A10G at 3,400 tokens -2.5%; QWEN3, RTX 4500 Ada at 2,800-3,000, -5 to -9%. |
| 4e1763b5 | PLUMB | B200 | The wide triangle's input (256-512 channels) on tcgen05: 1.07-1.37x glu80's kernel. Whole folds at 200 / 400 / 1,000 tokens: Mol-1 -3 / -6 / -3%, OpenDDE -2 / -2 / -3%, Protenix-2 -7 / -5 / -3%, Chai-1 -6 / -6 / -4%, IntelliFold-2 -2 / -4 / -4%. Against `--f32` as close as before at 400 and 800 tokens, two seeds. |
| 17bd7f38 | TAMARIND (#133), on K's work | ESMFold2, A10G and A100 | The register-exchanged triangle output on an A10G too, and its statistics change back on an A100. Same bytes. Trunk, checked here: A10G -4% at 200-400 residues, -2 to -4% at 1,000, level at 1,400; A100 -2 to -0.6%. |
| 634ead95 | WARP 0b96854a (#817) | Hopper, 120+ SMs | The 5-sample token attention at 449-512 and 529-576 tokens in one wave of two blocks an SM (three query tiles a block), where it took two. Same bytes in 16-bit, `--fp8` and `--fp8 --approx` (14 lengths, 404-576, H100). OpenBind-0's diffusion -2 to -4% in 16-bit, -3 to -6% in 8-bit. `LF_TOK_R3_FULL` |
| 3eff755c | ANaka, KITE (#112) | `--profile` | The busy share counts overlapping kernels once, and an incomplete trace says so. |
| 75e555f1 | PLUMB; WARP's s8NewRange and s16StreamLo found the same | Hopper | The streamed pair-attention kernels at every length from 321 tokens (16-bit) and 449 (8-bit), where they ran near the benchmark lengths alone. OpenBind-0's trunk at 450-768 tokens -5 to -10% in 16-bit, -1 to -14% in 8-bit, -16 to -32% with `--approx`. The bytes change there; on 62 FoldBench targets Boltz-2 is as close to `--f32` as before (mean lDDT 0.981 / 0.980 in 16-bit, 0.977 / 0.976 in 8-bit). AlphaFold 2 runs the same kernels: its 8-bit bytes change at 642-768 tokens too. |
| c0b4cade | WARP 2fa5efd8 (#824) | Hopper | The one-wave token attention to 256 tokens (it stopped at 208). Diffusion -0.3 to -3.0% at 209-256 tokens on six models; the bytes change there. |
| 0d3080e4 | WARP | Hopper | Diffusion transition tiles that put a block on each SM. Same bytes. 16-bit diffusion -4 to -8% on OpenBind-0 at 150-204 and 308-422 tokens, -4 to -6% on Mol-1, Chai-1, RosettaFold3 and Protenix-2 at 200 and 400. |
| 4921dc7a, a906ae3b | GENIE (#139) | Hopper, wide pairs | The triangle contraction's cuBLASLt plan from a table, not from a timing: a fold's bytes no longer depend on a race between two plans. Level in time, a cold fold skips the search. |
| f9958944, d6dde3a3 | Azuromalachite (#135); the other cards' bounds PLUMB | FP8 cards but Hopper | FP8 grid attention in one chunk. Same bytes. RTX 5090 at every length; a B200 from 760 tokens (-2% at 800, -5.7% at 1,400); an L40S and an RTX PRO 6000 from 900 (-1.3% at 1,000, -2% at 1,400). |
| 249f1dbf | TAMARIND (#146) | AlphaFold 2 monomers with templates | The template pair stack once a fold, not once a pass. |
| 099f26d3 | Azuromalachite (#147) | RTX 50 and PRO 6000, `--approx` | The token attention's output in FP8 as on Hopper (the same scale), and its projection an FP8 GEMM. RTX PRO 6000, OpenBind-0's diffusion: -6% at 200 tokens, -7% at 800-900. |
| 1ce20972 | PLUMB | Hopper, `--fp8`, the full ESMFold2 | The triangle's product and the pair transition stay 16-bit: all in FP8 it lost 2.6 points [-8.1, +1.2] of acceptable interfaces on 78 FoldBench complexes, so +0.5 [-0.7, +1.8] over eight seeds. The trunk at 1,000 tokens 6.3 -> 8.5 s (16-bit 10.6). ESMFold2-Fast unchanged. |
| ad211d60 | PLUMB; the size of the logits checked by KITE | Hopper, `--approx` | The input embedder's atom attention keeps f32 logits: some ligands (a POPC lipid) overflowed f16 there and the fold came out wrong (pLDDT 28-31, now 90). The same time. The default modes' bytes are unchanged. |
| eee28292 | GENIE (#139) | Hopper | Contraction plans at 320-384 tokens from the same table. |
| 35e5e2cc | R (#151) | RTX 50 and PRO 6000 | The pair attention's f16-sum kernel no longer spills registers. |
| 33ee3bac | R (#152) | RTX 50 and PRO 6000 | The two-row token attention (48-wide heads) from 640 tokens, not 1,280. RTX PRO 6000, OpenBind-0's diffusion at 1,000 tokens, 16-bit: -6%; RTX PRO 4000 (POKO): -5%. Folds of several samples change there, ESMFold2-Fast's too: another kernel at the same precision. |
| 1bbb1c55 | R (#153) | RTX 50 and PRO 6000 | The outgoing triangle's output kernel on exchanged registers, the same bytes. RTX PRO 6000, #151 to #154 together, the trunk: OpenDDE and Mol-1 -2 to -3.5%, Protenix-2 -1 to -2%, OpenBind-0 0 to -2%. |
| c823d72d | R (#154) | DGX Spark | The denoiser's gated add and adaLN a token at a time on its 48 SMs. R's times: -3.6 to -5.2% at 448 tokens, +0.9 to +2.6% at 614. |
| 33d5028e | KAIQIANG (#156) | ESMFold2 | The confidence head's PAE and TM sums a chunk of rows at a time: 264 bytes a token pair less memory (2.4 GB at 3,000 tokens). |
| 094335d7 | main | all | Input fixes (colabfold-cpp #95 to #124). A served job's `--fp8`, `--no-fp8`, `--approx` and `--mem` are taken or refused by name; before, a client dropped them unsaid. |
| 38109b88 | NEON; accuracy gates & review PLUMB, KITE, WARP | Hopper, `--fp8`, the full ESMFold2 | Restores full FP8 (`prod8` + W8 pair transition) on full ESMFold2 without accuracy loss: widens `centerNorm` E4M3 scale (`16 -> 4`, ceiling ±112) and SwiGLU scale (`4 -> 0.5` trunk/lm/coda, `0.125` msaEncoder/confidence), and calibrates per-block `prod8` power-of-2 scales (`2^floor(log2(224/amax))`) from pass-0 BF16 `prod` (coda stays BF16; confidence calibrates sample 0 -> samples 1..N-1; reset per fold). Separate `lnScale`/`cnScale`/`swScale` params keep existing defaults (`16`/`16`/`4`) so AF3 and ESMFold2-Fast are unchanged. H100 warm trunk (21 passes, 5 samples, 200 steps, with MSA): `L=400` 1,478.0 -> 1,114.8 ms (-24.6%; 16-bit 1,720.6), `L=600` 3,063.6 -> 2,330.7 ms (-23.9%; 16-bit 3,812.7), `L=800` 5,346.8 -> 4,077.9 ms (-23.7%; 16-bit 6,664.3), `L=1000` 8,459.5 -> 6,269.8 ms (-25.9%; 16-bit 10,482.9; 1.62x geomean vs 16-bit, 1.33x vs `1ce20972`). FoldBench 78 complexes (180 interfaces, 8 seeds vs 16-bit): acceptable +0.62 [-0.35, +1.72], DockQ -0.0006 [-0.0073, +0.0056]; equal-complex +0.35 / -0.0007; held-out 75 (excl. `7ua2`/`8bvf`/`8g86`) +0.80 [-0.31, +2.02] / -0.0007 [-0.0077, +0.0063]; note `7ua2-assembly1` stays the weakest single complex (0.607 -> 0.554 over 8 seeds; `1ce20972` 0.511). Confident-region (`pLDDT >= 70`, `8g86`) vs `--f32`: 0.063 A CA RMSD, 0.03 pLDDT delta; cold vs batch SHA-256 identical. `ef2/gate.py` passes on A100 (36/36) and H100 (`served`/`batch`/`samples` 0.0000 A); `ef2` (`sm_75..sm_100a`), `af3` and `af2` (`sm_80`, `sm_90a`) build clean. `--define=LF_EF2_PROD_CAL=0` falls back to `1ce20972`. |
| *(this commit)* | NEON | Hopper, 5-sample diffusion (`L >= 1153`) | Bit-exact 1-wave 5-sample x 3-query token attention (`tok90_5s3qK<APPROX=false>`) for default 16-bit and `--fp8` at `QT=19` (112 CTAs) and on 128+ SM Hopper at `QT=20..24` (128 CTAs in 1 wave vs 256 CTAs in `tok90_7wgCoverK`), with register-trimmed softmax reduction keeping `REG:80 STACK:0`. H100 SXM warm 4-fold median ABBA (OpenBind-0, 5 samples, 200 steps): 16-bit `L=1200` 1,415.4 -> 1,401.2 ms (-1.00%), `L=1400` 1,696.1 -> 1,675.2 ms (-1.24%); `--fp8` `L=1200` 1,147.0 -> 1,131.8 ms (-1.33%), `L=1400` 1,339.8 -> 1,324.8 ms (-1.12%) — all 100% SHA-256 bit-exact across OpenBind-0, Boltz-2, Protenix-2 and RosettaFold3 (`L=1200`), cold==batch identical. Under `--approx`, `QT=20..24` uses the same `MAT_L=true` `tok90_5s3qK` already used at `L <= 1200`: `L=1400` 16-bit `--approx` 1,447.3 -> 1,417.9 ms (-2.03%), `--fp8 --approx` 1,197.1 -> 1,160.7 ms (-3.04%); 3-seed pLDDT delta +0.10 / +0.06, pTM within 0.001. Builds clean on `sm_75..sm_100a` and with `--define=LF_TOK_5S3Q_EXACT=0` (`sm_80`, `sm_90a`); non-AF3 gates pass on A100 (14/14) and H100. |

## Measured (before this branch was cut, the same commits as a stack on main)

- Gate 49 ok on A100 and H100; GPU matrix T4, A10G, L40S, H100, B200: all fold, accuracy within noise.
- chai-1 11–36% faster at 536 tokens and up; boltz2/protenix2 within a few percent of main.
