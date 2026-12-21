# The `faster` branch

Main plus the speedups that passed review, one commit each, before any goes to main. Not a release, and not the retired
`--fast` flag. Each commit is also kept as a patch against main, so any one can be taken alone.

Every commit here is portable CUDA: it runs on every card main supports (T4 through B200), and was checked on them.
WARP's Hopper-only work is evaluated separately on the `warp-eval` branch; a piece of it comes here only after it has
its own reviewed commit.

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
| R71, R71b | triangle contraction padded to 16 (AF3; AF2, ESMFold2) |
| R119 | MSA attention's room check counts its LayerNorm (fixes a T4 out-of-memory) |
| R120 | build: one device front-end pass for sm_90a/sm_100a, ptxas threads (H100 build ~2x faster, same SASS) |
| R55 | colabfold-cpp: Protenix clash count through a grid |

## Measured (before this branch was cut, the same commits as a stack on main)

- Gate 49 ok on A100 and H100; GPU matrix T4, A10G, L40S, H100, B200: all fold, accuracy within noise.
- chai-1 11–36% faster at 536 tokens and up; boltz2/protenix2 within a few percent of main.
