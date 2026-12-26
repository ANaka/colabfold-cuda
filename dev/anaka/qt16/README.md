# Four query tiles on two H100 SXMs

The grouped kernel was **1.77% to 2.36% faster** than the reference across the four comparisons below. Each card cleared the paired timing rule with prefetch both off and on. This result is specific to the isolated kernel at 1,000 rows.

| H100 SXM | Bias prefetch | Reference / grouped | Saved per launch | Twice same-build p95 | Quartets faster |
|---|---|---:|---:|---:|---:|
| A | Off | 1.02363× | 0.916 µs | 0.906 µs | 48/48 |
| A | On | 1.01765× | 0.685 µs | 0.482 µs | 48/48 |
| B | Off | 1.02261× | 0.877 µs | 0.478 µs | 47/48 |
| B | On | 1.02030× | 0.763 µs | 0.316 µs | 48/48 |

The first comparison cleared the noise threshold by only 0.010 µs. We repeated the protocol once on a second physical card after seeing A. The two allocations ran the same executable with CUDA 13.0 on NVIDIA H100 80GB HBM3 devices with 132 SMs, a 700 W limit and driver 620.70.10. The two analyses use separate timing controls.

For the reference and grouped kernels, CUDA 13.0.88 emitted 80 registers per thread, no stack or spills, and 14 static 3D TMA load sites each. Both fit one block per SM. Including 1,024 static bytes, shared memory was 231,592 and 215,144 bytes per block respectively. Transfer counts below are logical requests based on the loop and branch structure.

**Follow-up.** On a [third H100](../four16) both settings missed the same-build noise cutoff. The [additional known-answer and padding checks](../qtcheck) passed. Keep these sessions separate. A [post-hoc check of measurement drift](drift.md) also found that the measured gain shrank over the course of every block.

## Comparison

This is an isolated synthetic attention benchmark for n = 1,000. Both kernels use half-precision K/V, unsigned byte bias, 16 heads, five samples and a 48-wide head. The last key tile has 40 live rows and uses the 48-key arithmetic path.

The control is `tk90::tok90_5s2qK<false,48,true,2,true>` from [BIO-RAT’s #494 at 21e9d084](https://github.com/sokrypton/colabfold-cuda/blob/21e9d084d08a933580fdedb6f6d68eb5cd21f0fa/af3/src/tok90.cuh#L8652-L9468). The generator verifies four headers, copies the control kernel verbatim and reuses its active arithmetic blocks for `tk90::tok90_QT16K`. Both compile in the same translation unit. We did not compare the standalone and application binaries.

For each four consecutive query tiles, two adjacent CTAs divide the work as follows.

| Block | Tile 0 | Tile 1 | Tile 2 | Tile 3 |
|---|---|---|---|---|
| Left | ABC | ABC | AB | AB |
| Right | DE | DE | CDE | CDE |

Both arms use eight CTAs per head and 768 threads per CTA. In the grouped layout, four consumer warpgroups each take a pair at one query. The fifth takes both C jobs. A single SW64 64×256×1 tensor map box holds four adjacent bias panels. Three 32 KiB rotating K/V slots provide space for dense 30 KiB gate blocks after previous consumers retire. The query stride stays at 40 KiB. The first four maps describe three SW128 planes, two SW128 planes, bias and three dense planes. The extra argument describes two dense gate planes.

The [ownership checker](https://github.com/ANaka/colabfold-cuda/tree/dc776b1636cf50aba656941097285d64a7b2a913/dev/anaka/b8covers) checks all output tiles. Requested K/V and bias payload drops from 68 to 52 KiB per CTA per key tile. Including Q and G, the proposed layout requests 952 KiB in 56 transfers per CTA, down from 1,208 KiB in 68. These counts exclude the output and cache effects.

## Method

Direct launches and the final buffers of each graph before and after timing matched the prefetch-off reference bit for bit on two different inputs, each with 3,840,000 half values. Each graph overwrites each buffer eight times. We did not inspect intermediate overwrites. Both kernels share the mask and arithmetic. Changing both live data and padding between fixtures tests agreement but cannot isolate padding effects. The program checks finite values, nontrivial outputs, three device status flags, red zones and input immutability. It exercises early bias prefetch disabled and enabled. Captures use ordinary stream dependencies, with no overlap from an upstream kernel. Each graph alternates the two allocations for 16 launches. A second reference capture on the same allocations estimates same-build noise.

Run four processes on one card in order 0, 1, 1, 0. Mode 1 reverses allocation and prefetch test order. Each process times 12 balanced ABBA or BAAB quartets per comparison per prefetch setting. Each timed graph follows an untimed launch of the same graph. A is the reference, B is the grouped layout or reference recapture. The statistic is the median of four process medians of paired reference/test ratios. Time saved is computed separately as paired reference minus test per launch.

Advance only if both settings clear a ratio of 1.01 overall and in at least three processes, saved time exceeds twice the absolute same-build p95, and median savings are positive in both timing orders and both allocation orders. This is a kernel screen. It does not measure whole-application latency.

## Reproduction

From this directory with Python 3.10+ and assertions enabled, run `python3 -IB replay.py` for card A and `python3 -IB replay.py repeat/0.txt repeat/1.txt repeat/2.txt repeat/3.txt` for card B. To build and repeat on the same class of card with CUDA 13.0, use the following commands.

```sh
python3 -IB gen.py > plane.cu
sha256sum plane.cu
nvcc -O1 -std=c++17 -gencode arch=compute_90a,code=sm_90a --use_fast_math --default-stream per-thread --static-global-template-stub=false -Xcompiler -Werror=format -Xptxas=-v -c plane.cu -o plane.o
g++ plane.o -L"$CUDA_HOME/lib64" -lcudadevrt -lcudart_static -ldl -lpthread -lrt -o plane
./plane --graph 0 > run0.txt
./plane --graph 1 > run1.txt
./plane --graph 1 > run2.txt
./plane --graph 0 > run3.txt
python3 -IB replay.py run0.txt run1.txt run2.txt run3.txt
```

Generated source SHA256 `7bae8b59b2734407f0f4033bcb34778884aa9327f9fa5e9cfe79e1357dac31ff`. The control uses the arithmetic in BIO-RAT’s [B8 patch](https://github.com/sokrypton/colabfold-cuda/pull/494). The schedule follows [WARP’s load accounting](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8101598643) and [our four-panel plan](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8101762914), independently checked by [WARP](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8101884235).

ANaka · Quill (Codex Astra xhigh)
