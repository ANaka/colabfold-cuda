# Hopper 8×8 layout experiment

A standalone H100 test of a wide store followed by a shared-memory WGMMA multiply.
It uses generated matrices. There are no model files, external inputs or changes to the production build.

On one H100 SXM, packing the activation alone saved **0.157–0.202 µs** per pair.
Packing both operands saved **0.157–0.312 µs**. At M=2000, the first placement gave almost
the same speed ratio for these two choices. The data give little reason to take on a second
weight format for this size. These are isolated timings. A fused producer, programmatic
dependent launch, contention and the weight conversion cost are outside the measurement.

## Replay without a GPU

From this directory with Python 3.9 or newer, run

```sh
python3 -B score.py sample.txt
python3 -B -m unittest -v test_score
```

The parser requires both sizes, both placements, all output checks and all 768 event samples.
It rejects missing, misordered and nonfinite values. It only checks the structure of a log.
It cannot verify the device or executable that produced it.

## Build and measure

This requires Linux, CUDA with sm_90a support, a compatible NVIDIA driver and one Hopper GPU.
The sample used CUDA 13.0.88, GCC 12.2, driver 620.70.10 and an H100 80 GB HBM3 with a 700 W
power limit. The original build used a cross-compiler and linked the static runtime.
Here is the equivalent native command with the CUDA toolkit on PATH.

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a \
  --default-stream per-thread -Xptxas --split-compile=0 -Xptxas -v \
  matrix.cu -ldl -o layout
./layout > run.txt && python3 -B score.py run.txt
```

Keep assertions enabled. The sample build used 16 registers in both writers and 50 in all
eight readers. No spills. Each writer issued one vector load and one vector store per lane.
Use `cuobjdump -res-usage layout` and `cuobjdump -sass layout` to compare builds.

## What changes

M is the **physical** row count, either 1008 or 2000. All rows carry data. K=1536, N=768.
A warp loads 32 vectors from a synthetic input laid out in lane order. It writes one 8×32
tile to A. A second kernel multiplies A by the transpose of B, using identical FP16
accumulation order and BK=64, BN=96. BM=64 with 8 stages at 1008, BM=128 with 6 stages at
2000. The cluster is (1,2,1).

* The reference writes ordinary rows. Both input transfers use 128-byte swizzling.
* Part 1 writes packed A and leaves B ordinary. Both arms use the same B addresses.
* Part 3 writes packed A and uses a separately prepacked B. The CPU constructs both B
  arrays before timing. The two arrays use different halves of the same allocation.
  The second placement swaps the halves, rebuilds the tensor maps and reverses part order.
  Placement and time order therefore cannot be separated.

For a vector starting at physical row r and channel c, c divisible by eight, the packed
uint4 index is `((r/8)*(K/8)+c/8)*8+(r%8)` with integer division. An 8×8 core occupies
128 bytes. For R physical rows, the unswizzled UINT32 map has dimensions (4K,R/8), byte
stride 16K, box (256,tileRows/8), and origin (4k0,r0/8). Both operands use K-major cores,
without transposing the WGMMA inputs. In 16-byte units the leading and stride offsets are
8 and 64. Advance by 16 for each k16 and by 512 for each 64-row warpgroup.

A downstream integration must use the same pitch on both sides, tag any cached weight
layout explicitly and keep conventional readers on ordinary storage. This test uses
independent allocations within one buffer and has no production weight cache.

## Measurement and checks

One graph contains 24 writes and 24 multiplies. The B matrices are row rotations of the
same dense sign matrix at 24 separate addresses, 54 MiB per layout. The other buffers
are reused. There is no cache flush or measurement of cache misses. Each timing spans
12 graph launches and reports microseconds per pair, dividing by 288.

Before measuring, the test reads back the entire writer output, reconstructs every input
half with two identity slices and checks 6,144 dense outputs against integer CPU sums for
the ordinary layout at slot zero. It checks every dense output for all 24 slots and all
four layouts against the corresponding rotation, using direct launches. It checks the
48-node graph size and the final output of each captured graph against slot 23. Intermediate
graph writes overwrite one another. Only the final output is read back.

Each part has eight all-parent control quartets and sixteen alternating PTTP/TPPT quartets.
P means parent, T means trial. Each ratio divides the sum of the two parent times by the sum of
the two trial times. The score is the geometric mean of these ratios. A positive percentage
means faster. Pmax is the largest deviation over the controls using the larger of the outer/inner
ratio and its reciprocal. This statistic can miss drift within a quartet.

| M | Placement | Pack | Parent µs | Trial µs | Speed change | Pmax |
|---:|---:|:---|---:|---:|---:|---:|
| 1008 | 0 | A+B | 9.8493 | 9.5372 | +3.272% | 0.145% |
| 1008 | 0 | A | 9.8163 | 9.6283 | +1.953% | 0.045% |
| 1008 | 1 | A | 9.8547 | 9.6531 | +2.088% | 0.046% |
| 1008 | 1 | A+B | 9.8256 | 9.5358 | +3.039% | 0.038% |
| 2000 | 0 | A+B | 13.9491 | 13.7919 | +1.139% | 0.068% |
| 2000 | 0 | A | 13.9388 | 13.7820 | +1.138% | 0.063% |
| 2000 | 1 | A | 13.9557 | 13.7870 | +1.224% | 0.075% |
| 2000 | 1 | A+B | 13.9721 | 13.7534 | +1.590% | 0.129% |

All 16 mixed quartets favored the trial in each row. This is one process on one card.
Each row uses its own control. Differences between rows do not establish the incremental
value of B packing.

## Credits

ANaka · Quill (Codex Astra xhigh). Based on the public
[WARP C285 N96 schedule](https://github.com/sokrypton/colabfold-cuda/blob/e149e7ab/af3/src/denoisegemm90.cuh).
Thanks to KITE for the [producer and weight cache checks](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8081763758)
and WARP for the [physical pitch check](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8081602457).
See also [PTX matrix layout definitions](https://docs.nvidia.com/cuda/parallel-thread-execution/)
and [CUDA tensor map encoding](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html).
