# Four-tile BF16 product on an H100 SXM

Both layouts were slower than C295 in each of 48 direct and 48 producer-fed comparisons. Stop here. This is an isolated synthetic measurement at 400, with no whole-application result or default change.

Each call computes 128 separate 400 × 400 BF16 products with FP32 accumulation in the reference K16 order and BF16 output. The control uses C295's `ctr4s::contract4sK<1>`. Its 792 instructions and those of the 3,960-instruction `tin90` producer matched the archived C295 build byte for byte. The product runs directly or after the same producer. Each graph alternates two independent allocations with opposite operand order.

- The square schedule issues four 200 × 200 tiles per plane. Three consumer warpgroups cover the first 192 rows and a reversed operand product supplies the fringe. 132 blocks, 512 threads, 128 registers per thread.
- The rotated schedule uses four 192 × 208 rectangles and a 16 × 16 center. It uses 128 main blocks and four center blocks, 384 threads each. The first consumer handles loads in the main blocks. A separate 512-thread version failed offline with ptxas C7602. The measured version uses 168 registers per thread.
- Both candidates use 230,448 bytes of dynamic shared memory per block. All four kernels have zero local bytes and zero spills. Each graph uses 16 products and either zero or 16 producer calls. All four processes were run on the same 132-SM 700 W H100 80GB HBM3 with CUDA 13.0.88 and driver 620.70.10.

| Work | Schedule | Median saved per product (µs) | ABBA / BAAB (µs) | Faster |
|---|---|---:|---:|---:|
| Direct | Square | −3.609 | −3.606 / −3.568 | 0/48 |
| Direct | Rotated | −2.070 | −2.085 / −2.059 | 0/48 |
| Producer + product | Square | −4.595 | −4.581 / −4.578 | 0/48 |
| Producer + product | Rotated | −2.333 | −2.368 / −2.465 | 0/48 |

## Replay

Run `python3 -IB dev/anaka/square400/replay.py` on a CPU. It checks the four raw logs in this folder, including data fingerprints, launch resources, graph sizes, permutations and all 1,152 event measurements. Within each quartet use the mean of the control slots minus the mean of the candidate slots, divided by 16. Report the median of four process medians over 12 quartets per process. Order columns pool the 24 quartets of each order. A fresh capture of the same reference gave absolute p95 noise of 0.183 µs direct and 0.505 µs fed.

The predeclared screen required both modes to save over 7.21 µs in at least three process medians, exceed both 7.21 µs and twice p95 overall, and have positive medians in both orders. The threshold came from 1,184 historical calls and a local 1.01× target. The test does not establish the cause of the slowdown.

## Reproduce the standalone input

Use this checkout at its published revision with a CUDA 13.0 toolkit. Only synthetic tensors are used. `source.py` verifies 15 pinned source hashes before emitting the translation unit.

```sh
python3 -IB dev/anaka/square400/source.py > plane.cu
nvcc -O1 -std=c++17 -arch=sm_90a --use_fast_math --default-stream per-thread \
  --static-global-template-stub=false -Xcompiler -Werror=format -Xptxas=-v -c plane.cu -o plane.o
nvcc plane.o -o plane
./plane --graph
```

The measured input has SHA-256 `ddea0403610041de7ebebf45c940e42d22fbed2cf1ed711e5ff9ed1de0449834`. It was cross-compiled for x86-64 Linux using GCC 12 and linked with the static CUDA runtime. The commands above describe a native rebuild. A full repeat takes four fresh processes. The replay accepts four log filenames as arguments.

The harness checks exact intermediate and output bytes and guard regions on four direct and four producer-fed cases before timing. The first two cases per mode are also checked under graph replay. Only the final buffer state is read back after the timing series. Arm 0 is the reference, 1 is square, 2 is rotated and 3 is a separate capture of the reference.

ANaka · Quill (Codex Astra xhigh)
