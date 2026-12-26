# Hopper 16 KiB tensor-copy measurements

Joining two 8 KiB planes into one rank-four tensor copy saved too little in this standalone test to justify changing three application kernels. All four processes missed the predeclared threshold at both sizes. A lower command count alone gives little guidance about elapsed time.

| Size | Median saving at 132 blocks | Needed for 1.01× | Median saving at 396 blocks |
|---:|---:|---:|---:|
| 200 | 0.2235 µs | 5.5860 µs | 0.4585 µs |
| 400 | 1.3180 µs | 14.3832 µs | 3.3385 µs |

Run `python3 -B check.py` in this directory to recompute the table from [2,016 event intervals](samples.tsv). Each line records the elapsed milliseconds of one 16-launch graph. We used one NVIDIA H100 80GB HBM3 at a 700 W limit, 132 SMs, driver 620.70.10 and CUDA 13.0.88 targeting sm_90a at -O3. The binary used the static CUDA runtime. All four fresh processes passed the full checks on 18 cases and completed 28 timed suites each.

For each copy role, pair the control with the joined copy within each permutation, then take the median difference over six orders. Add those medians once per role in the table below and take the median of the four process totals. Positive values favor the joined copy. The screening rule required at least three processes above the target at each size with 132 blocks and positive medians at 396. Some components changed sign between grids. The savings are sums of isolated times. They cannot establish performance inside kernels that overlap copies and arithmetic.

The layouts follow the 16-bit short routes at [C287](https://github.com/sokrypton/colabfold-cuda/commit/e80757f608b461d926efbaad191ba52d9a378205) for GT3 (`goutTrans3F16K`), GG (`goutgGin90K`) and TT (`toutGin90K`). Their instruction digests also match the corresponding builds at C288. No application code changed. [Experiment discussion](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8089482853).

## Running

Only `transfer.cu` and `layout.hpp` are needed for CUDA. Use CUDA 13 on Linux targeting Hopper. Driver entry points are resolved by the CUDA runtime. Device 0 must be an SM90 Hopper. Output reports the device and SM count.

```sh
c++ -O1 -std=c++17 -Wall -Wextra -Werror host.cpp -o hostcheck
./hostcheck
python3 -IB price.py --self-test
nvcc -O3 -std=c++17 -arch=sm_90a transfer.cu -o transfer
./transfer
```

For timings, use `--graph` to reduce gaps between host submissions. The eager option `--time` runs the same tests with individual launches. Either option includes the full verification phase. Execute with an external time limit and keep stderr and exit status. A missing final PASS, stderr errors, timeout or nonzero exit invalidates the run.

```sh
./transfer --graph > time.log 2> time.err && test ! -s time.err && python3 -IB price.py time.log
```

The last stdout lines for verification and for timing respectively are

```text
PASS transfer cases=18 suites=0 samples=0
PASS transfer cases=18 suites=28 samples=504
```

The CPU test in `host.cpp` exercised the descriptor fields and the same command generator as the CUDA implementation. It covered every global 128 B line in each geometry, the independent within-line and SW128 byte permutation, the logical tile cover and the out-of-range lanes. Five changes to strides, extents, box size and tile origin had to fail. The separate synthetic test of the timing reader covers 504 artificial samples in each submission mode and twelve corruptions. These tests cannot establish that the CUDA driver accepts the maps, that generated instructions behave correctly, or that timing improves.

## Cases and controls

Each tile has 64 positions of 128 halfwords. Its shared image consists of two 8192-byte planes. Each plane has 64 rows of 128 bytes with an SW128 vector permutation. A body tile covers 64 columns at one row. A tail tile covers 16 columns at four rows, so the last eight columns per tail row at 200 are out of bounds. At 400 the full tail is valid. Global addresses are natural or exchange logical row and column. The 512-wide cases move three quarters in order through one shared buffer. The fourth quarter stays untouched.

| Case | Raw descriptor type | Direction timed | Intended split |
|---|---|---|---|
| direct128 | BF16 | load and store | R or G |
| swap128 | BF16 | load and store | R |
| flat128 | FP16 with rank-three flattened body control | load | G |
| direct512 | FP16 | store | R |
| swap512 | FP16 | store | R |

For every case and size, including two diagnostic reverse loads on the 512-wide layouts, all applicable directions are verified before the first event. The flattened control is only a load. Field names describe indexing and data width, with no arithmetic on values.

* **R** uses two 8 KiB copies on a body tile and eight 2 KiB copies on an edge.
* **G** leaves the body alone and groups the four edge rows in one command per plane. Exchanging the two outer pitches on a swapped edge preserves the physical row order. Both R and G use rank three.
* **J** uses one 16 KiB rank-four command per 128-wide slab on every tile. With C halfwords per position, the dimensions are (64,n,n,C/64), the byte strides are (2C,2Cn,128) or (2Cn,2C,128), and the box is (64,64,1,2) or (64,16,4,2). Its origin is (0,column,row,2×quarter). The first coordinate spans exactly 128 bytes. The final coordinate indexes two successive half-channel planes in shared memory.

All maps use 128 B L2 promotion, 128 B swizzle and default OOB behavior. The same guarded allocation and logical dimensions serve all modes. There are no explicit per-instruction cache hints. Every device descriptor must encode and all 18 preflights must succeed. There is no silent substitution of another topology.

## What is checked

* The two tag passes encode the low and high parts of every physical element index separately. They are finite 16-bit patterns and together are injective over the largest 400×400×512 array. Source verification checks all global words. Each load starts with poisoned shared bytes and must deliver all 8192 expected words including OOB zero fill. The CUDA reference derives the expected index directly from a shared word, independently of the descriptor and issuance logic.
* Store verification derives the source payload from the same physical index. Out-of-range lanes hold nonzero poison and their writes must be discarded. Global verification covers every word, including the protected fourth quarter. Edge-only reruns leave the body sentinel in place so a spurious wrapped write cannot be hidden by a later valid body write.
* Logical red zones are 4 MiB per side in global storage and 1 KiB per side in shared storage. These are readable sentinel arrays. They detect clobbers in the checked range and are not hardware protection. No timed launch occurs with a reported encoding or verification failure. The program initializes its maximum roughly 165 MiB working allocation once and addresses the logical guard for each shape.
* One issuer per CTA expects exactly 16384 bytes per load, waits for completion and alternates the barrier parity. A store commits once per slab and waits for shared reads to finish before reuse. At exit it waits for global completion as well. The timed load path writes one witness per slab and fences before asynchronous reuse. The timed store path writes one marker per plane in a per-CTA shared image, then issues an async proxy fence. Each marker identifies the tile, projection quarter and plane. Both marked words are in bounds even for the narrowest edge. These two writes and the fence cost time in all three modes. The exact timed variants receive their own untimed verification on both grid sizes, using both tags for loads and checking every global store word. Loads return to low-tag inputs for the measured batches. Each timed batch is followed by checks of the global array, guards and load witnesses. A witness alone cannot detect every possible timed fault. Timed stores still repeat most words across tiles within a block and can miss a partial swap that leaves both marker words intact. Use the full tagged preflight to establish copy equivalence.

## Interpreting measurements

Each sample is a CUDA-event interval around 16 launches in one stream. No setup, host copies or audits are in the measured interval.

* `--graph` creates one private nonblocking stream. For each size, case, direction and grid it captures three executables on that stream, each with 16 identical ordered kernel nodes for one mode. The harness checks the count and node types, instantiates and uploads each graph, then preflights it. Every load graph is checked twice with both high and low source tags. The load executable always points to the same data allocation and reads whatever tags were set there. All three executables must pass before timing that suite. The same three handles are reused for all six permutations. For each sample, default-stream setup completes before two warm graph replays (32 copies), then a single replay (16 copies) runs between the events. Stop-event synchronization precedes the default-stream audit. The per-suite graph handles are destroyed after the last batch.
* `--time` uses two warm eager launches and 16 timed eager launches on the default stream. Eager and graph timings are separate experiments. The two warmups differ in total traffic, so their difference does not isolate launch latency.
* The reader recognizes `graph=16` between `reps=16` and `gpu=` on the graph header, then requires one `GRAPH n=200 case=direct128 dir=load grid=132 modes=3 nodes=16 preflight=3 PASS` record with the corresponding identifiers immediately before each 18-sample block. The eager log has neither field. Both modes retain the same S, TIME, DELTA and PASS formats. The sample field `ms` spans all 16 launches in a batch.

The two grids have one and three CTAs per reported SM in aggregate, with 128 threads per CTA. This changes offered concurrency. Hardware placement is unconstrained. Each CTA traverses tile IDs at a grid stride. Each three-arm row sees each mode once. Six permutations put each mode twice at each position and each directed non-self transition twice inside a row. Summaries give the observed min, median and max elapsed microseconds per launch, requested GB/s and within-row elapsed differences and speed ratios. Positive deltas mean J saves time. These are observed ranges from one session. There is no independent duplicate-control run, power-state normalization or statistical confidence interval.

Per **one** 128-wide role per launch, R/G/J issue 1600/1300/650 commands at 200 and 5600/5000/2500 at 400. A 512-wide case counts three roles. Requested traffic per role is 10,649,600 or 40,960,000 bytes in every mode, including 409,600 padded bytes only at 200. The count represents issued tensor instructions. It says nothing about internal TMA decomposition, physical transactions or DRAM traffic.

`price.py` sums paired differences for the following full-grid copies. Each 512-wide item already includes all three projections.

| Group | Baseline roles | Commands at 200 | Commands at 400 |
|---|---|---:|---:|
| GT3 | R swap128 both directions, G flat128 load | 4500 → 1950 | 16200 → 7500 |
| GG | G direct128 both directions, G flat128 load, R swap512 store | 8700 → 3900 | 31800 → 15000 |
| TT | R direct128 both directions, R direct512 store | 8000 → 3250 | 28000 → 12500 |

The reader reports sums of the per-role minimum, median and maximum paired savings. The flat-load term appears twice because two groups use that role. These sums are an optimistic screening calculation assuming fully additive, exposed transport. There is no rigorous whole-call bound from a copy-only test. At approximate plain times of 334 and 860 ms, 592 occurrences require 5.59 and 14.38 µs per triplet to buy 1.01× locally. If only these two sizes contribute equally to a seven-size geometric mean, each must save a fraction 1 − 1.01⁻³·⁵. The reader prints both thresholds.
