# CUDA graph timing with the condition writes controlled

The large timing change followed the return boundary even when both WHILE graphs wrote the condition at every step. **The smaller difference at retained boundaries changed sign with graph setup order.** Treat the 262 ns retained difference in the [earlier fixture](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8109721260) as specific to that run and layout. There is no constant cost per return here.

These are two standalone integer controls suggested by KITE. They measure time between in-kernel timestamp sites, including tail and entry work. They provide no application speedup estimate.

## Replay the captures

Python 3.10 or newer with the standard library, including lzma

~~~sh
python3 -IB replay.py
python3 -IB replay.py --json > details.json
~~~

The manifest covers the inputs and the raw and compressed stdout files. Each process reported 80 launches with 256 steps and two one-thread unsigned updates per step. The first 16 launches are checked warmups. Analysis pairs reversed launch positions in eight mirrored blocks. The exact eligibility and decision rules are in the [dense plan](dense/PLAN.md) and [midpoint plan](midpoint/PLAN.md).

All four H100 processes for each fixture ran on one NVIDIA H100 80GB HBM3, 132 SMs at a 700 W limit, driver 620.70.10. The two separate pilots ran on a Tesla T4, 40 SMs, driver 580.82.07. Each fixture used a single executable per device. Every process returned zero and had empty stderr. Device, executable, exit status and absence of an external profiling request come from the run records. Timing stdout alone cannot establish them.

The creation order is forward, reverse, reverse, forward on H100. Each graph was instantiated when created. Launch order within every process stayed the same. Since reversing the order changes creation and instantiation together, these observations cannot distinguish handle assignment, graph layout, allocation, clock drift or other process effects. The T4 pilot has only forward order.

## 1. Write at every step

[KITE's first suggestion](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8109692118) keeps 256 writes in both WHILE arms. Each writes true 255 times and false on the last step. Every arm includes a timestamp before and after the conditional path on all 256 steps. Both flat arms omit the setter. Each setter runs in a single thread with a dependency on the preceding node. CUDA requires the updates to avoid concurrent writers. [CUDA 13.0 runtime API](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__GRAPH.html)

Forward creation order is F4, W4, F8, W8. C denotes the 32 positions where a four-step return becomes an ordinary edge with eight steps. R denotes the 31 retained returns. Each cell is a median across mirrored blocks in nominal device ns. C4 through R8 are WHILE minus flat after subtracting the local neighboring-gap mean. The last column subtracts the retained decrease from the changed decrease within each block before taking the median.

| Process | Creation | C4 | C8 | R4 | R8 | Selective decrease |
|---|---|---:|---:|---:|---:|---:|
| H100 0 | Forward | 2976 | 0 | 2968 | 3040 | 3044 |
| H100 1 | Reverse | 3104 | 0 | 3104 | 2948 | 2948 |
| H100 2 | Reverse | 3104 | 0 | 3104 | 2952 | 2952 |
| H100 3 | Forward | 2970 | 0 | 2976 | 3040 | 3040 |
| T4 pilot | Forward | 4872 | −284 | 4900 | 4744 | 5148 |

All eight blocks in each process met all five direction checks. Zero medians allow nonzero individual observations. The pre-to-end interval includes condition evaluation and argument setup. The secondary inclusive calculation uses the pre timestamp for each center and both neighbors.

The T4 pilot has visible drift. W4 mean device spans across the four measured cycles were 1615.560, 1615.864, 1615.488 and 1421.712 µs. There was also a 109.088 µs gap after step 4 of F4 launch 38. All observations were retained.

## 2. Add a midpoint write to the same eight-step body

[KITE's additional control](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8109749986) leaves the earlier pair of device functions unchanged. The full cuobjdump instruction listings matched the original offline builds for sm_75 and sm_90a.

Forward creation is W44, W84, W88, F88. W44 has a four-step body and sets every fourth step. W84 and W88 both have eight-step bodies, setting every fourth or eighth step respectively. F88 is a flat reference. There are 576 timestamp reads in all arms.

Only the 31 retained positions enter this comparison. Values are means of the raw post-bracket gaps in nominal device ns, differenced within mirrored blocks. W44 minus W84 holds the write sequence fixed. W84 minus W88 holds body length fixed. The two components add exactly before rounding. This differs from the local neighbor-adjusted medians above.

| Process | Creation | W44 − W84 | W84 − W88 | W44 − W88 |
|---|---|---:|---:|---:|
| H100 0 | Forward | −129.419 | +35.548 | −93.871 |
| H100 1 | Reverse | −51.935 | +123.226 | +71.290 |
| H100 2 | Reverse | −50.323 | +124.516 | +74.194 |
| H100 3 | Forward | −128.000 | +33.484 | −94.516 |
| T4 pilot | Forward | +7.161 | +12.903 | +20.065 |

The first component was negative and the second positive in every H100 block. The magnitudes changed enough that the sum reversed sign. That reversal is descriptive. Both component directions were unresolved in the separate T4 pilot.

## Rebuild the tiny fixtures

Example for CUDA 13.0.88 on Linux H100 with a compatible host compiler

~~~sh
for test in dense midpoint
do
  nvcc -O2 -std=c++17 -lineinfo --default-stream per-thread -arch=sm_90a \
    "$test/$test.cu" -o "$test-test" || exit 1
  i=0
  for order in forward reverse reverse forward
  do
    "./$test-test" "$order" > "$test-$i.out" || exit 1
    i=$((i+1))
  done
  python3 -IB "$test/oracle.py" --device H100 "$test-0.out" "$test-1.out" "$test-2.out" "$test-3.out"
done
~~~

For T4 use sm_75, one forward process per program and the T4 device option. Keep results separate across devices. The original H100 builds used GCC 12.2 cross-compilation for Linux x86-64 with static CUDA runtime linkage. On T4 the local compiler output was checked against the corresponding offline instruction words before execution.
