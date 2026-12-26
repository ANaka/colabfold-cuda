# Does disabling tracing between calls change the labels?

On this H100, **the same positions carried the same incorrect labels with and without tracing toggles**. This extension of the [continuous tracing fixture](../README.md) uses a separate executable with matched synchronization, graph lifetimes and flushes in both arms. We checked the sequence against an independent device log. No model or external data is required.

## Results from one card

NVIDIA H100 80GB HBM3, 700 W, driver 620.70.10, CUDA 13.0.88, CUPTI 130001. Each process runs six rounds of 37,224 launches. We ran a 12-process sequence and its reverse. Each cell has two processes per arm unless noted. The table gives mismatched identities **per process**, split by round. Each accepted process in a row gave the same sequence.

| Linear filler | Lifetime | Steady runs | Window runs | R1 | R2 | R3 | R4 | R5 | R6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one | immediate | 2 | 2 | 0 | 0 | 2235 | 2235 | 37224 | 37224 |
| zero | after | 2 | 2 | 0 | 0 | 0 | 0 | 34846 | 36122 |
| one | all | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| one | after | 2 | 2 | 0 | 0 | 2235 | 2235 | 37224 | 37224 |
| two | after | 2 | 2 | 0 | 0 | 2035 | 2035 | 36296 | 36296 |
| one | hold | 2 | 2 | 0 | 0 | 25709 | 16967 | 34285 | 35200 |

All 24 device logs matched exactly. There were zero reported drops. We rejected **all of process 04** (one, all, steady). Two activities each ended beyond the host marker in rounds 5 and 6. The latest ends exceeded it by 2,148 and 2,972 ns. We retained no rounds from this process. No timestamps or records were corrected.

The [23 valid processes](observed.tsv) contain 5,136,912 positions. Each of 1,670,508 mismatches carried a block width exclusive to a previous round and a complete non-time payload observed in place earlier in the same process. Totals for the two arms have different denominators because of the rejection. All 22 admissible cross-arm pairings within a cell agreed position by position, including all exported fields other than timestamps. Pairings reuse processes. Two individual 32 ns adjacent overlaps had strictly ordered starts and ends and crossed no round boundary.

## Design

The primary cell uses one filler and the `after` lifetime. Each of its four processes showed 78,918 mismatches. In the last two rounds **every block width was incompatible with its round**, independently of sorting within the round.

Both arms register callbacks once. Before each invocation, both flush and check drops. The steady arm enables concurrent-kernel activity once and disables after the sixth invocation. The window arm enables at each start and disables after each final flush. The W line reports cumulative successful enables and disables. Each round has its own host begin/end timestamps around the conditional H and L graphs. The filler graph runs before the begin marker and gets a separate flush and device-log check.

* `immediate` destroys the original graphs on instantiation and releases both executables after synchronization before the final flush.
* `after` keeps the L executable through the flush and any activity disable. The H executable is released before the flush.
* `hold` keeps L through the next filler drain, or through the final round's flush.
* `all` retains both original graphs and both executables from each round until the end.

The window arm tests the disable/enable sequence of interest for repeated profiling. It adds an explicit filler drain and checks one invocation per window. Other differences from applications include the Kernel10 activity layout, synthetic nodes, lack of retries and no unrelated kernels between rounds. This test does not identify a root cause or establish an effect in any particular application.

## Reproduce

Run from this directory on a suitable Hopper system. The checker tests run on CPU. Use an empty directory per GPU process. The shell stops on any rejected case so its raw data can be examined.

```bash
set -eu
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
CUPTI=${CUPTI:-"$CUDA_HOME/extras/CUPTI"}
export LD_LIBRARY_PATH="$CUPTI/lib64:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
python3 -B test_check.py
nvcc -O2 -std=c++17 -arch=sm_90a --default-stream per-thread \
  -I"$CUPTI/include" -L"$CUPTI/lib64" graph.cu -lcupti -o graph
exe="$PWD/graph"
root=$(mktemp -d)
echo "$root"
python3 -B matrix.py > "$root/order"
while read -r i fill life mode; do
  dir="$root/$i-$fill-$life-$mode"
  mkdir "$dir"
  (cd "$dir" && "$exe" "$fill" "$life" "$mode" >manifest 2>stderr)
done < "$root/order"
while read -r i fill life mode; do
  python3 -B check.py "$root/$i-$fill-$life-$mode" >"$root/$i.tsv"
done < "$root/order"
```

When given one directory, the checker numbers it 0. The `case` column in `observed.tsv` uses the original zero-based process number from `matrix.py`, including the gap at 04.
