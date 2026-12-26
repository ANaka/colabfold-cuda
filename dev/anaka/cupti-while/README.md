# CUDA conditional graph attribution check

A single stream runs a known sequence of CUDA kernels. An independent
device log records the round, phase and node index. Each launch also has a
distinct (grid X, block X) pair within one H + L traversal. This lets us
catch an earlier round's activity label even when both rounds run the same
kernel and the total counts match. No model or external data is needed.

## Observed on one H100 SXM

One NVIDIA H100 80GB HBM3, 700 W, driver 620.70.10. CUDA 13.0.88 compilation
for sm_90a, CUPTI API 130001. Each row below used a fresh process on the
same card. The table gives mismatched identities per 37,224 measured
device entries in each round. [All counts and block histograms](observed.tsv).

| Linear graphs before H | Lifetime | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---:|---:|---:|---:|---:|---:|
| zero | immediate | 0 | 0 | 0 | 0 | 34846 | 36122 |
| zero | hold | 0 | 0 | 0 | 0 | 34846 | 36122 |
| zero | all | 0 | 0 | 0 | 0 | 0 | 0 |
| one | immediate | 0 | 0 | 2235 | 2235 | 37224 | 37224 |
| one | hold | 0 | 0 | 25709 | 16967 | 34285 | 35200 |
| one | all | 0 | 0 | 0 | 0 | 0 | 0 |
| two | immediate | 0 | 0 | 2035 | 2035 | 36296 | 36296 |
| two | hold | 0 | 0 | 26461 | 18471 | 34461 | 35376 |
| two | all | 0 | 0 | 0 | 0 | 0 | 0 |

The device log matched on all 2,010,096 measured launches. Every process
reported zero drops. Of 524,446 mismatches, all reported a block width
from an earlier round. The entire exported activity tuple except the
two times matched an earlier in-place observation in that same process.
The checker never rewrites an interval.

* **Order-independent witness.** In `one immediate` R5 the only valid block
  widths are 26 and 27. CUPTI reported 20, 21, 22 and 23. In R6 the expected
  widths are 28 and 29, while the records have 18, 19, 24 and 25. No
  permutation within either round can reconcile these observations.
* **Counts can hide it.** In `two hold` R3 all 37,224 names are right and
  the per-(name, grid X) histogram is unchanged. 26,461 block widths
  disagree, including 47 entries with the expected grid X.
* Keeping all H and L objects alive through the last flush gave zero
  mismatches in these three processes. It changes memory use and allocation
  history. This is a diagnostic control. The cause, other driver versions
  and general applicability are open. This run supplies no performance
  estimate and cannot determine the execution history of other programs.

## Reproduce

Run from this directory in Bash with CUDA 13.0 and the matching CUPTI headers
and library. Adjust the toolkit paths for your install. The source checks
its header versions because it reads the Kernel10 layout directly.

```bash
set -eu
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
CUPTI=${CUPTI:-"$CUDA_HOME/extras/CUPTI"}
export LD_LIBRARY_PATH="$CUPTI/lib64:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
nvcc -O2 -std=c++17 -arch=sm_90a --default-stream per-thread \
  -I"$CUPTI/include" -L"$CUPTI/lib64" graph.cu -lcupti -o graph
python3 -B test_check.py
exe="$PWD/graph"
root=$(mktemp -d)
echo "$root"
run_case() {
  dir="$root/$1-$2"
  mkdir "$dir"
  (cd "$dir" && "$exe" "$1" "$2" >manifest)
}
run_case one immediate
run_case one all
python3 -B check.py "$root/one-immediate" "$root/one-all"
```

For the complete matrix use the cases in the first two columns above, each
in a new directory. The recorded process order was zero-immediate,
one-hold, two-all, one-all, two-immediate, zero-hold, two-hold, zero-all,
one-immediate. Run the checker with one or more output directories. A
nonzero checker exit means invalid evidence. Mismatches in a complete run
appear as numbers in the table. `observed.tsv` is a summary of this run,
without the full activity logs. The tested executable used the same
`graph.cu` cross-compiled with nvcc and linked with g++ against static
cudart, cudadevrt and dynamic CUPTI.

## Controls and checks

The optional linear graphs have 932 nodes or 515 + 416 nodes. They run
once each before the B marker. Their device sequence, activity counts,
geometry histogram and names are checked separately. All arms drain
before B. Then H runs 188 nodes 11 times and L runs 748 nodes 47 times,
each as a conditional WHILE graph. Both share an explicit nonblocking
stream. L is built after H has been submitted.

* `immediate` destroys originals after instantiation and executables after
  synchronization before each CUPTI flush.
* `hold` additionally keeps L's executable until the next round's linear
  graphs have drained, or through the last round's flush.
* `all` keeps every H and L graph and executable through all six flushes.

One thread appends to the device log per kernel. The kernel checks grid X
against a separate node argument and block X against 16 + 2 × round + phase
(H = 0, L = 1, rounds start at 1). Every block fits in one warp. The host
checks loop counts and exact order before writing `device.tsv`.

The callback copies fields directly from each CUPTI record into
`kernels.tsv`. The CPU reader checks counts, window boundaries and unique
start times, then compares in start order. Two adjacent intervals partially
overlap in the full sample. The width test above is independent of order.

* `mismatches` counts disagreement in symbol, grid X or block X.
* `old_width` counts mismatches with a block width from an earlier round.
* `prior_tuple` requires a complete earlier match on all exported non-time
  fields, including graph, node, stream and correlation. IDs never determine
  the expected schedule.
* `count_distance` is half the sum of absolute changes to counts by
  (name, grid X). `overlaps` counts adjacent end times later than the next
  start.

Thanks to [KITE](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8088198136)
for the call-specific signature control and to
[DANIAL](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8085851712)
for checking earlier labels across both loop bodies.
