#!/bin/bash
# Dev-only: DRAM / L2 bytes, instructions and tensor-pipe use of chosen kernels AS THEY RUN IN THE FOLD - caches warm
# (ncu's default flushes them before every kernel: a 2-3x overstatement of DRAM traffic for the trunk's kernels) and
# clocks not locked to base. Needs root for the counters (sudo -n works on this box).
#   dev/opus/ncuwarm.sh '<kernel regex>' <skip> <count> <cmd...>
#   dev/opus/ncuwarm.sh '^(tin90K|flash90K|f16CtK)' 1500 30 ./cf-af3-dev --accept-model-terms=alphafold3 --no-fp8 ...
re=$1; skip=$2; cnt=$3; shift 3
out=$(mktemp --suffix=.csv)
sudo -n /usr/local/cuda/bin/ncu --cache-control none --clock-control none --graph-profiling node -k "regex:$re" \
  --launch-skip "$skip" --launch-count "$cnt" --csv --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,smsp__inst_executed.sum,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed \
  "$@" > "$out" 2>/dev/null
python3 - "$out" <<'PY'
import csv, collections, sys
rows = list(csv.reader(open(sys.argv[1])))
h = [i for i, r in enumerate(rows) if r and r[0] == "ID"][0]; hdr = rows[h]
ki, mi, vi, ii = (hdr.index(x) for x in ("Kernel Name", "Metric Name", "Metric Value", "ID"))
d = collections.defaultdict(dict)
for r in rows[h + 1:]: d[(r[ii], r[ki][:30])][r[mi]] = float(r[vi].replace(",", ""))
agg = collections.defaultdict(list)
for (i, k), m in d.items(): agg[k].append(m)
for k, ms in agg.items():
    m = {x: sum(q[x] for q in ms) / len(ms) for x in ms[0]}
    print("%-30s n=%3d %7.1f us  DRAM r/w %6.1f/%6.1f MB  L2 %6.1f MB  inst %6.2f M  tensor %4.1f%%" % (k, len(ms),
          m['gpu__time_duration.sum'] / 1e3, m['dram__bytes_read.sum'] / 1e6, m['dram__bytes_write.sum'] / 1e6,
          m['lts__t_bytes.sum'] / 1e6, m['smsp__inst_executed.sum'] / 1e6, m['sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed']))
PY
rm -f "$out"
