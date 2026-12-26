#!/bin/bash
# Dev-only: DRAM / L2 bytes, instructions and tensor-pipe use of chosen kernels AS THEY RUN IN THE FOLD - caches warm
# (ncu's default flushes them before every kernel: a 2-3x overstatement of DRAM traffic for the trunk's kernels) and
# clocks not locked to base. Needs root for the counters (sudo -n works on this box).
#   dev/opus/ncuwarm.sh '<kernel regex>' <skip> <count> <cmd...>
#   dev/opus/ncuwarm.sh '^(tin90K|flash90K|f16CtK)' 1500 30 ./cf-af3-dev --accept-model-terms=alphafold3 --no-fp8 ...
set -eu
if (( $# < 4 )); then echo "Usage: $0 <kernel regex> <skip> <count> <cmd...>" >&2; exit 2; fi
re=$1; skip=$2; cnt=$3; shift 3
out=$(mktemp "${TMPDIR:-/tmp}/ncuwarm.XXXXXXXX")
trap 'rm -f -- "$out"' EXIT
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,smsp__inst_executed.sum,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed
sudo -n /usr/local/cuda/bin/ncu --cache-control none --clock-control none --graph-profiling node -k "regex:$re" \
  --launch-skip "$skip" --launch-count "$cnt" --csv --print-units base --metrics "$metrics" "$@" > "$out"
python3 - "$out" "$metrics" <<'PY'
import csv, collections, math, sys
required = set(sys.argv[2].split(","))


def capture(path):
    with open(path, newline="") as f:
        rows = csv.reader(f, strict=True)
        try:
            yield from rows
        except csv.Error as exc:
            sys.exit(f"ncuwarm: invalid CSV on line {rows.line_num} ({exc})")


rows = capture(sys.argv[1])
hdr = next((r for r in rows if r and r[0] == "ID"), None)
if not hdr:
    sys.exit("ncuwarm: missing NCU CSV header")
ki, mi, vi, ii = (hdr.index(x) for x in ("Kernel Name", "Metric Name", "Metric Value", "ID"))
d = collections.defaultdict(dict)
for r in rows:
    if not r:
        continue
    if len(r) <= max(ki, mi, vi, ii) or not r[ii] or not r[ki]:
        sys.exit("ncuwarm: incomplete CSV row")
    # Keep the full name. Template parameters often differ beyond column 30.
    launch = d[(r[ii], r[ki])]
    metric = r[mi]
    if metric not in required:
        continue
    try:
        value = float(r[vi].replace(",", ""))
    except ValueError:
        sys.exit(f"ncuwarm: invalid {metric} for ID {r[ii]}")
    if not math.isfinite(value) or value < 0 or metric in launch:
        sys.exit(f"ncuwarm: invalid or repeated {metric} for ID {r[ii]}")
    launch[metric] = value
if not d:
    sys.exit("ncuwarm: no kernel metrics")
agg = collections.defaultdict(list)
for (i, k), m in d.items():
    if m.keys() != required:
        sys.exit(f"ncuwarm: missing {sorted(required - m.keys())} for ID {i}")
    agg[k].append(m)
for k, ms in agg.items():
    m = {x: sum(q[x] for q in ms) / len(ms) for x in ms[0]}
    print("%-30s n=%3d %7.1f us  DRAM r/w %6.1f/%6.1f MB  L2 %6.1f MB  inst %6.2f M  tensor %4.1f%%" % (k, len(ms),
          m['gpu__time_duration.sum'] / 1e3, m['dram__bytes_read.sum'] / 1e6, m['dram__bytes_write.sum'] / 1e6,
          m['lts__t_bytes.sum'] / 1e6, m['smsp__inst_executed.sum'] / 1e6, m['sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed']))
PY
