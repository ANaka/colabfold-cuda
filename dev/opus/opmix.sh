#!/bin/bash
# Opcode mix and stall reasons of one kernel as it runs in the AF3 fold (warm caches, unlocked clocks).
# Usage: dev/opus/opmix.sh <kernel regex> <binary> <batch file> [launch-skip=40]
# Prints duration / registers / occupancy, then stall reasons and the top opcodes by count with their share of stalls.
set -eo pipefail
if (( $# < 3 )); then echo "Usage: $0 <kernel regex> <binary> <batch file> [launch-skip]" >&2; exit 2; fi
K=$1; BIN=$2; BATCH=$3; SKIP=${4:-40}; T=$(mktemp -d)
trap 'rm -rf -- "$T"' EXIT
NCU="sudo -En /usr/local/cuda/bin/ncu --cache-control none --clock-control none -k regex:$K --launch-skip $SKIP --launch-count 1"
$NCU --metrics gpu__time_duration.sum,launch__registers_per_thread,launch__block_size,launch__grid_size,sm__warps_active.avg.per_cycle_active,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,smsp__issue_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum \
  $BIN --accept-model-terms=alphafold3 --no-fp8 --recycles=10 --samples=5 --batch=$BATCH 2>&1 | grep -E "^\s+(void |[a-zA-Z_:]+<|[a-z]+[0-9]*K)|__|launch__" | sed 's/(.*Context.*//' | awk '
    $1 == "gpu__time_duration.sum" {
      # Require the entire field, including any thousands groups, fraction and exponent.
      if ($NF !~ /^([0-9]+|[0-9][0-9]?[0-9]?(,[0-9][0-9][0-9])+)([.][0-9]+)?([eE][+-]?[0-9]+)?$/) bad=1
      duration=1
    }
    { print ($1 ~ /__/ ? $0 : substr($0, 1, 110)) }
    END { if (!duration || bad) exit 1 }
  ' > "$T/metrics" || {
  # The producer can fail and leave grep with no matches. Report the first error.
  for rc in "${PIPESTATUS[@]}"; do
    if (( rc )); then echo "opmix: metrics pipeline failed ($rc)" >&2; exit "$rc"; fi
  done
}
$NCU --set none --section SourceCounters --page source --print-source sass --csv $BIN --accept-model-terms=alphafold3 --no-fp8 --recycles=10 --samples=5 --batch=$BATCH > "$T/src.csv" 2>/dev/null || {
  rc=$?; echo "opmix: source capture failed ($rc)" >&2; exit "$rc"
}
python3 - "$T/src.csv" > "$T/mix" <<'PY'
import csv,collections,re,sys

def fail(message):
    sys.exit("opmix: " + message)


def number(value):
    if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", value):
        fail(f"invalid count on CSV line {rows.line_num}")
    return int(value.replace(",", ""))


tot=collections.Counter(); op=collections.Counter(); ops=collections.Counter()
with open(sys.argv[1], newline="") as f:
    rows = csv.reader(f, strict=True)
    try:
        h = next((r for r in rows if "Source" in r), [])
        required = ["Source", "Instructions Executed", "Warp Stall Sampling (All Samples)"]
        cols = [c for c in h if c.startswith("stall_") and "Not Issued" not in c]
        if not cols or any(h.count(c) != 1 for c in required + cols):
            fail("missing or duplicate SourceCounters columns")
        si, ei, wi = (h.index(c) for c in required)
        stalls = [(c, h.index(c)) for c in cols]
        for r in rows:
            if not r:
                continue
            if len(r) != len(h):
                fail(f"incomplete CSV row on line {rows.line_num}")
            m = re.match(r"(@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)(?=[.\s;]|$)", r[si].strip())
            if not m:
                fail(f"missing SASS opcode on CSV line {rows.line_num}")
            for c, i in stalls:
                tot[c] += number(r[i])
            op[m.group(2)] += number(r[ei])
            ops[m.group(2)] += number(r[wi])
    except csv.Error as exc:
        fail(f"invalid CSV on line {rows.line_num} ({exc})")
if not sum(op.values()):
    fail("no executed instructions")
T=sum(tot.values()) or 1; print("stalls:", ", ".join(f"{c[6:]} {100*v/T:.1f}%" for c,v in tot.most_common(8)))
TO=sum(op.values()) or 1; TS=sum(ops.values()) or 1
for k,v in op.most_common(14): print(f"  {k:10s} {v:>11,} {100*v/TO:5.1f}%  stall {100*ops[k]/TS:5.1f}%")
PY
cat "$T/metrics" "$T/mix"
