#!/bin/bash
# Opcode mix and stall reasons of one kernel as it runs in the AF3 fold (warm caches, unlocked clocks).
# Usage: dev/opus/opmix.sh <kernel regex> <binary> <batch file> [launch-skip=40]
# Prints duration / registers / occupancy, then stall reasons and the top opcodes by count with their share of stalls.
K=$1; BIN=$2; BATCH=$3; SKIP=${4:-40}; T=$(mktemp -d)
NCU="sudo -En /usr/local/cuda/bin/ncu --cache-control none --clock-control none -k regex:$K --launch-skip $SKIP --launch-count 1"
$NCU --metrics gpu__time_duration.sum,launch__registers_per_thread,launch__block_size,launch__grid_size,sm__warps_active.avg.per_cycle_active,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,smsp__issue_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum \
  $BIN --accept-model-terms=alphafold3 --no-fp8 --recycles=10 --samples=5 --batch=$BATCH 2>&1 | grep -E "^\s+(void |[a-zA-Z_:]+<|[a-z]+[0-9]*K)|__|launch__" | sed 's/(.*Context.*//' | cut -c1-110
$NCU --set none --section SourceCounters --page source --print-source sass --csv $BIN --accept-model-terms=alphafold3 --no-fp8 --recycles=10 --samples=5 --batch=$BATCH > $T/src.csv 2>/dev/null
python3 - "$T/src.csv" <<'PY'
import csv,collections,re,sys
rows=list(csv.reader(open(sys.argv[1])))
i=[k for k,r in enumerate(rows) if "Source" in r][0]
h=rows[i]; body=rows[i+1:]; si=h.index("Source"); ei=h.index("Instructions Executed"); wi=h.index("Warp Stall Sampling (All Samples)")
cols=[c for c in h if c.startswith("stall_") and "Not Issued" not in c]
tot=collections.Counter(); op=collections.Counter(); ops=collections.Counter()
num=lambda x:int(x.replace(",","") or 0)
for r in body:
  if len(r)<=wi: continue
  for c in cols:
    try: tot[c]+=num(r[h.index(c)])
    except: pass
  m=re.match(r"(@!?U?P\w+\s+)?([A-Z0-9_]+)",r[si].strip())
  if m:
    try: op[m.group(2)]+=num(r[ei]); ops[m.group(2)]+=num(r[wi])
    except: pass
T=sum(tot.values()) or 1; print("stalls:", ", ".join(f"{c[6:]} {100*v/T:.1f}%" for c,v in tot.most_common(8)))
TO=sum(op.values()) or 1; TS=sum(ops.values()) or 1
for k,v in op.most_common(14): print(f"  {k:10s} {v:>11,} {100*v/TO:5.1f}%  stall {100*ops[k]/TS:5.1f}%")
PY
rm -rf $T
