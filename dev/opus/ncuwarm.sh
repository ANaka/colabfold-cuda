#!/bin/bash
# Dev-only: DRAM / L2 bytes, instructions and tensor-pipe use of chosen kernels AS THEY RUN IN THE FOLD - caches warm
# (ncu's default flushes them before every kernel: a 2-3x overstatement of DRAM traffic for the trunk's kernels) and
# clocks not locked to base. Needs root for the counters (sudo -n works on this box).
#   dev/opus/ncuwarm.sh '<kernel regex>' <skip> <count> <cmd...>
#   dev/opus/ncuwarm.sh '^(tin90K|flash90K|f16CtK)' 1500 30 ./cf-af3-dev --accept-model-terms=alphafold3 --no-fp8 ...
set -eu
if (( $# < 4 )); then echo "Usage: $0 <kernel regex> <skip> <count> <cmd...>" >&2; exit 2; fi
re=$1; skip=$2; cnt=$3; shift 3
# Use the same one-process, one-device validation as for saved captures.
reader=$(dirname -- "$0")/ncu_summary.py
if [[ ! -f "$reader" || ! -r "$reader" ]]; then
  echo "ncuwarm: need readable $reader next to the capture script" >&2
  exit 2
fi
out=$(mktemp "${TMPDIR:-/tmp}/ncuwarm.XXXXXXXX")
trap 'rm -f -- "$out"' EXIT
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,smsp__inst_executed.sum,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed
sudo -n /usr/local/cuda/bin/ncu --cache-control none --clock-control none --graph-profiling node -k "regex:$re" \
  --launch-skip "$skip" --launch-count "$cnt" --csv --print-units base --metrics "$metrics" "$@" > "$out"
python3 -IB "$reader" -- "$out"
