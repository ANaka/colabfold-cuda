#!/bin/bash
# Dev-only: power, SM clock and throttle reason every 20 ms while a command runs; a summary of the busy samples.
# On this H100 PCIe the AF3 fold sits AT the 350 W cap (reason 0x4, SW power cap; SM 1530-1545 of 1755 MHz): work that is
# only moved (overlap, occupancy) comes back as clock - remove work and bytes instead.
#   dev/opus/power.sh <cmd...>
log=$(mktemp)
nvidia-smi --query-gpu=power.draw.instant,clocks.sm,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits -lms 20 > "$log" &
p=$!; "$@"; kill $p
awk -F', ' '$3+0 > 50 {n++; w += $1; c += $2; r[$4]++} END {printf "%d busy samples: %.0f W, SM %.0f MHz; throttle reasons:", n, w/n, c/n; for (k in r) printf " %s x%d", k, r[k]; print ""}' "$log"
rm -f "$log"
