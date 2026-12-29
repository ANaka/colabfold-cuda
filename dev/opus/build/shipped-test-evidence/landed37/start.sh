#!/bin/bash
set -eu
[[ "$PWD" = /job && "$(id -u)" = 1000 ]]
export HOME=/tmp TMPDIR=/tmp LC_ALL=C PYTHONDONTWRITEBYTECODE=1 PATH=/job/toolkit/bin:/usr/bin:/bin
sha256sum --check input.sha256
# Linux also creates unconnected virtual tunnel and bond devices at boot.
for iface in /sys/class/net/*; do
    test ! -e "$iface/device" || { echo "Device-backed interface $iface"; exit 6; }
done
awk 'NF && $1 != "Iface" {exit 7}' /proc/net/route
export LD_LIBRARY_PATH=/job/toolkit/lib LIBRARY_PATH=/job/toolkit/lib:/job/toolkit/lib/stubs
ret=0
python3 -IBS measure.py > results.jsonl 2> errors.log || ret=$?
tar -cf send.tar results.jsonl errors.log
exit "$ret"
