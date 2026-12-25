#!/bin/bash
# DEV-ONLY fast build of ./cf-af3-dev for H100 (sm_90a): every kernel that the AF3 --no-fp8 fold never launches
# (dev/opus/keep_kernels.txt is the list that does, from an nsys trace) has its body replaced by a trap in a COPY
# of the tree, so nvcc spends its time only on the ~140 kernels that run. Ship builds still use build.sh.
# Host code at -O0 (adds ~40 ms of host time a fold outside trunk/diffusion; compare those phases, not totals).
# Add a kernel's name to keep_kernels.txt if a dev run traps ("unspecified launch failure").
set -eo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
host="$here/cpp/featurise/standalone.o"
[[ -f "$host" ]] || { echo "Missing $host (run build.sh first)" >&2; exit 1; }
CUDA="${CUDA:-$( [ -d /usr/local/cuda-12.8 ] && echo /usr/local/cuda-12.8 || echo /usr/local/cuda)}"   # (12.8 on the PCIe node, 13.0 on the SXM)
export PATH="$CUDA/bin:$PATH"
# Keep each invocation's stubbed tree, objects and diagnostics together and private.
B=$(mktemp -d "${TMPDIR:-/tmp}/opus-devbuild.XXXXXXXX")
B=$(cd "$B" && pwd)
publish= pair_pid= af3_pid=
cleanup() {
  trap '' HUP INT TERM
  for pid in "$pair_pid" "$af3_pid"; do
    [[ -n "$pid" ]] || continue
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  rm -rf -- "$B" ${publish:+"$publish"}
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir "$B/tree"
rsync -a --exclude .git --exclude 'cf-*' --exclude 'opus-devbuild.*' --exclude '*.o' --exclude fixtures --exclude docs --exclude bench "$here/" "$B/tree/"
cd "$B/tree"
find af3/src ef2/src cpp/af3 plm -type f \( -name '*.cu*' -o -name '*.h' \) -print0 | sort -z > "$B/sources"
xargs -0 python3 "$here/dev/opus/stub.py" "$here/dev/opus/keep_kernels.txt" < "$B/sources"
cd "$B/tree/af3"
set -f  # Split OPT and NVFLAGS into words without expanding wildcards.
F=(${OPT:--O0} -std=c++17 -gencode arch=compute_90a,code=sm_90a --split-compile 0 --default-stream per-thread "-I$CUDA/extras/CUPTI/include" $NVFLAGS)
nvcc "${F[@]}" -c src/fp8pair.cu -o "$B/fp8pair.o" 2>"$B/fp8pair.log" &
pair_pid=$!
nvcc "${F[@]}" -c src/af3.cu -o "$B/af3.o" 2>"$B/af3.log" &
af3_pid=$!
af3_status=0 pair_status=0
wait "$af3_pid" || af3_status=$?
af3_pid=
wait "$pair_pid" || pair_status=$?
pair_pid=
if (( af3_status || pair_status )); then
  if (( af3_status )); then echo "af3.cu failed ($af3_status)" >&2; cat "$B/af3.log" >&2; fi
  if (( pair_status )); then echo "fp8pair.cu failed ($pair_status)" >&2; cat "$B/fp8pair.log" >&2; fi
  exit 1
fi
# Link privately on the destination filesystem, then publish the complete executable.
publish=$(mktemp -d "$here/cf-af3-dev.XXXXXXXX")
nvcc -gencode arch=compute_90a,code=sm_90a "$B/af3.o" "$B/fp8pair.o" "$host" -lcublas -lcublasLt -ldl -o "$publish/cf-af3-dev"
mv -f "$publish/cf-af3-dev" "$here/"
echo "built $here/cf-af3-dev"
