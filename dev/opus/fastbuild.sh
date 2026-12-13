#!/bin/bash
# DEV-ONLY fast build of ./cf-af3-dev for H100 (sm_90a): every kernel that the AF3 --no-fp8 fold never launches
# (dev/opus/keep_kernels.txt is the list that does, from an nsys trace) has its body replaced by a trap in a COPY
# of the tree, so nvcc spends its time only on the ~140 kernels that run. Ship builds still use build.sh.
# Host code at -O0 (adds ~40 ms of host time a fold outside trunk/diffusion; compare those phases, not totals).
# Add a kernel's name to keep_kernels.txt if a dev run traps ("unspecified launch failure").
set -e
here="$(cd "$(dirname "$0")/../.." && pwd)"
CUDA="${CUDA:-$( [ -d /usr/local/cuda-12.8 ] && echo /usr/local/cuda-12.8 || echo /usr/local/cuda)}"   # (12.8 on the PCIe node, 13.0 on the SXM)
export PATH=$CUDA/bin:$PATH
B=/tmp/opus-devbuild
mkdir -p $B/tree
rsync -a --delete --exclude .git --exclude 'cf-*' --exclude '*.o' --exclude fixtures --exclude docs --exclude bench "$here/" $B/tree/
python3 "$here/dev/opus/stub.py" "$here/dev/opus/keep_kernels.txt" $(find $B/tree/af3/src $B/tree/ef2/src $B/tree/cpp/af3 $B/tree/plm -name '*.cu*' -o -name '*.h' | sort)
cd $B/tree/af3
F="${OPT:--O0} -std=c++17 -gencode arch=compute_90a,code=sm_90a --split-compile 0 --default-stream per-thread -I$CUDA/extras/CUPTI/include $NVFLAGS"
nvcc $F -c src/fp8pair.cu -o $B/fp8pair.o 2>$B/fp8pair.log &
nvcc $F -c src/af3.cu -o $B/af3.o 2>$B/af3.log || { grep -B2 -A3 error $B/af3.log | head -40; exit 1; }
wait
nvcc -gencode arch=compute_90a,code=sm_90a $B/af3.o $B/fp8pair.o "$here/cpp/featurise/standalone.o" -lcublas -lcublasLt -ldl -o "$here/cf-af3-dev"
echo "built $here/cf-af3-dev"
