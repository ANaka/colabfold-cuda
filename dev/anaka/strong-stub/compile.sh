#!/bin/bash
# Compile and inspect only. The host running this script needs no GPU.
set -euo pipefail
[[ $# == 2 && ( "$1" = sm_75 || "$1" = sm_90a ) && -d "$2" ]]
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd -P)
out=$(cd "$2" && pwd -P)
arch=$1
nvcc --version >"$out/nvcc.txt"
g++ --version >"$out/gcc.txt"
for route in 0 1 2; do
  mkdir "$out/r$route"
  (
    cd "$out/r$route"
    mkdir keep
    nvcc -ccbin "$(command -v g++)" -gencode "arch=compute_${arch#sm_},code=$arch" -std=c++17 -O1 --default-stream per-thread \
      --keep --keep-dir keep -DROUTE="$route" -c "$here/toy.cu" -o toy.o
    readelf -hWSsr toy.o >toy.elf.txt
    objdump -dwz toy.o >toy.dis.txt
    objdump -drwz toy.o >toy.annotated.txt
    cuobjdump -sass toy.o >toy.sass.txt
    cp keep/*.stub.c registration.txt
    if [[ -n "${CROSS_LIB:-}" ]]; then
      g++ toy.o -L"$CROSS_LIB" -lcudadevrt -lcudart_static -ldl -lpthread -lrt -o toy
    else
      nvcc toy.o -o toy
    fi
    readelf -hWs toy >linked.txt
    objdump -dwz --disassemble=submit_target toy >target.txt
    for fn in submit_old submit_new; do
      objdump -dwz --disassemble="$fn" toy >"$fn.txt"
    done
    sha256sum toy.o toy >sums.txt
  )
done
