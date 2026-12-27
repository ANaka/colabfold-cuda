#!/bin/bash
# Compile/disassemble only. No executable, link, launch or GPU needed.
set -euo pipefail
[[ $# == 1 && -d $1 && -z ${NVCC_PREPEND_FLAGS:-} && -z ${NVCC_APPEND_FLAGS:-} ]] || exit 2
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd -P)
out=$(cd "$1" && pwd -P)
nvcc=$(readlink -f "$(command -v nvcc)")
cc=${CXX:-$(command -v g++)}
unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
"$nvcc" --version >"$out/version.txt"
"$cc" --version >"$out/compiler.txt"
flags=(-ccbin "$cc" -O1 -std=c++17 -gencode arch=compute_90a,code=sm_90a
       --default-stream per-thread --use_fast_math "-I$(dirname "$(dirname "$nvcc")")/extras/CUPTI/include"
       -static-global-template-stub=false -diag-suppress 20279)
# One scratch tree for all runs so __FILE__ and all compiler-generated filenames are fixed.
# Large unneeded intermediates stay on the disposable guest, outside the receipt.
work=$(mktemp -d "${TMPDIR:-/tmp}/views.XXXXXXXX")
cd "$work"
mkdir src
cp "$here/probe.cu" src/
printf '#include "%s/src/probe.cu"\n#include SP_LIST\n' "$work" >probe_sp.cu
: >part0.inc

capture() {
    local dest=$1
    shift
    mkdir "$dest" keep
    local cmd=("$nvcc" "${flags[@]}" --keep --keep-dir "$work/keep" -c "$@" -o test.o)
    printf '%q ' "${cmd[@]}" >"$dest/command.txt"
    "${cmd[@]}"
    cuobjdump -sass test.o >"$dest/device.txt"
    sha256sum test.o >"$dest/object.sha256"
    cp keep/*.cudafe1.gpu "$dest/device.gpu"
    cp keep/*.cudafe1.stub.c "$dest/stub.c"
    grep -E 'marker_out|write_marker' keep/*.cpp1.ii >"$dest/view.txt"
    mv test.o keep/
    mv keep "$work/$arm-${dest##*/}"
}

for arm in base repeat macro nested ordinary; do
    context=17 nested=19 ordinary=11
    case "$arm" in
        macro) context=29 ;;
        nested) nested=31 ;;
        ordinary) ordinary=37 ;;
    esac
    d=$out/$arm
    mkdir "$d"
    sed -e "s/TOY_CONTEXT 17u/TOY_CONTEXT ${context}u/" -e "s/TOY_CONTEXT 11u/TOY_CONTEXT ${ordinary}u/" \
        "$here/marker.cuh" >src/marker.cuh
    echo "#define TOY_NESTED ${nested}u" >src/toy_optional_q73.cuh
    cp -R src "$d/"
    cp part0.inc probe_sp.cu "$d/"
    capture "$d/full" src/probe.cu
    capture "$d/part" "-I$work/src" "-DSP_LIST=\"$work/part0.inc\"" "$work/probe_sp.cu"
    echo "$arm done"
done
