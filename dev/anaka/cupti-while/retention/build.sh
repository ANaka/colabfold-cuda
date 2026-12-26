#!/usr/bin/env bash
# Linux, installed CUDA toolkit only. Build without starting the experiment.
set -eu
skip() { printf 'SKIP %s\n' "$*" >&2; exit 77; }
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo 'usage: bash build.sh NEW_DIRECTORY [native|sm_90a]' >&2; exit 2
fi
arch=${2:-native}
case $arch in native|sm_[0-9]*) ;; *) echo 'invalid architecture' >&2; exit 2;; esac
mkdir -- "$1"
out=$(cd "$1" && pwd)
cd "$(dirname "$0")"
cp graph.cu ../../../../af3/src/profile.cuh "$out/"
cd "$out"
nvcc=$(command -v nvcc) || skip 'nvcc is unavailable'
"$nvcc" --version > compiler.txt
version=$(sed -nE 's/.*release ([0-9]+)\.([0-9]+),.*/\1 \2/p' compiler.txt)
read -r major minor <<< "$version"
if [ -z "$major" ] || [ -z "$minor" ] || (( major*1000 + minor*10 < 12040 )); then
    skip 'this test targets CUDA 12.4 or newer'
fi
root=$(dirname "$(dirname "$(readlink -f "$nvcc")")")
header=
for base in "${CUPTI_ROOT:-$root/extras/CUPTI}" "$root" "$root/targets/$(uname -m)-linux" /usr; do
    if [ -r "$base/include/cupti.h" ]; then header=$base/include; break; fi
done
[ -n "$header" ] || skip 'CUPTI headers unavailable. Set CUPTI_ROOT for a separate installation.'
printf 'arch=%s\ninclude=%s\n' "$arch" "$header" >> compiler.txt
echo '5708827b1c9f58187d6e1069a2eea0b28950a5ca5e45249db0e0db3aad4f0be5  profile.cuh' | sha256sum -c -
"$nvcc" -std=c++17 -O2 "-arch=$arch" --default-stream per-thread "-I$header" graph.cu -ldl -o graph >build.log 2>&1 || {
    cat build.log >&2
    exit 2
}
sha256sum graph.cu profile.cuh graph | tee SHA256SUMS
