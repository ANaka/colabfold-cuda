#!/usr/bin/env bash
# Linux x86-64: bash smoke.sh "$(mktemp -d)"
# Cross: CROSS_COMPILE=x86_64-linux-gnu- bash smoke.sh --compile-only "$(mktemp -d)"
# --compile-only still links and inspects all three ELFs, but never executes them.
set -Eeuo pipefail
umask 077
export LC_ALL=C
unset CDPATH GLOBIGNORE
mode=run
if [[ ${1-} == --compile-only ]]; then mode=inspect; shift; fi
[[ $# == 1 && ${1-} != - && -d ${1-} ]] || { echo "usage: $0 [--compile-only] EMPTY_DIR" >&2; exit 2; }
if [[ $mode == run && $(uname -sm) != "Linux x86_64" ]]; then
    echo "native smoke needs Linux x86-64, use --compile-only for cross builds" >&2
    exit 2
fi
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "$1"
shopt -s nullglob dotglob
contents=(*)
(( ${#contents[@]} == 0 )) || { echo "refusing nonempty directory" >&2; exit 2; }
export TMPDIR="$PWD"
exec 3>&2 2>build.log
trap 'echo "smoke failed at line $LINENO, see $PWD/build.log" >&3' ERR
set -x
cp "$src"/{fixture.h,p0.c,side.c,check.c} .
prefix=${CROSS_COMPILE-}
cc=${CC:-${prefix}gcc}
nm=${NM:-${prefix}nm}
dump=${OBJDUMP:-${prefix}objdump}
"$cc" -dumpmachine | grep -E '^x86_64-.*linux' >target.txt
flags=(-std=c11 -O0 -fPIC -fplt -fsemantic-interposition -fno-lto
       -fno-optimize-sibling-calls -fcf-protection=none)
"$cc" "${flags[@]}" -c p0.c side.c check.c
"$cc" "${flags[@]}" -DREFERENCE -c p0.c -o reference.o
"$cc" "${flags[@]}" -DPAIR_ONLY -c p0.c -o pair.o
"$cc" "${flags[@]}" -DLAUNCH_ONLY -c p0.c -o caller.o
"${AR:-${prefix}ar}" rcs libside.a side.o
"$nm" -u caller.o >caller.nm
grep -Eq ' U old_stub$' caller.nm
"$dump" -drw p0.o >p0.dis
awk '
    $2 ~ /^<.*>:$/ {fn=$2}
    /R_X86_64_.*[[:space:]]old_stub([+-]|$)/ {
        if ($2!="e8" || $(NF-1)!="R_X86_64_PLT32" || $NF!~/^old_stub-0x0*4$/) bad=1
        seen[fn]++
        total++
    }
    END {exit (bad || total!=2 || seen["<launch>:"]!=1 || seen["<old_entry>:"]!=1)}
' p0.dis

link=(-fuse-ld=bfd -no-pie -Wl,--emit-relocs check.o)
"$cc" "${link[@]}" -Wl,--wrap=old_stub p0.o libside.a -o same
"$cc" "${link[@]}" reference.o libside.a -o reference
"$cc" "${link[@]}" -Wl,--wrap=old_stub pair.o caller.o libside.a -o split

check_link() {
    local image=$1 target=$2 expected=$3 result=$4 rc=0 symbol
    "$nm" -g --defined-only "$image" >"$image.nm"
    for symbol in launch old_entry old_stub new_entry new_stub __wrap_old_stub; do
        grep -Eq " T ${symbol}$" "$image.nm"
    done
    "$dump" -dw "$image" >"$image.dis"
    awk -v target="$target" '
        BEGIN {
            want["<launch>:"]="<" target ">"
            want["<old_entry>:"]="<old_stub>"
            want["<new_entry>:"]=want["<__wrap_old_stub>:"]="<new_stub>"
            want["<old_stub>:"]=want["<new_stub>:"]="<dispatch>"
        }
        $2 ~ /^<.*>:$/ {fn=$2}
        (fn in want) && /[[:space:]]callq?[[:space:]]/ {
            if ($2!="e8" || $NF!=want[fn]) bad=1
            count[fn]++
        }
        END {for (key in want) if (count[key]!=1) bad=1; exit (bad+0)}
    ' "$image.dis"
    if [[ $mode == run ]]; then
        "./$image" >"$image.out" 2>"$image.err" || rc=$?
        echo "$rc" >"$image.status"
        [[ $rc == "$expected" && $(<"$image.out") == "$result" ]]
    fi
    echo "$image $mode OK, launch -> $target"
}
check_link same old_stub 13 'launch(3)=103 original=2 replacement=1'
check_link reference new_stub 0 'launch(3)=203 original=1 replacement=2'
check_link split __wrap_old_stub 0 'launch(3)=203 original=1 replacement=2'
