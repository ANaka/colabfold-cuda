#!/bin/bash
# CPU-only regression for fastbuild.sh. Run with bash dev/opus/test_fastbuild.sh.
set -eu
tmp=$(mktemp -d "${TMPDIR:-/tmp}/test-fastbuild.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
tmp=$(cd "$tmp" && pwd)
root="$tmp/repo"
export CUDA="$tmp/fake toolkit" TMPDIR="$tmp/build space" state="$tmp"
mkdir -p "$root/dev/opus" "$root/cpp/featurise" "$CUDA/bin" "$TMPDIR"
cp "$(dirname "$0")/fastbuild.sh" "$root/dev/opus/"
touch "$root/dev/opus/"{stub.py,keep_kernels.txt}
cat > "$CUDA/bin/rsync" <<'SH'
#!/bin/bash
mkdir -p "${!#}"/{af3/src,ef2/src,cpp/af3,plm}
touch "${!#}"/af3/src/{af3,fp8pair}.cu
touch "${!#}/plm/header with spaces.h"
if [[ $run == incomplete ]]; then rmdir "${!#}/cpp/af3"; fi
SH
cat > "$CUDA/bin/python3" <<'SH'
#!/bin/bash
test "$#" -eq 5 && test "$5" = 'plm/header with spaces.h'
SH
cat > "$CUDA/bin/nvcc" <<'SH'
#!/bin/bash
set -eu
out=${!#}
case "$out" in
  *.o)
    unit=${out##*/}
    unit=${unit%.o}
    test -f "src/$unit.cu"
    printf '%s\n' "$@" | grep -Fxq -- "-I$CUDA/extras/CUPTI/include"
    if [[ $run == interrupt ]]; then
      trap 'touch "$state/stopped.$unit"; exit 143' TERM
      touch "$state/ready.$unit"
      for ((i=0; i<200; i++)); do sleep 0.02; done
      exit 1
    fi
    if [[ $unit == fp8pair ]]; then sleep 0.05; fi
    echo "$out" > "$state/$run.$unit"
    if [[ $run == "$unit" || $run == both ]]; then
      echo "diagnostic from $unit" >&2
      exit 17
    fi
    echo "$run" > "$out" ;;
  *)
    touch "$state/$run.linked"
    for arg in "$@"; do
      case "$arg" in */af3.o|*/fp8pair.o) test "$(cat "$arg")" = "$run" ;; esac
    done
    echo "$run" > "$out"
    if [[ $run == link ]]; then exit 19; fi ;;
esac
SH
chmod +x "$CUDA/bin/"*
build() { run=$1 bash "$root/dev/opus/fastbuild.sh" > "$tmp/$1.log" 2>&1; }
if build missing; then exit 1; fi
grep -q standalone.o "$tmp/missing.log"
touch "$root/cpp/featurise/standalone.o"
if build incomplete; then exit 1; fi
test ! -e "$tmp/incomplete.af3"
build ok
grep -q '^built ' "$tmp/ok.log"
for failure in fp8pair af3 both link; do
  if build "$failure"; then echo "unexpected success for $failure" >&2; exit 1; fi
  test "$(cat "$root/cf-af3-dev")" = ok
  if [[ $failure == link ]]; then test -e "$tmp/link.linked"; else test ! -e "$tmp/$failure.linked"; fi
  for unit in af3 fp8pair; do
    test -s "$tmp/$failure.$unit"  # even on a foreground failure, wait for the child
    if [[ $failure == "$unit" || $failure == both ]]; then
      grep -q "diagnostic from $unit" "$tmp/$failure.log"
    fi
  done
done
# Interrupt the parent alone while both compiler processes are still live.
run=interrupt bash "$root/dev/opus/fastbuild.sh" > "$tmp/interrupt.log" 2>&1 & pid=$!
for ((i=0; i<100; i++)); do
  [[ -e $tmp/ready.af3 && -e $tmp/ready.fp8pair ]] && break
  sleep 0.02
done
kill -TERM "$pid"
rc=0
wait "$pid" || rc=$?
test "$rc" -eq 143
[[ -e $tmp/stopped.af3 && -e $tmp/stopped.fp8pair ]]
test "$(cat "$root/cf-af3-dev")" = ok
build first & pid=$!
build second
wait "$pid"
test "$(cat "$tmp/first.af3")" != "$(cat "$tmp/second.af3")"
grep -Eq '^(first|second)$' "$root/cf-af3-dev"
test -z "$(ls -A "$TMPDIR")"
test -z "$(find "$root" -name 'cf-af3-dev.*')"
echo "fastbuild tests passed"
