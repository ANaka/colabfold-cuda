#!/usr/bin/env bash
# Offline pure-CPU test for build.sh argument handling, CPU-only featurise mode, and rfd4p probe failure handling.
# Runs in an isolated temp directory with stubbed g++/nvcc (no GPU or CUDA toolkit required).
set -euo pipefail

BUILD_SH="${1:-$(cd "$(dirname "$0")/.." && pwd)/build.sh}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
tr -d '\r' < "$BUILD_SH" > "$TMP/clean_build.sh"
bash -n "$TMP/clean_build.sh"

make_sandbox() {
  local root="$1"
  mkdir -p "$root/cpp/featurise" "$root/cpp/rfd4p/featurise" "$root/cpp/rfd4p/src" "$root/bin"
  touch "$root/cpp/featurise/featurise.cpp" "$root/cpp/featurise/standalone.cpp" \
        "$root/cpp/featurise/a.h" "$root/cpp/featurise/a.inc" \
        "$root/cpp/rfd4p/featurise/featurise.cpp" "$root/cpp/rfd4p/featurise/a.h" \
        "$root/cpp/rfd4p/featurise/a.inc" "$root/cpp/rfd4p/featurise/assign-probe.cpp" \
        "$root/cpp/rfd4p/featurise/superpose-probe.cpp" \
        "$root/cpp/rfd4p/src/assign.h" "$root/cpp/rfd4p/src/superpose.h" \
        "$root/cpp/rfd4p/src/schedule.h" "$root/cpp/rfd4p/src/metrics_tags.h"
  # Redirect marker/log to the temp sandbox so we never touch /tmp/localfold-cuda-build*.
  sed "s|/tmp/localfold-cuda-build|$root/build-marker|g" "$TMP/clean_build.sh" > "$root/build.sh"
  chmod +x "$root/build.sh"
}

# 1. CPU-only `build.sh featurise` with no nvcc on PATH must succeed with zero nvcc errors on stderr.
SB1="$TMP/sb1"
make_sandbox "$SB1"
cat > "$SB1/bin/g++" <<'EOF'
#!/usr/bin/env bash
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB1/bin/g++"
err1="$SB1/stderr.txt"
PATH="$SB1/bin:/usr/bin:/bin" bash "$SB1/build.sh" featurise 2>"$err1"
if grep -q "nvcc" "$err1"; then
  echo "FAIL: CPU-only build.sh featurise emitted nvcc error: $(cat "$err1")" >&2
  exit 1
fi

# 2. Failure compiling assign-probe.cpp must fail `build.sh featurise` rather than being swallowed.
SB2="$TMP/sb2"
make_sandbox "$SB2"
cat > "$SB2/bin/g++" <<'EOF'
#!/usr/bin/env bash
out=""
for arg in "$@"; do
  case "$arg" in *assign-probe.cpp) echo "simulated probe error" >&2; exit 1 ;; esac
done
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB2/bin/g++"
if PATH="$SB2/bin:/usr/bin:/bin" bash "$SB2/build.sh" featurise >/dev/null 2>&1; then
  echo "FAIL: assign-probe compile failure was silently swallowed" >&2
  exit 1
fi

# 3. `--archs="75 80 "` (trailing space) and `--archs="75 90a"` must emit valid portable PTX targets.
SB3="$TMP/sb3"
make_sandbox "$SB3"
mkdir -p "$SB3/af3/src" "$SB3/ef2/src" "$SB3/cpp/af3/src" "$SB3/cpp/bioemu2/src" "$SB3/plm"
touch "$SB3/af3/src/af3.cu" "$SB3/af3/src/a.cuh" "$SB3/af3/src/a.h" \
      "$SB3/ef2/src/a.inc" "$SB3/ef2/src/triin90.cuh" "$SB3/ef2/src/pair90.cuh" "$SB3/ef2/src/atomffn90.cuh" \
      "$SB3/cpp/a.h" "$SB3/cpp/af3/src/a.cuh" "$SB3/cpp/bioemu2/src/a.h" "$SB3/plm/a.cuh"
cp "$SB1/bin/g++" "$SB3/bin/g++"
cat > "$SB3/bin/nvcc" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-}" = "--version" ]; then
  echo "Cuda compilation tools, release 12.8, V12.8.0"
  exit 0
fi
echo "NVCC_ARGS: $*" >> "$(dirname "$0")/nvcc.log"
[ ! -e "$(dirname "$0")/slow" ] || sleep 1
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi
done
[ -n "$out" ] && { : > "$out"; chmod +x "$out"; }
EOF
chmod +x "$SB3/bin/nvcc"

PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 80 " af3 >/dev/null 2>&1
if grep -q "compute_," "$SB3/bin/nvcc.log" || ! grep -q "arch=compute_80,code=compute_80" "$SB3/bin/nvcc.log"; then
  echo "FAIL: trailing space in --archs broke gencode: $(cat "$SB3/bin/nvcc.log")" >&2
  exit 1
fi

: > "$SB3/bin/nvcc.log"
rm -f "$SB3/cf-af3" "$SB3/cf-af3.arch"
PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" --archs="75 90a" af3 >/dev/null 2>&1
if grep -q "code=compute_90a" "$SB3/bin/nvcc.log" || ! grep -q "arch=compute_90,code=compute_90" "$SB3/bin/nvcc.log"; then
  echo "FAIL: --archs=75 90a emitted non-portable PTX: $(cat "$SB3/bin/nvcc.log")" >&2
  exit 1
fi

# 4. A card's own build and `--archs=90a` share the name sm_90a but not the flags: asking for the second after the first
# must compile again, and asking twice must not.
cat > "$SB3/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
echo 9.0
EOF
chmod +x "$SB3/bin/nvidia-smi"
build3() { : > "$SB3/bin/nvcc.log"; PATH="$SB3/bin:/usr/bin:/bin" bash "$SB3/build.sh" "$@" af3 >/dev/null 2>&1; }
# CUDA 13 passes nvcc's --split-compile 1 on to ptxas after -Xptxas, making the assembler serial.
# Test both compilation commands and the link, with and without assembler support.
touch "$SB3/af3/src/side.cu"
build3
if grep -q -- 'split-compile' "$SB3/bin/nvcc.log"; then echo "FAIL: split option without ptxas support" >&2; exit 1; fi
printf '%s\n' '#!/usr/bin/env bash' 'echo "--split-compile"' > "$SB3/bin/ptxas"
chmod +x "$SB3/bin/ptxas"
build3
awk '
  / -c / {
    n++
    if (!sub(/ -Xptxas --split-compile=0 /, " ")) bad=1
  }
  /split-compile/ { bad=1 }
  END { exit (n != 2 || bad) }
' "$SB3/bin/nvcc.log" || { echo "FAIL: expected only the ptxas split option on both compiles" >&2; exit 1; }
rm -f "$SB3/bin/ptxas" "$SB3/af3/src/side.cu"
build3
build3 --archs=90a
grep -q "code=compute_90" "$SB3/bin/nvcc.log" || { echo "FAIL: --archs=90a after a native sm_90a build kept the native binary" >&2; exit 1; }
build3 --archs=90a
if grep -q "NVCC_ARGS" "$SB3/bin/nvcc.log"; then echo "FAIL: the same build twice compiled twice" >&2; exit 1; fi

# 5. A stamp that cannot be written must not leave the old stamp beside the new binary (native, then 90a without its
# stamp, then native again: the last must compile).
build3
cat > "$SB3/bin/mv" <<'EOF'
#!/usr/bin/env bash
/usr/bin/mv "$@" || exit 1
case "$*" in *cf-af3.building*) exit 1 ;; esac     # (stopped between the rename and the stamp)
EOF
chmod +x "$SB3/bin/mv"
build3 --archs=90a && { echo "FAIL: an interrupted build reported success" >&2; exit 1; }
rm -f "$SB3/bin/mv"
build3
grep -q "NVCC_ARGS" "$SB3/bin/nvcc.log" || { echo "FAIL: an old stamp survived beside a newer binary" >&2; exit 1; }

# 6. A header the featuriser reaches outside its own folder rebuilds the object the ports link; nothing changed rebuilds nothing.
echo '#include "../structure.h"' > "$SB3/cpp/featurise/reach.h"
echo '#include "reach.h"' > "$SB3/cpp/featurise/standalone.cpp"; echo "// one" > "$SB3/cpp/structure.h"
build3; before="$(cat "$SB3/cpp/featurise/standalone.o.stamp")"
build3; [ "$(cat "$SB3/cpp/featurise/standalone.o.stamp")" = "$before" ] || { echo "FAIL: an unchanged featuriser was rebuilt" >&2; exit 1; }
echo "// two" > "$SB3/cpp/structure.h"
build3; [ "$(cat "$SB3/cpp/featurise/standalone.o.stamp")" != "$before" ] || { echo "FAIL: editing cpp/structure.h left the featuriser's object stale" >&2; exit 1; }

# 7. A port named twice is built once (the compiler held for a second, so a second build would start before the first is done).
touch "$SB3/bin/slow"
echo "// changed" > "$SB3/af3/src/af3.cu"
build3 --archs=80 af3
[ "$(grep -c -- "-c src/af3.cu" "$SB3/bin/nvcc.log")" = 1 ] || { echo "FAIL: a port named twice was not built once" >&2; exit 1; }

# 8. Lose both the standalone stamp and its failure marker after the object
# rename. The port must report failure without linking or waiting indefinitely.
rm -f "$SB3/bin/slow" "$SB3/cpp/featurise/standalone.o.stamp"
cat > "$SB3/bin/mv" <<'EOF'
#!/usr/bin/env bash
/usr/bin/mv "$@" || exit 1
case "$2" in */standalone.o) mkdir "$2.stamp" ;; esac
EOF
chmod +x "$SB3/bin/mv"
: > "$SB3/bin/nvcc.log"
rc=0
PATH="$SB3/bin:/usr/bin:/bin" timeout 10 bash "$SB3/build.sh" --archs=90a af3 >/dev/null 2>&1 || rc=$?
if [ "$rc" != 1 ] || ! grep -q 'FAILED af3: no featuriser object' "$SB3/build-marker.log" ||
   grep -q 'cf-af3.building' "$SB3/bin/nvcc.log"; then
  echo "FAIL: expected a prompt link failure on a missing host stamp (exit $rc)" >&2
  exit 1
fi

# 9. Make publication race the first link check. Hold the rename until the
# reader sees no stamp, then return that miss only once the producer has exited.
host="$SB3/cpp/featurise/standalone.o"
rmdir "$host.stamp"
rm -f "$host"
cat > "$SB3/bin/mv" <<'EOF'
#!/usr/bin/env bash
if [[ $2 == */standalone.o ]]; then
  echo "$PPID" > "$2.stamp.pid"
  until [ -f "$2.stamp.read" ]; do sleep 0.01; done
fi
exec /usr/bin/mv "$@"
EOF
cat > "$SB3/bin/cat" <<'EOF'
#!/usr/bin/env bash
if [[ $1 == */standalone.o.stamp && ! -e $1 ]]; then
  touch "$1.read"
  until [ -s "$1.pid" ]; do sleep 0.01; done
  read -r writer < "$1.pid"
  while kill -0 "$writer" 2>/dev/null; do sleep 0.01; done
  exit 1
fi
exec /usr/bin/cat "$@"
EOF
chmod +x "$SB3/bin/cat"
: > "$SB3/bin/nvcc.log"
if ! PATH="$SB3/bin:/usr/bin:/bin" timeout 10 bash "$SB3/build.sh" --archs=90a af3 >/dev/null 2>&1 ||
   [ ! -f "$host.stamp.read" ] || ! grep -q 'cf-af3.building' "$SB3/bin/nvcc.log"; then
  echo "FAIL: missed the stamp published during the first link check" >&2
  exit 1
fi

echo "PASS test_build_sh"
