#!/bin/bash
# CPU-only regression for bench.sh. The producer only echoes supplied text.
set -eu
tmp=$(mktemp -d "${TMPDIR:-/tmp}/test-bench.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
tmp=$(cd "$tmp" && pwd)
mkdir -p "$tmp/dev/opus"
# Replace the batch payload only. Exercise the real command, filter and cleanup.
sed 's/--sequence=[^"]*/dummy/' "$(dirname "$0")/bench.sh" > "$tmp/dev/opus/bench.sh"
cat > "$tmp/producer" <<'SH'
#!/bin/bash
set -eu
batch=${!#}
test -s "${batch#--batch=}"
cat
exit "$status"
SH
chmod +x "$tmp/producer"
export TMPDIR="$tmp/build space" AF3BIN=./producer
check() {
  local rc=0
  mkdir "$TMPDIR"
  printf '%s' "$3" > "$tmp/input"
  status=$1 bash "$tmp/dev/opus/bench.sh" 2 < "$tmp/input" > "$tmp/out" 2> "$tmp/err" || rc=$?
  [[ $rc == "$2" ]] || { cat "$tmp/err" >&2; echo "Expected $2, got $rc" >&2; exit 1; }
  if (( rc )); then test ! -s "$tmp/out"; else cmp "$tmp/input" "$tmp/out"; fi
  rmdir "$TMPDIR"  # No leaked batch or report, even on failure.
}
row='fold 1: trunk 1.0 ms (2 passes), diffusion 2.0 ms (3 steps x 1), confidence 3.0 ms, total 6.0 ms'$'\n'
check 0 0 "$row$row"    # The producer repeats fold 1.
check 0 1 "$row"
check 0 1 "$row${row}fold 1"  # Two complete records followed by a cut third line.
check 0 1 ''
check 0 1 "${row}fold 1: trunk 1.0 ms"
check 0 1 'Error: no space left'
check 28 28 "$row"
check 37 37 ''
check 19 19 "$row$row"
echo "PASS test_bench"
