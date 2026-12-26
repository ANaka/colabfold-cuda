#!/bin/bash
# Fast warm benchmark: AF3, 5CAJ A (261 tokens) + its deep alignment, 11 passes, 5 samples, 200 steps, --no-fp8.
# One process, weights resident: fold 1 is warmup, the rest are timed. Usage: dev/opus/bench.sh [N=3] [extra flags]
# FP8=1: the default 8-bit path instead of --no-fp8.
set -eo pipefail
cd "$(dirname "$0")/../.."
N=${1:-3}; if (( $# )); then shift; fi
[[ "$N" =~ ^0*[1-9][0-9]*$ ]] || { echo "Expected a positive fold count" >&2; exit 2; }
B=$(mktemp -d)
trap 'rc=$?; rm -rf -- "$B" || exit "$((rc ? rc : 1))"' EXIT
for ((i=1; i<=10#$N; i++)); do echo "$B/f$i.pdb --sequence=PRGSHMLILISPAKTLDYQSPLTTTRYTLPELLDNSQQLIHEARKLTPPQISTLMRISDKLAGINAARFHDWQPDFTPANARQAILAFKGDVYTGLQAETFSEDDFDFAQQHLRMLSGLYGVLRPLDLMQPYRLEMGIRLENARGKDLYQFWGDIITNKLNEALAAQGDNVVINLASDEYFKSVKPKKLNAEIIKPVFLDEKNGKFKIISFYAKKARGLMSRFIIENRLTKPEQLTGFNSEGYFFDEDSSSNGELVFKRYE --a3m=fixtures/5caj-a.a3m" || exit 1; done > "$B/batch" || exit 1

# A failed producer can leave timing lines. Publish only a complete, successful batch.
${AF3BIN:-./cf-af3} --accept-model-terms=alphafold3 $( [ "${FP8:-0}" = 1 ] || echo --no-fp8) --recycles=10 --samples=5 --batch="$B/batch" "$@" 2>&1 | awk -v n="$N" '
  BEGIN {
    ms = "[0-9]+[.][0-9]+ ms"
    row = "^fold [0-9]+: trunk " ms " [(][0-9]+ passes( x [0-9]+ trunks)?[)], " \
          "diffusion " ms " [(][0-9]+ steps x [0-9]+( x [0-9]+ seeds)?[)], " \
          "confidence " ms ", total " ms "( [(]pv-redo: includes a run thrown away[)])?$"
  }
  /^fold|^mean pLDDT|rror/ { print }
  /^fold[[:space:]]*($|[0-9])/ { if ($0 ~ row) good++; else bad=1 }
  END { if (bad || good != n) exit 1 }
' > "$B/report" || {
  rc=("${PIPESTATUS[@]}")
  cat "$B/report" >&2 || :
  if (( rc[0] )); then exit "${rc[0]}"; fi
  echo "Expected $N complete fold timings" >&2
  exit "${rc[1]}"
}
cat "$B/report"
