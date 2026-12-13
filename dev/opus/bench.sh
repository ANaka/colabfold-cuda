#!/bin/bash
# Fast warm benchmark: AF3, 5CAJ A (261 tokens) + its deep alignment, 11 passes, 5 samples, 200 steps, --no-fp8.
# One process, weights resident: fold 1 is warmup, the rest are timed. Usage: dev/opus/bench.sh [N=3] [extra flags]
cd "$(dirname "$0")/../.."
N=${1:-3}; shift
B=$(mktemp -d)
for i in $(seq 1 $N); do echo "$B/f$i.pdb --sequence=PRGSHMLILISPAKTLDYQSPLTTTRYTLPELLDNSQQLIHEARKLTPPQISTLMRISDKLAGINAARFHDWQPDFTPANARQAILAFKGDVYTGLQAETFSEDDFDFAQQHLRMLSGLYGVLRPLDLMQPYRLEMGIRLENARGKDLYQFWGDIITNKLNEALAAQGDNVVINLASDEYFKSVKPKKLNAEIIKPVFLDEKNGKFKIISFYAKKARGLMSRFIIENRLTKPEQLTGFNSEGYFFDEDSSSNGELVFKRYE --a3m=fixtures/5caj-a.a3m"; done > $B/batch
${AF3BIN:-./cf-af3} --accept-model-terms=alphafold3 --no-fp8 --recycles=10 --samples=5 --batch=$B/batch "$@" 2>&1 | grep -E "^fold|^mean pLDDT|rror"
rm -rf $B
