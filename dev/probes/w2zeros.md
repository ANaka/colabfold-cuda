# Does AF3's SwiGLU activation permit exact 2:4 sparsity?

Use a disposable checkout on Hopper. The patch adds counters to the
standalone and fused pair transitions. It samples all eight hidden
slices on the first full work item per block, excluding partial rows.
Use a featurised input directory and a single GPU. Run in direct
mode so the counters are read after the fold, before CUDA shutdown.

```bash
git apply dev/probes/w2zeros.patch
bash build.sh af3
for bits in 8 16; do
  extra=()
  if [ "$bits" = 16 ]; then extra=(--no-fp8); fi
  ./cf-af3 "$input" --bundle="$bundle" --family=af3 --fold --fast \
    --recycles=10 --samples=5 --seed=0 "${extra[@]}" --out="/tmp/w2-$bits.pdb"
done
git apply -R dev/probes/w2zeros.patch
```

Check for `hist status no error`. Each `w2zeros` line gives the
kernel (0 standalone, 1 fused), then counts of quartets with
0, 1, 2, 3 and 4 zeros. An empty histogram means no observations.
A quartet is the two half pairs on the same row of one lane's
fragment, eight columns apart. This models regrouping without
shuffles. Both signs of zero count. The probe adds atomics and
must be excluded from timing comparisons.

On 04f2748f, 5CAJ-A with its MSA, once and repeated three times,
11 passes, 200 steps and five samples gave the following results.

| Tokens | Path | Kernel | 0 zeros | 1 zero | 2 zeros | 3 or 4 |
|---|---|---|---:|---:|---:|---:|
| 261 | Default | standalone | 1105706526 | 16866 | 0 | 0 |
| 261 | Half | standalone | 1105706576 | 16816 | 0 | 0 |
| 783 | Default | fused | 2046552302 | 5905 | 1 | 0 |
| 783 | Half | fused | 2046552254 | 5954 | 0 | 0 |

All 76 PDB, JSON and CSV files matched the corresponding uninstrumented
runs. Only one of 6,304,563,200 quartets qualified. With 45,543 zeros
in total, even unrestricted regrouping could produce at most 22,771
qualifying quartets. A permutation cannot make these sampled rows
eligible for an exact sparse down-projection. This test says nothing
about other models or pruning accuracy.
