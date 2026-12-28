# Four-vCPU pilot checks

Both pilot guests passed. All four normalized stdout and stderr hashes matched the earlier known transcripts. The reader validated eight ordered summaries, 54 compiled-part lines, two probe lines, 13 partition matches, six retry markers, 19 front checks and 38 final checks in each invocation.

| Guest order | Arm | Samples | Peak PSS, MiB | Peak RSS, MiB | Max gap, ms | Peak process count |
|---|---|---:|---:|---:|---:|---:|
| AB | Serial | 1,335 | 628.93 | 740.55 | 35.62 | 37 |
| AB | Parallel | 1,093 | 876.22 | 955.63 | 35.71 | 45 |
| BA | Parallel | 1,107 | 951.67 | 1,037.65 | 36.30 | 45 |
| BA | Serial | 1,350 | 586.48 | 627.34 | 35.72 | 37 |

The parallel schedule had higher sampled process-tree memory peaks in both orders. Separate peaks may occur at different samples. No permission failures were recorded. Short-lived processes can be missed. The pilot contributes no timing estimates.
