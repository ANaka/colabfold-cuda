# Reuse the recovered names within one metadata preflight

The assignment inventory already parses the previous stub and recovers any buffered entries. Retain the recovered name set until the end of the current preflight instead of opening and parsing the same completed stub a second time. The current stub is parsed independently, even if its path aliases the old one. No reuse across calls. No policy change to missing data or unresolved pins. Reference inputs must be stable for the duration of validation.

The candidate is [679c4da2](https://github.com/ANaka/colabfold-cuda/commit/679c4da2f7eb141dab5bc48922de22d5c978fe92), parent [cf2b4041](https://github.com/ANaka/colabfold-cuda/commit/cf2b404194d4fa1002d50cbd307c24a4fb3a9a6b). The public registration and inventory helpers retain their return types. The change adds two private helpers and holds the recovered names during validation of the current stub.

## Results

| Generated prior list | Old | New | Paired elapsed reduction | Paired child CPU reduction |
|---|---:|---:|---:|---:|
| 11,585 complete | 61.72 ms | 47.87 ms | 22.42% | 23.18% |
| 11,585 with last 17 buffered | 117.52 ms | 76.50 ms | 34.94% | 35.31% |
| 512 with last 17 buffered | 18.74 ms | 16.99 ms | 9.63% | 9.76% |

All 192 timed CLI calls passed. The savings apply only to the metadata command, including interpreter startup. No compilation, application input or GPU in these timings. [Full scores and A/A controls](results.txt).

Both scripts see the same small generated text fixtures, with 25 assignment files, two previously unassigned names, one retired hint, and one more name in the new list. The buffered case leaves an incomplete entry at the end of the previous file. The original preflight rechecks that file after reading the current list. The candidate reads it only once for both the assignment set and the tail.

Two fresh Linux ARM64 guests, one vCPU, CPython 3.12.3. Four rounds per guest and size, one A/A and one A/B quartet in each round with opposite orders between guests. First pair in guest A is A/A, A/B, A/B, A/A in successive rounds and reversed in guest B. Size order rotates. Each invocation times the full process from launch through successful exit with output capture. Both streams match their reference in every call, and the suggested names must match the generated expected list. The log reports SHA-256 digests. Each observation takes the mean time for each side of a quartet separately and scores 100 × (1 − new/old). The table gives medians across quartets. Required all four guest/order medians above 5% and the largest corresponding absolute A/A median.

## Replay

Run this in a writable copy of this evidence directory within a checkout with both commits in history. Scoring the logs alone needs only Python. Materialize the audited helper files to check the logged source hashes and run the differential cases.

```sh
python3 -IBS score.py run01a/results.jsonl run01b/results.jsonl
git show cf2b404194d4fa1002d50cbd307c24a4fb3a9a6b:dev/opus/build/warp-pins.py > old.py
git show 679c4da2f7eb141dab5bc48922de22d5c978fe92:dev/opus/build/warp-pins.py > new.py
python3 -IBS score.py run01a/results.jsonl run01b/results.jsonl
python3 -IBS check.py old.py new.py
```

[Tests on Python 3.10–3.14](tests.txt) compare successful results on 187 suffix truncations in both include modes, and four failure cases. The script also checks CLI diagnostics and the number and order of registration reads. A separate Linux ARM64 guest passed the tiny upstream compiler suite with nvcc 13.0.88 and the same empty archives for unused cuBLAS flags as the previous test. It did not execute compiled outputs.

For fresh measurement, use the three files `old.py`, `new.py` and `measure.py` in a clean, one-CPU Linux guest per label. Use `printf %s run01a > order.txt` in the first, with `run01b` in the second. Run `LC_ALL=C python3 -IBS measure.py > results.jsonl` in each. Keep assertions enabled.
