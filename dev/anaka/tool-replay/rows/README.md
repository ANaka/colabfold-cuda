# Resource parser and warm listing checks

Run `python3 -IB replay.py` with the Python standard library. Add `--json` for per-call times, exact paired nanoseconds, repeat ranges and decision checks. Exit 0 includes valid losses and unresolved results. The script verifies the reduced evidence digest, regenerates the synthetic fixture hashes and replays the arithmetic without invoking any developer tools.

The first three comparisons start from the same #582 driver (A). B changes one thing. The LRU stores up to 1,024 exact payloads for one report. Adaptive reuse enables it only when the first 1,024 payloads contain a repeat. The field parser splits on whitespace and checks the last colon and decimal suffix, without reuse.

| Change | Synthetic parser trial | Separate warm checker trial | Checker mean A → B | Paired checker savings |
|---|---|---|---|---|
| LRU | o33 | o16 · pass | 6.5373 → 6.2192 s | 3.72–6.79% |
| Adaptive reuse | o34 | o37 · pass | 6.3945 → 6.1560 s | 2.89–4.43% |
| Field parser | o35 | o38 · no promotion | 6.4640 → 6.2634 s | 1.67–5.93% |
| Adaptive reuse on revised driver | — | o39 · pass | 6.4261 → 6.1485 s | 4.12–4.54% |

On repeating synthetic text, o33 and o34 each saved about 75% of the isolated Python call. On both large miss-only controls o33 lost 2.17–3.94%. Its one-row call cost an extra 0.67 µs on average. All three adaptive controls were unresolved. A prefix can miss later reuse or enable caching for a unique suffix. The field parser passed every isolated distribution. In o38 the first three checker savings (107, 117, 185 ms) fell below A's 245 ms repeat range.

Trial o39 repeats only the adaptive checker comparison after the upstream dispatcher changed at `ac0eedbe`. It uses the same archived C297 fixture. Each arm's `parser_pair` hash covers the text of `resource_values` and `resource_table` together. These agree with o37 in the corresponding arms while the full driver hashes changed.

## Work and controls

* **Parser** — Python 3.12.3, in-memory capture, one interpreter per trial. Use 5,221 distinct row names with payload indices cycling over 892, 5,221 (unique), then 1,025 values, plus a single row. The replay's `fixture` defines the exact strings and expected tuples. Per input, discard AB warmups, then score ABBA BAAB. Sum 16 single-call batches per sample or 250 batches of 100 for the single row. List construction is timed. Output checks and release are outside each timer. Controls include ordered output, parser counts, a malformed final row and three extra untimed prefix cases for o34.
* **Checker** — Linux CPU cross-build fixture. Begin each trial with a cold object-cache fill on A, both direct listings and two missing-binding rejection controls. Time fresh full checker processes including children in ABBA BAAB order. The 23 direct listings and rejection results matched within each trial. Each sweep retained the 74 ordered launcher observations, cache and slot digests. Warm compiler logs contained only help and version requests. No target link or execution was timed.

## Decisions and evidence

For each adjacent pair, savings are (A − B) / A. A pass requires every pair to save at least 1%, with each absolute saving strictly greater than both within-arm ranges. Parser loss requires more than 1% extra time in every pair beyond both ranges. Other parser results are unresolved. Stop a checker trial after AB if it saves less than 1%. All four completed. Keep trials and distributions separate. One fixture and a fixed order limit generalization.

`evidence.json.gz` holds integer nanoseconds in schedule order, including parser warmups and checker controls, plus SHA-256 hashes of the compared drivers, harnesses and original timing records. The checker controls are ordered cold, direct A/B, rejection A/B. Aggregate hashes bind the recorded comparisons. The replay checks internal consistency and cannot independently re-audit the original binaries or logs.
