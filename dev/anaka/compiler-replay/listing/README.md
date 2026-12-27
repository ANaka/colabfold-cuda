# Warm launcher listing replay

Run `python3 -IB replay.py` for all decisions or add `--json` for exact paired times, savings and ranges. Exit 0 means the reduced records and decisions agree, including any early stop. Invalid evidence exits 1. Only the Python standard library is needed.

The timer covered a fresh checker process and all its listing children for 23 routes in a Linux ARM guest with CUDA 13.0.88. Each trial began with a separate cold cache fill on A. Timed sweeps used the same populated cache within a trial. No target was linked or executed.

| Trial | Change from A to B | Wall time saved across adjacent pairs | Decision |
| --- | --- | ---: | --- |
| o3 | Read through split files without computing unused listing digests, starting at `d5b355c1` | 12.94–14.78% | PASS |
| o4 | Repeat the reader change starting at `6086b4d6` | 13.90–14.56% | PASS |
| o11 | Start the resource scan earlier, starting from o4 B | 12.88–16.63% | PASS |
| o12 | Reuse host text extraction for equal snapshots, starting from o4 B | 2.78–5.03% | PASS |
| o13 | Reader change plus earlier scan against `6086b4d6` directly | 26.26–27.08% | PASS |
| o14 | Reuse extraction after the earlier scan, starting from o11 B | -1.2349% (first pair) | STOP |
| o15 | Repeat the earlier scan change against integrated driver `b9894dd3` | 15.16–17.41% | PASS |

The direct comparison in o13 passed without reusing extraction. Adding that change in o14 took 6.555 s against 6.475 s in the first pair and triggered the stop rule. One pair is insufficient to establish a repeatable slowdown. These separate comparisons cover only this warm developer check on one fixed set of routes. Do not combine percentages.

Trial o15 used the same archived C297 fixture. Driver A matched the upstream file at `b9894dd3` byte for byte. Driver B applied the same 13 added and two removed lines as o11. The newer parser exercised a conditional branch on one route. Compared with o11, that route listed six referenced entries instead of five, adding one reuse line with zero new entries and zero to build. The other 22 routes agreed. Within o15, A and B agreed on all 23 routes.

## Decision rule

Run in ABBA BAAB order. Stop after AB if B saves less than 1% of A. For a full pass, all four adjacent pairs must save at least 1% of A, and every A minus B saving in nanoseconds must exceed **both** within-arm ranges (maximum minus minimum). An equality with either range fails. The replay uses integer comparisons before rounding.

## Evidence

Before timing, both drivers produced matching direct listings after replacing only printed duration fields. Both rejected the same missing binding. The original checks verified nine split files, 22 cached objects with metadata and 74 ordered object inspections per full sweep. Warm compiler calls were limited to help and version probes. Cache hashes may differ across cold fills.

`evidence.json` records wall times in order and SHA-256 digests for the two drivers, original timer log and validation records. `direct` is specific to each trial so the parser difference remains visible. `scan_edits` hashes the ordered added and removed lines in o11 and o15, excluding file and hunk headers. The replay checks the file digest, verifies the seven ordered driver pairs and reconstructs each ordered sequence of slot, cache, output and object-inspection checksums. The digests summarize the original validation. They cannot reproduce it without the original receipts.

`extract.py` optionally reduces previously audited receipt directories passed in table order, one directory for each of the seven trials. The extractor writes JSON to standard output and never executes receipt code.
