# Offline replay of the optional test runner comparison

Use Python 3.9 or newer with the standard library and assertions enabled. The reader needs only the supplied study files. It never imports or launches the suite and requires no Git checkout.

From the directory containing replay.py, use these commands as each guest pair arrives. Stop on a nonzero exit.

```sh
python3 -IBS replay.py pins
python3 -IBS replay.py pilot > pilot.json
python3 -IBS test_text.py
python3 -IBS replay.py first4 > first4.json
python3 -IBS replay.py full4 > full4.json
python3 -IBS replay.py first8 > first8.json
python3 -IBS replay.py full8 > full8.json
```

The default evidence path is ../../lab35. Add `--root PATH_TO_LAB35` to any command to select a different path. Include PLAN.md, start.sh and measure.py. Each requested guest directory must contain manifest.txt, results.jsonl and errors.log. The scorer also checks candidate.diff and console.log if included. The pins mode reports the expected hashes and validates the study setup without guest data.

## Scope

The reference A uses the shipped abf2e9b1 suite with `--parallel`. The candidate B also uses `--parallel`. S uses the candidate in its default serial mode for the pilot only. All six common helpers are pinned, including warp-stage.py. The candidate script has SHA256 `5dbf46c6c927d94cc61af78ec217c7fb5f536d9fe069e077d7925166bcd1c321`. The two added controls preserve stdout diagnostics at their ordered checks, including the one-job fallback on the foreground thread. Existing worker diagnostics continue to use stderr. Successful timing logs alone cannot test failure routing.

The test script changes decoded pilot records and fabricates positive and negative histories to exercise both schedules and the timing gates.

The run00a pilot requires matching normalized stdout and stderr across A, S and B. It checks eight ordered summaries and six exercise counts. Normalization preserves the equality pattern of 41 image reports containing 14 distinct values, replaces the temporary root and elapsed fields, and sorts only contiguous same-kind part completion lines. Agreement with earlier normalized hashes is advisory. Peak PSS and RSS come from sampled process trees and can miss short peaks. Pilot commands contribute no timing data.

Each timing guest contains one A/A quartet and one A/B quartet. Four-vCPU guests run10a and run10b start with opposite orders. Guests run11a and run11b reverse their block order. If this group passes, run20a, run20b, run21a and run21b repeat the comparison at eight vCPUs. The scorer verifies timing record positions, success status, full manifest, summary hashes and exercise counts. Timed records omit the raw transcripts and do not say how often the optional early check ran. All commands remain in the comparison.

Positive percentages indicate time saved. For each quartet, the scorer calculates 100 × (1 − B/A) from the two nominal arm means, including for all-A blocks. Two initial losses stop the test. All four comparisons must save time and both order medians must exceed 5% and the largest absolute A/A change. The decision is under `accumulated.elapsed_pass` for completed groups. Child CPU is descriptive. Independent controls for failure order, private input ownership and diagnostics require separate evidence.
