# Independent replay for the shipped test runner

Python 3.9 or newer and the standard library suffice. This reader never imports or launches a subject script. Both arms use the same seven scripts from 3dc910bfd1baa21eefc01dfd0507adccb13e7ca0. A runs the default command. B adds `--parallel`.

Use these commands from this folder. The two-vCPU series stopped in run31a. The first2 mode audits the first two guests only. The full2 mode requires four successful guests and must fail on this data. The stopped group has no score.

```sh
python3 -IBS replay.py pins
python3 -IBS replay.py pilot > pilot.json
python3 -IBS test_text.py
python3 -IBS replay.py first4 > first4.json
python3 -IBS replay.py full4 > full4.json
python3 -IBS replay.py first8 > first8.json
python3 -IBS replay.py full8 > full8.json
python3 -IBS ../../review_stop.py
```

Use `--root PATH_TO_LANDED37` with either script to specify a different study directory. The required evidence consists of PLAN.md, measure.py and start.sh, plus manifest.txt, results.jsonl and errors.log in each guest folder. If present, console.log must confirm successful script checks and guest exit. The seven source hashes are embedded. Adding `--record ../../notes/verified1041.json` to replay.py checks the revision, reconstructed tree, all six patch-order trees and seven script hashes against the verification record. Adding `--scripts PATH_TO_BUILD` checks the seven source files directly. Neither option requires Git.

The modes run00a and run00b validate individual pilots. The pilot mode checks both. Each must have the expected summary and exercise counts, normalized stdout and stderr, pilot-only samples and the correct invocation order. Normalization retains the equality pattern of 41 image reports with 14 distinct digests. It replaces the temporary root and durations and sorts contiguous part completions of the same kind. Sampled process-tree memory can miss short peaks. Only pilots contain complete transcripts. Timed records carry status, raw output and error hashes, summary signatures and exercise counts.

| vCPUs | First guest pair | Second guest pair | Prerequisite |
|---:|---|---|---|
| 4 | run10a, run10b | run11a, run11b | Both pilots |
| 8 | run20a, run20b | run21a, run21b | Passing full4 |
| 2 | run30a, run30b | run31a, run31b | Passing full4 |

Each guest runs one A/A and one A/B quartet. The scorer retains the nominal positions in same-build controls. It reports 100 × (1 − B/A) on nominal arm means. Positive percentages indicate savings. Stop a group on invalid evidence or two initial A/B losses. A full group must win all four A/B comparisons and save more in each order median than both 5% and its own worst absolute A/A result. A failed group exits nonzero. The 8- and 2-vCPU groups are independent after the four-vCPU gate passes. No timings are pooled. Read `accumulated.elapsed_pass` for the complete verdict and `accumulated.cpu` separately for child CPU.
