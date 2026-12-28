# Independent pairedstudy18 reduction

From this folder, run these standard-library checks.

```sh
python3 -IBS test_text.py
python3 -IBS replay.py ../../pairedstudy18 > results.json
```

The first command reads the correctness pilot, supplies synthetic timing records in the two expected orders, and checks that corrupted histories and boundary cases have the intended outcome. The second requires the complete pilot and both timed guest folders, including their manifests, console and error logs. It never uses synthetic records. It returns nonzero for invalid logs or a timing veto.

Read `wall_pass` for the overall timing decision. Each primary must have seven wins and all four guest-order medians above 5% and above its largest absolute A/A change. A secondary veto requires both pooled order medians below the negative of the greater of 3% or its worst absolute A/A. Individual guest vetoes are also shown. Only use `wall.qualifies` for a positive claim on a secondary. Savings are 100 × (1 − B/A) within each quartet, grouped by the nominal order even for A/A controls. Child CPU is separate. `speedup_pass` checks sensitivity to 100 × (A/B − 1).

The replay checks the expected nine synthetic input, placement and owner report signatures, output hashes, profile counts, snapshots, six refusal pairs and all 1,152 timed subprocess records. Two refusal hashes contain per-guest paths. Exact A/B equality is required within each guest. Profile instrumentation is separate from timed commands. Individual recovered tuples and clean subprocess stderr are asserted by the pinned guest producer. Peak allocations and combined changes require independent checks.
