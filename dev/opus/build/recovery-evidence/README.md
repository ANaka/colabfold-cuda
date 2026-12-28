# Argument pairs during tail recovery

Compare [139a7b96](https://github.com/sokrypton/colabfold-cuda/commit/139a7b96d871db2be562fbcd5a5dd50e99a225c8) with [84714aa3](https://github.com/ANaka/colabfold-cuda/commit/84714aa33edee0a21576e329578eb249fe231476) using synthetic compiler metadata. A recovered tail exercises the check of **every** launch, including registrations already present. Equal strings can skip the canonicalization step. For by-reference prototypes, only the comparison result is reused. Both raw strings are part of the key. The exact cast, symbol and launch order are still checked against the registration prefix.

## Results

Each primary has 11,585 artificial registrations, with the last 17 recovered from launch wrappers. One Linux ARM64 virtual CPU, CPython 3.12, 24 side parts. Fresh `warp-pins.py` processes, including startup and all file checks. A/A and A/B comparisons alternate in two guests. The table reports median command times and median percentage reductions within quartets. See [plan](pairedstudy18/PLAN.md), [full table with controls](pairedstudy18/timing.txt) and [independent calculations](independent/score-paired18/results.json).

| Fixture | Front, ms | Time saved | Final, ms | Time saved |
|---|---:|---:|---:|---:|
| 64 types, same text | 96.47 → 81.13 | 16.10% | 98.19 → 83.04 | 15.49% |
| 64 reference pairs | 97.20 → 82.28 | 15.25% | 99.24 → 83.84 | 15.32% |
| 129 reference pairs | 97.71 → 82.78 | 15.12% | 99.15 → 84.04 | 15.39% |

48/48 paired wins on the six primary cases, 2.08% largest absolute primary A/A change. The 1,152 timed processes cover nine fixtures and two commands. The integer tail also passed at 8.17% and 8.39%. Complete registrations exit before the optimization. Their differences were within noise. Neither the small fixture nor 257 or 11,585 distinct pairs cleared the gate. An earlier trial memoized single strings, which lost most of the benefit with 129 pairs. No results from that version enter this study.

The [allocation check](independent/casts18/peak.txt) used a separate toy input and measured Python allocations in a cold parse, excluding the source string. Across these inputs the largest peak increase was 43,400 bytes, about 42 KiB. This is not an RSS measurement. A prior full-text cache hit bypasses the new code. No application, GPU or real object timing. The final digest input is a one MiB placeholder.

## Check the evidence

Run from here on a writable copy with Python 3.10 or later. The two reducers independently check schedule and scores. The second checks each guest manifest and exit. The saved `console.log` files contain just the final checksum and exit lines, normalized to LF. Per-guest JSONL output and empty stderr logs are unchanged.

```sh
shasum -a 256 -c SHA256SUMS
python3 -IBS pairedstudy18/fixtures.py | diff - pairedstudy18/fixtures.json
python3 -IBS pairedstudy18/score.py run10a
python3 -IBS pairedstudy18/score.py run11a run11b
python3 -IBS independent/score-paired18/test_text.py
python3 -IBS independent/score-paired18/replay.py pairedstudy18
git show 139a7b96d871db2be562fbcd5a5dd50e99a225c8:dev/opus/build/warp-pins.py >original.py
python3 -IBS independent/casts18/test_casts.py original.py ../warp-pins.py
python3 -IBS independent/casts18/peak.py original.py ../warp-pins.py
```

The [differential tests](independent/casts18/test_casts.py) check exact returned tuples and error messages, malformed launches, disagreeing prefixes, Unicode whitespace, changed input, grid constants, no arguments, both suffix forms and eviction. They run parser excerpts on generated strings, without compiler or network access.

To collect new records, put `warp-pins.py`, `warp-split.py` and `warp-stage.py` from the parent, the changed reader named `changed-pins.txt` and `measure.py` together in a new working directory. Use a fresh single-CPU Linux guest with c++filt on PATH. Write the label to `order.txt` without a newline and run `python3 -IBS measure.py >results.jsonl 2>errors.log`. Start with `run10a` for verification. Run `run11a` and `run11b` separately for timing. Input hashes appear in each guest manifest. The [guest entry point](pairedstudy18/start.sh) shows the exact environment. No guest image or binaries are included.
