# Independent source staging replay

This reader reconstructs synthetic files in memory from the published layout definitions. It never launches the staging commands or a compiler. Python 3.9 or newer with the standard library is sufficient.

Run these commands from the directory containing replay.py and test_text.py. Replace the root argument with the directory containing both study folders if the layout differs.

```sh
python3 -IBS replay.py both --root ../.. > results.json
python3 -IBS test_text.py --root ../..
```

For a single study, replace `both` with `stage27` or `edges27`. Add `--pilot` to check only the allocation probes. Each study folder needs PLAN.md, measure.py and start.sh, plus manifest.txt, errors.log and results.jsonl inside run10a, run11a and run11b. Console logs are optional. If present, the scorer checks manifest acknowledgements and the successful exit marker. The raw log, manifest and script hashes are validated without relying on any unverified code in the study folders. Invalid data or a failed elapsed gate exits nonzero.

The scorer reconstructs each repeated name-hash input, the unchanged host placeholder, ignored file, single edited file, source and output tree digests, normalized report and exact refusal diagnostics. It checks the complete order of warmups, probes, quartets and ending snapshots. The normalized report excludes the temporary destination path. The pinned producer checks full stdout including that path and verifies exit status and no output slot on refusal. The mutation test changes decoded records in memory so an invalid history must fail even without relying on raw log hashes.

## Scoring

Each timing guest runs four A/B quartets and four A/A control quartets per layout. ABBA and BAAB define the nominal positions in both blocks. Savings equal 100 × (1 − B/A) from the summed durations at those positions. Positive values mean less elapsed time. Medians and gates use exact fractions before rounding. Child CPU is descriptive. Each allocation peak comes from a single separate tracemalloc command per arm in the pilot. It measures Python allocations and cannot establish a change in resident memory or physical disk traffic.

Only mixed and wide in stage27 are targets. Each needs seven or eight wins with all four guest-by-order medians strictly above 5% and the worst absolute A/A variation for that input. The other three layouts and every edges27 layout are controls. Any of the following vetoes a control.

- Seven or eight actual losses with a median loss greater than 1%.
- A median loss greater than 3% regardless of count.
- Both order medians losing by more than 3% and the worst absolute A/A change.

Ties do not count as losses. Each study is scored separately, including the two different layouts named medium. The first has 96 files and the second has 80.
