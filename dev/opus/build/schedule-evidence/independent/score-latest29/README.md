# Serial and parallel suite replay

The reader validates the completed logs using Python 3.9 or newer and the standard library. It never imports or launches the suite. The test compares the same verify-split.py at [b4ca5f96](https://github.com/sokrypton/colabfold-cuda/commit/b4ca5f9667a508aa28415a9dd3a71dd15215b4f5). A takes the serial default. B adds `--parallel`. The pinned producer, guest script list and per-guest manifests require the same seven source files throughout. To check those files against a local checkout, append `--scripts PATH_TO_DEV_OPUS_BUILD` to the replay command.

From this folder, use the following commands in order as each pair arrives. Stop on a nonzero exit.

```sh
python3 -IBS replay.py pilot > pilot.json
python3 -IBS test_text.py
python3 -IBS replay.py first4 > first4.json
python3 -IBS replay.py full4 > full4.json
python3 -IBS replay.py first8 > first8.json
python3 -IBS replay.py full8 > full8.json
```

The default study path is ../../latest29. Pass `--root PATH_TO_STUDY` to either script to change it. Include PLAN.md, measure.py and start.sh, plus the manifest.txt, results.jsonl and empty errors.log for each requested guest. A console.log is optional. If included, all successful script acknowledgements and a zero exit status are required.

For a single pilot diagnostic, use the mode run00a or run00b. The pilot mode requires both four-vCPU guests, first A followed by B and separately B followed by A. It checks raw output and error hashes, all eight ordered summary lines, the six exercise counts, and independent known normalized digests. Normalization removes the temporary root and durations, retains the equality pattern across 41 image reports with 14 distinct digests, and sorts only contiguous same-kind part completion lines. Memory samples must be ordered and identify every counted process, with no recorded permission failures. Linux PSS and RSS readings are divided by 1,024 for MiB. Samples can miss short peaks. The pilot commands are excluded from all timing estimates.

Each timed guest has one A/A and one A/B quartet. The first two guests reverse the nominal ABBA and BAAB order. Two further guests also reverse which block goes first. Positive savings equal 100 × (1 − B/A) on nominal quartet arm means, retaining the positions on A/A. First-pair losses in both guests stop the comparison. All four paired quartets must save elapsed time and both order medians must exceed 5% and the largest absolute A/A change. Eight-vCPU scoring requires a passing four-vCPU group. Child CPU is reported separately. The timed logs contain summary and exercise signatures plus raw digests. Full normalized transcript checks apply to pilots only.
