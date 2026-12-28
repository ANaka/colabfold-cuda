# Secondary size checks on the same small-read change

Fresh same-build and paired comparisons, independent of the first five layouts. Same [timing method](../stage25/PLAN.md) in two new offline guests. Testing for regressions, not adding new primary targets.

Use 128 files centered just under the 128 KiB cutoff, 128 at and just over it, 256 sampled around 8/16/64 KiB, 80 mixed files with one 512 KiB input and one 6 MiB input, and 20 files with one 32 MiB input. Six fixed anchors of 2 KiB are included in each file count. Use the same tiny edited file and 68 KiB placeholder host object as in the first tests. The remaining file sizes are fixed by the [generator](measure.py). Keep the original four refusal controls. Require all bytes and reports to match.

Stop on a control that loses seven or eight paired quartets with a median loss >1%, a median loss >3% regardless of count, or both orders worse than 3% and worst noise. Report all observations. Don't combine these timing data with earlier trials.
