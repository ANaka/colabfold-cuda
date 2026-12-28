# Stop searching a section once it has a marker

[ed8e3d9e](https://github.com/ANaka/colabfold-cuda/commit/ed8e3d9e365f3e949737848f900b4fe88ceded17) changes only the indexed reader's marker search. The parser still validates every section, offset and pair of words, including everything after a hit. A bracket check rejects lines missing both markers. The same code runs with two or three indexed readers. The direct fallback is unchanged.

Compared with 457f7f48, **3.76% less elapsed time** for `review_references` with four readers on a 31 MB synthetic arithmetic input, 5.269 → 5.083 s. Eight paired wins in two fresh 4-vCPU Linux guests. The smallest paired reduction was 3.20% and the largest absolute same-build fluctuation was 1.89%. The 1.19% median CPU reduction missed the 2% threshold. [Plan](PLAN.md) · [Scores](results.txt). This excludes CLI startup, input copying, full audit and other build work. No GPU ran.

All 68 checks and timed calls agreed with the 407 expected matches among 767 active names. The preflight separately compared direct and indexed instruction digests and both marker counts on all 1,074 entries. A synthetic parser test matched all 626 accepted and 326 rejected cases including stream position and error text on CPython 3.10–3.14.

## Replay

Run from this directory with Python 3.10 or newer. No toolkit is needed to replay the stored timings or run the portable checks.

```sh
python3 -IBS score.py run03a/results.jsonl run03b/results.jsonl
python3 -IBS test_indexed.py ../warp-indexed.py
old=$(mktemp)
git show 457f7f48:dev/opus/build/warp-indexed.py > "$old"
python3 -IBS compare_parse.py "$old" ../warp-indexed.py
```

## Fresh measurements

Use the [large arithmetic experiment setup](https://github.com/ANaka/colabfold-cuda/blob/0a402b35bd10a17c3064bfef5e07890db43ae4f2/dev/opus/build/large-reader/REPLAY.md) and the files from this directory. Use a new scratch directory for each run. The harness replaces the scratch copy of the reader between calls, before starting the clock. Keep assertions on and disable bytecode caches. Run twice, starting fresh each time with labels `run03a` and `run03b` respectively.

```sh
work=$(mktemp -d)
cp measure.py harness.py ../warp-{stage,split,pins}.py "$work/"
cp ../warp-indexed.py "$work/reader_b.txt"
git show 457f7f48:dev/opus/build/warp-indexed.py > "$work/warp-indexed.py"
git show 808104ac:dev/opus/build/warp-indexed.py > "$work/earlier.py"
cd "$work"
printf run03a > order.txt
LC_ALL=C python3 -IBS measure.py > results.jsonl
```
