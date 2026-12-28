# Reproduction

Use CPython 3.10 or newer, assertions on. Start in this directory in a checkout of the evidence branch. Python alone is enough to verify the stored logs.

```sh
python3 -IBS replay/score.py replay/run01a/results.jsonl replay/run01b/results.jsonl
python3 -IBS preflight/score.py preflight/run01a/results.jsonl preflight/run01b/results.jsonl
old=$(mktemp)
git show 5c4ce7f3:dev/opus/build/warp-pins.py > "$old"
python3 -IBS tests/test_cache.py "$old" ../warp-pins.py -v
python3 -IBS tests/heap.py "$old" ../warp-pins.py
```

Tests cover same-length rewrites with identical modification times, malformed text after a hit, deletion and symlinks, list mutation, eviction, preflight modes and recovery of the final registrations. The boundary test checks retention at precisely 8 MiB, with no cache entry above this limit or for non-ASCII input. Heap measurements trace allocations in Python and can differ by interpreter. They do not capture full process RSS.

## Collect new logs

The trials used clean single-vCPU Linux ARM64 guests with CPython 3.12.3, a UTF-8 Python environment, GNU c++filt from binutils 2.42 and standard utilities. The measured commands start individual Python processes, without a persistent cache. Their inputs are generated synthetic metadata. The replay fixture uses empty or inert contents where file existence is required. No toolkit, live objects, generated program execution or GPU is required.

For each study use two fresh runs, starting with `run01a` and reversing the order with `run01b`. Use a fresh temporary directory each time. Store each resulting JSONL file in the corresponding label directory for the scorer. The saved logs include the SHA256 of the helper files.

Replay regenerates the 50 expected partition files under the same conditions as the original command, then checks all of them, the reports and the placeholder executable checksum.

```sh
work=$(mktemp -d)
cp replay/measure.py ../warp-{stage,split}.py "$work/"
git show 5c4ce7f3:dev/opus/build/warp-pins.py > "$work/warp-pins.py"
cp ../warp-pins.py "$work/changed-pins.txt"
( cd "$work" && printf run01a > order.txt && LC_ALL=C python3 -IBS measure.py > results.jsonl )
```

The separate preflight command checks a synthetic previous inventory against a new registration list. Previous and current texts differ, exercising both cache entries.

```sh
work=$(mktemp -d)
cp preflight/measure.py "$work/"
git show 5c4ce7f3:dev/opus/build/warp-pins.py > "$work/old.py"
cp ../warp-pins.py "$work/new.py"
( cd "$work" && printf run01a > order.txt && LC_ALL=C python3 -IBS measure.py > results.jsonl )
```
