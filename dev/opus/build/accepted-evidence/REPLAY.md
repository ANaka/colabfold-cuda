# Replaying the build schedule tests

Use Python 3.10 or newer with assertions enabled. From this folder at the evidence commit, verify each pair of logs. Test scripts extract two named functions from the adjacent trusted helper and exercise them with mock callbacks. Tests need a writable temporary directory here.

```sh
for test in tests/test_adopt.py tests/test_dispatch.py tests/review.py
do
  python3 -IBS -W error "$test" ../warp-split.py -v
done
for group in ordinary prepared
do
  python3 -IBS "$group/score.py" "$group/run01a/results.jsonl" "$group/run01b/results.jsonl"
done
```

[Portable checks](portable.txt) used Python 3.10–3.14. The tests control event order and check cancellation, failures, worker draining, front audit, mismatched assignments, late auxiliary failure and stopping an incomplete batch after a submit error. The timeouts only guard against deadlocks.

## Recreate the compiler results

Use one fresh four-vCPU ARM64 Linux environment for each of the four combinations. The trials used CPython 3.12.3, GCC 13.3, binutils 2.42, nvcc 13.0.88, CUDA binary tools 13.0.85 and a toolkit with sm_90a support. Set up standard compiler and library paths. The test creates empty static archives for two unused link flags and verifies there are no members. No generated program runs. No GPU is required.

From this directory, using Bash, choose `group=prepared` or `group=ordinary` and `label=run01a` or `label=run01b`. Use a clean temporary directory with no other Python scripts.

```sh
group=prepared
label=run01a
work=$(mktemp -d)
cp ../warp-{stage,quick,split,pins}.py ../{verify-split,export-family}.py "$work/"
cp "$group"/{measure,slots}.py "$work/"
git show 5c4ce7f3c4d885936f69b2786cea9edd9803cd92:dev/opus/build/warp-split.py > "$work/original.py"
( cd "$work" && printf %s "$label" > order.txt && LC_ALL=C python3 -IBS measure.py > results.jsonl )
```

Collect `results.jsonl` from each fresh environment under the matching group and label before running the scorer. Each group's `start.sh` documents the guest invocation and assertions enabled by the flags. It is a reference for the isolated guest with its original mount points. Use the command above on other systems.

The timed interval is the complete fresh build command including final audit. The wall time excludes preparation of the previous layout, replay after the command and the independent comparison of instruction and resource signatures. Both arms of each comparison use the same flags. The prepared runs additionally check the three complete-inventory stamps and part-zero digest on each eligible command, and log one common stamp vector per previous layout. The raw logs are summaries. The matching per-command stamps, tool exit checks and previous-slot immutability are assertions in the pinned measurement code.

[Ordinary plan](ordinary/PLAN.md) · [Prepared plan](prepared/PLAN.md)

## Separate memory observations

Use the same reproduction commands with `group=memory` and `label=run00a`. Score the saved file with

```sh
python3 -IBS memory/score.py memory/run00a/results.jsonl
```

The sampler follows descendants of each generated build command on Linux and reads `smaps_rollup` for accessible processes. Each build has its own sample sequence. The reported peak is the largest sum in a sequence, then the median of four such peaks per arm. Summed RSS can double-count shared pages. PSS divides their cost across processes. Neither sample series is an upper bound. Short-lived processes can end between observations, and the underlying reads happen one process at a time. Paired-process samples count observations containing both nvcc and cuobjdump. Sampling is excluded from all timing runs.
