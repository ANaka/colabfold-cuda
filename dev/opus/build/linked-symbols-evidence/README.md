# Concurrent symbol and resource reads

Follow-up to [WARP's test on existing split objects](https://github.com/sokrypton/colabfold-cuda/pull/906#issuecomment-8144774794). Compare [8817da24](https://github.com/ANaka/colabfold-cuda/commit/8817da2432c0c63b947e45a9f5e1064a4769cb7e) with [2b2bd347](https://github.com/ANaka/colabfold-cuda/commit/2b2bd347be3f06cc059f7c161d7f78b0ff1a20e4) at identical job counts. Both use the same ordered object checks. At two or more jobs the candidate runs the symbol command and counts matching lines in a single background worker while the main thread reads the linked resource table. Both finish before the object phase. The symbol result is requested only after the object and count checks. One job runs everything serially.

## Elapsed savings against the ordered checker

Time the full `inspect_linked` helper on arithmetic-only fixtures, with fresh cuobjdump subprocesses, thread startup, joins and symbol checks. List append in place of console output. No compiler or link time in the timings. The generated binaries are never executed. These are CPU developer-tool measurements. They make no prediction about a particular build or GPU workload.

Each column gives the median within-quartet reduction in guest 1 / guest 2. Two fresh four-vCPU Linux arm64 guests per input family. CPython 3.12.3, CUDA 13.0.88 compiler tools, cuobjdump 13.0.85. The primary inputs were 25 objects with 16 or 192 functions apiece. Controls and all order medians are in the linked tables.

| Input | Jobs 2 | Jobs 4 | Both orders above threshold in both guests |
|---|---:|---:|---|
| [nvcc host objects](host/table.txt) 25 × 16 | 7.42% / 8.06% | 9.34% / 8.14% | Yes |
| nvcc host objects 25 × 192 | 5.59% / 6.52% | 7.16% / 5.29% | Yes, narrowly at four jobs |
| [Bare GPU objects](bare/table.txt) 25 × 16 | 6.30% / 7.30% | 7.37% / 9.20% | Yes |
| Bare GPU objects 25 × 192 | 6.36% / 5.57% | 4.41% / 6.42% | **No** |
| Bare, uneven 25-object control | 2.44% / 3.62% | 2.30% / 3.09% | Yes |

The two-worker and four-worker comparisons on the larger bare case each missed one order. Guest 1 at four jobs gave 3.62% ABBA against 3.98% absolute same-code movement. Guest 2 at two jobs gave 2.98% against 3.99%. No replicated claim for that case. The larger host case in guest 2 at four jobs passed BAAB by only 3.10% versus 2.93%, sensitive to dropping one quartet. At one job neither primary result showed a clear change. No control lost beyond its threshold in both orders.

**Costs.** Total CPU was within 1.4% of the parent on the primary inputs at two and four jobs. On two tiny objects it rose by 8–13%. There is an extra speculative symbol read on failures before the symbol check. A failed command may retain its error output until validation finishes. Two linked reports may be live at once. At four jobs the 25 × 192 host case added about 9 kB of traced Python peak allocations. A deliberate [memory stress](memory.py) with a 32 MiB metadata string held while processing an 8 MiB symbol report raised traced peak from 32 to 51 MiB. Less than 10 KiB remained traced when the first object was requested in that example. This is Python allocation tracing, excluding the subprocesses and prebuilt mock inputs. [Raw bytes](memory.jsonl) give peak and usage at the first object read, parent then candidate.

**Comparability.** Same input files and toolchain for both arms within a guest. All host source hashes and report digests agreed across guests but 52 of 54 host object hashes and all four host ELF hashes differed. All bare source, object, binary, resource and symbol report digests agreed. No cross-guest timing ratios. The mixed control matches only the 25 objects and 23,152 records in the upstream test.

## Method and replay

For each setting, AA compares the parent with itself and AB tests the candidate. The final digit gives the job count in both arms. Six ABBA and six BAAB quartets per pair and fixture, rotating pair position, reversed initial order and rotation in the second guest. Measure wall, caller CPU and child CPU in nanoseconds. Compute 100 × (1 − B sum / A sum) per quartet, then take medians. For total CPU add parent and child before division. Positive numbers in the tables indicate savings. Ams and Bms are separate medians of the two-call means. Each order median must exceed 1% and both absolute AA order medians at the matching input, worker count and guest. Traced memory samples follow all timing.

The [pilot](pilot/table.txt) compared A, B, C (one-pass counter, no overlap) and D (overlap capture only, keep the full report until validation). CB directly compares C with B, giving 10.35% and 7.43% median savings on the two host targets. The pilot had five ABBA and five BAAB quartets per pair and an AA control, with no separate CC control. Use the subsequent matched AA / AB confirmations for the main comparison.

From this directory, the following checks need Python only.

```sh
python3 -IBS check_overlap.py host
python3 -IBS memory.py host
python3 -IBS pilot/score.py pilot/first.jsonl
for d in host bare
do
    python3 -IBS "$d/score.py" "$d/first.jsonl" "$d/second.jsonl"
done
```

`python3 -IBS sources.py parent/warp-quick.py candidate/warp-quick.py` compares the exact five isolated helpers with the two source revisions. A and B are identical across input families. The threaded mock checks passed on CPython 3.10–3.14. They force both completion orders and exercise serial execution, priority of earlier failures, duplicate and missing symbols and pool cleanup.

On Linux with four CPUs, a C++ compiler and the CUDA 13 toolkit on PATH, use `host` or `bare` for fresh timing. Use a new guest per schedule for comparable conditions.

```sh
python3 -IBS host/repeat.py > first-new.jsonl
python3 -IBS host/repeat.py --reverse > second-new.jsonl
python3 -IBS host/score.py first-new.jsonl second-new.jsonl
```
