# Reading completed objects while the last compiler runs

Four CPU workers, one compiler thread per object, the same generated float arithmetic and the same inspection commands in both arms. In A, the side reads wait until all compilers have finished. In B, the scheduler still submits all compiles first. A free worker can then inspect any completed side object. Both arms inspect the main object last. Nothing is linked or run. This is a standalone experiment.

| Layout | A → B, compile and side reads | Paired reduction | Including the final main read | Wins out of 8 |
|---|---:|---:|---:|---:|
| Four objects, large first | 1.752 → 1.422 s | 18.94% | 14.35% | 8 |
| Eight objects, large first | 2.985 → 2.456 s | 17.93% | 13.68% | 8 |
| Four equal objects | 0.999 → 1.000 s | −0.17% | −0.12% | 3 |
| Four objects, large last | 1.965 → 1.960 s | 0.15% | 0.23% | 6 |

When the longest compiler was first, other workers could handle all the side reads before it returned. The median time from the last compiler finishing to the scheduler returning fell from 333 and 538 ms to less than 1 ms. When the last side was the longest compile, its own read still had to wait. CPU time was very similar. The experiment did not quantify peak RSS or include front-end collection, a full link or any application.

## Replay

From this directory with Python 3.10 or newer, no GPU or CUDA needed.

```sh
python3 -IBS score.py run01a/results.jsonl run01b/results.jsonl
python3 -IBS tests/test_schedule.py schedule.py
```

Each JSONL file is one boot of a four-vCPU ARM64 Linux guest. The files include tool versions, source hashes, signatures of per-function inspection results, run order and timestamps. Each event records phase (0 compile, 1 inspect), object ordinal and relative submission, start and finish times in ns. Replay checks ordering, the four-worker limit and output signatures. The unit tests use events to force different completion and failure orders.

The two guests each measured four A/A and four A/B quartets per layout. The first order reversed on the second boot. Each quartet compares the means of the two A and two B positions by 100 × (1 − B/A). Times in the table are medians of arm means, and the percentage is the median of the paired changes. [All results](results.txt) include the four guest-by-order medians. A win requires every such median to exceed both 5% and the largest absolute A/A median for that layout and metric.

To reproduce the compiler workload, use two fresh four-vCPU Linux environments with nvcc 13.0.88, cuobjdump 13.0.85, GCC 13.3 and Python 3.12.3. In each one copy `fixture.py`, `schedule.py` and `measure.py` into a new writable folder. Write `run01a`, or `run01b` on the other boot, to `order.txt` there. From that folder run `python3 -IBS measure.py >results.jsonl`. Keep assertions enabled. Compare paired arms on the same machine. No generated program is executed.
