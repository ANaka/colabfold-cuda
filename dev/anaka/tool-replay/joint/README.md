# Synthetic SQLite joint interval reports

Run `python3 -IB replay.py` in this directory. It needs only the standard
library and `rows.csv`. It checks all 54 recorded process results, recomputes
the two-line report for each fixture and scores the paired measurements.
It runs neither driver.

Each trial used [#585](https://github.com/sokrypton/colabfold-cuda/pull/585)
as A. In o30, B sums newly covered intervals with three generators. In o31,
B tracks the two names and their union in one pass for integer timestamps,
retaining the original calculation for floating-point inputs.

| Input | o30 wall time saved | o31 wall time saved |
|---|---:|---:|
| Dense | 22.26–23.00% | 24.16–27.49% |
| Sparse | −0.75%, stopped | 1.46–4.69%, inconclusive |
| Unequal | 22.55–23.41% | 24.06–25.50% |

Figures are the minimum and maximum paired `100 × (A − B) / A` for each
separate run. Sparse o31 saved as little as 7.36 ms, below the 20.78 ms
within-B range. No complete set met the peak-memory criterion.
These results measure CPU report generation on synthetic integer data.
They do not measure the profiled operations or compare the two alternatives
head to head.

## Protocol and checks

Linux aarch64, Python 3.12.3, SQLite 3.45.1. Each fresh process ran the
whole CLI with `-B -s`, C locale and Python hash seed 0. Runs 0 and 1 were
A and B warmups. Scored runs followed ABBA BAAB, stopping only that set
if the first pair saved less than 1%. A win required each pair to save at
least 1% and the smallest saving in ns to exceed both within-arm ranges.
Peak RSS from wait4 had to fall at least 15% in every pair of a complete set.

The CSV retains trial, fixture, position, arm, elapsed ns, peak KiB and exit
status. `replay.py` stores SHA-256 values once per driver and per fixture.
It checks the digest of the original measurement fields expanded with the
driver, SQLite and output hashes in that order. An independent one-byte-per-ns
coverage map of a repeating 32-block cycle reconstructs each report hash.
The byte hashes identify the recorded files. No driver copies are included.

## Fixture recipe

The generator `intervals(tag)` yields 400,000 rows per set. Dense uses only
IDs 3 and 5. Sparse keeps these IDs in one of every 32 blocks, giving 12,500
matches. Unequal has 325,000 and 75,000 matches with repeats, nesting, zero
duration and idle gaps. All sets extend the outer endpoints beyond the window.
For an empty SQLite connection `db` and tag `dense`, `sparse` or `unequal`, use
the following insertion order. SQLite file bytes can vary by version and settings.

```python
from replay import intervals
db.executescript("""create table StringIds(id integer primary key, value text);
          create table CUPTI_ACTIVITY_KIND_KERNEL(start integer, end integer, shortName integer,
          gridX integer, gridY integer, gridZ integer, deviceId integer, globalPid integer);""")
db.executemany("insert into StringIds values(?,?)",
               ((i, f"example_operation_{i:06d}_variant") for i in range(64)))
db.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?,?,?,?,?)", intervals(tag))
db.commit()
```

The arguments after the database were `--joint example_operation_000003_variant example_operation_000005_variant --window-ns 520000000000 520800000000`.
