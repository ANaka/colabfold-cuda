"""Post hoc linear-drift control suggested by KITE, issue 5 comment 8109580621.

Run python3 -IB drift.py beside replay.py. Each launch contributes the median
of 31 overlapping triples. Only mirrored blocks are replication units here.
The separate changed/retained estimates and frozen decision remain in replay.py.
"""
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import replay


def score(gaps):
    # gaps[k] follows step k (numbered 1..256). The endpoints 4 and 252
    # each occur once. Other changed positions enter two neighboring triples.
    local = {k: gaps[k] - Fraction(gaps[k-1] + gaps[k+1], 2) for k in range(4, 256, 4)}
    return median((local[k-4] + local[k+4])/2 - local[k] for k in range(8, 256, 8))


def mirrored(raw):
    # Both published readers have verified all rows, including warm launches.
    lines = iter(raw.decode("ascii").splitlines())
    next(lines)
    groups = [{} for _ in range(16)]
    for run in range(80):
        header = dict(field.split("=") for field in next(lines).split()[1:])
        rows = [next(lines).split() for _ in range(256)]
        if run >= 16:
            gaps = {k: int(rows[k][2]) - int(rows[k-1][4]) for k in range(1, 256)}
            groups[run//4-4][header["arm"]] = score(gaps)
    for base in range(0, 16, 4):
        for i in (base, base+1):
            arm = {a: (groups[i][a]+groups[i+2][a])/2 for a in ("W4","W8","F4","F8")}
            w, f = arm["W4"]-arm["W8"], arm["F4"]-arm["F8"]
            yield i, i+2, (w, f, w-f)


def display(values):
    # All denominators divide 16, including the median of eight block values.
    return "".join(f"{float(value):13.4f}" for value in values)


def main():
    reports = replay.replay()
    files = json.loads((ROOT/"manifest.json").read_bytes())["captures"]
    results = {}
    for device, report in reports.items():
        data = replay.records(device, files)
        for (raw, rc), process in zip(data, report["processes"], strict=True):
            replay.check(type(rc) is int and rc == 0, "process status")
            replay.verify(raw, process["sha256"], device)
            results[f"{device}-{process['index']}"] = list(mirrored(raw))
    print("Post hoc drift control (ns). Last column = (W4-W8) - (F4-F8) within each block.")
    print("Overlapping triples. Report medians of eight mirrored blocks per process.")
    for label, blocks in results.items():
        print(f"\n{label}     groups       W4-W8        F4-F8   difference")
        for j, (a,b,values) in enumerate(blocks):
            print(f"block {j}    {a:2},{b:2}" + display(values))
        columns = zip(*(values for a,b,values in blocks))
        print("median          " + display(map(median, columns)))


if __name__ == "__main__":
    main()
