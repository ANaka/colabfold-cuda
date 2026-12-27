"""Descriptive duration accounting, separate from the frozen timing criterion.

Run python3 -IB durations.py beside replay.py. All times are in ns. Means
permit an additive partition. Counts within a launch are nested observations.
"""
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import replay

# k is the number of completed steps before the gap. No gap follows step 256.
C = set(range(4, 256, 8))
R = set(range(8, 256, 8))
OTHER = set(range(1, 256)) - C - R
TERMS = ("gap_C", "gap_R", "gap_other", "bracket_C", "bracket_R_final", "start_to_pre")


def groups(raw):
    """The two official readers have already validated the exact stdout bytes."""
    lines = iter(raw.decode("ascii").splitlines())
    next(lines)
    result = [{} for _ in range(16)]
    for run in range(80):
        header = dict(t.split("=") for t in next(lines).split()[1:])
        steps = [list(map(int, next(lines).split()[2:5])) for _ in range(256)]
        # End of row k-1 to start of row k. Keep the preceding bracket separate.
        gap = [0] + [y[0]-x[2] for x, y in zip(steps, steps[1:])]
        bracket = [0] + [end-pre for start, pre, end in steps]
        event = int(header["event_ns"])
        span = steps[-1][2] - steps[0][0]
        row = dict(gap_C=sum(gap[k] for k in C), gap_R=sum(gap[k] for k in R),
                   gap_other=sum(gap[k] for k in OTHER),
                   bracket_C=sum(bracket[k] for k in C),
                   bracket_R_final=sum(bracket[k] for k in R | {256}),
                   start_to_pre=sum(pre-start for start, pre, end in steps),
                   device=span, event=event, residual=event-span)
        replay.check(sum(row[k] for k in TERMS) == span, "span accounting")
        for k in C | R:
            row[k] = gap[k]
            row["local", k] = 2*gap[k] - gap[k-1] - gap[k+1]  # doubled, for signs
        if run >= 16:
            result[run//4-4][header["arm"]] = row
    return result


def contrast(group, key):
    return ((group["W4"][key] - group["F4"][key]) -
            (group["W8"][key] - group["F8"][key]))


def describe(label, rows):
    print(f"\n{label}  groups={len(rows)}")
    for key in TERMS + ("device", "residual", "event"):
        values = [contrast(g, key) for g in rows]
        print(f"  {key:17} mean {mean(values):10.2f}  range {min(values):7} to {max(values):7}")
    device = [contrast(g, "device") for g in rows]
    print("  Device means by Williams row", *(mean(device[i::4]) for i in range(4)))
    for key in ("device", "event"):
        flat = [g["F4"][key] - g["F8"][key] for g in rows]
        print(f"  F4-F8 {key} mean {mean(flat):.2f}  range {min(flat)} to {max(flat)}"
              f"  positive {sum(x>0 for x in flat)}/{len(flat)}")
    for name, indices in (("C", C), ("R", R)):
        means = [mean(g["W"+u]["gap_"+name]-g["F"+u]["gap_"+name] for g in rows)
                 / len(indices) for u in ("4", "8")]
        raw = sum(contrast(g, k)>0 for g in rows for k in indices)
        local = sum(contrast(g, ("local", k))>0 for g in rows for k in indices)
        print(f"  {name} mean ns/gap W4-F4 {means[0]:.2f}  W8-F8 {means[1]:.2f}"
              f"  positive raw {raw}, neighbor-adjusted {local} of {len(rows)*len(indices)}")
    i = max(range(len(rows)), key=lambda j: contrast(rows[j], "residual"))
    process = f"process {i//16} " if len(rows)>16 else ""
    print(f"  Max residual contrast at {process}group {i%16}"
          f"  event {contrast(rows[i], 'event')}  device {device[i]}")


def main():
    reports = replay.replay()  # input hashes, capture hashes, schedule, witnesses, both readers
    captures = json.loads((ROOT/"manifest.json").read_bytes())["captures"]
    data = {}
    for device, report in reports.items():
        series = []
        for (raw, rc), verified in zip(replay.records(device, captures), report["processes"], strict=True):
            replay.check(type(rc) is int and rc == 0, "process status")
            replay.verify(raw, verified["sha256"], device)
            series.append(groups(raw))
        data[device] = series
    print("Descriptive ns, (W4-F4) - (W8-F8), separate from the frozen decision.")
    print("C switched, R retained. Counts are nested. Residual = event - device.")
    for device, series in data.items():
        for i, rows in enumerate(series):
            describe(f"{device}-{i}", rows)
        if len(series)>1:
            describe(f"{device} pooled", [g for rows in series for g in rows])


if __name__ == "__main__":
    main()
