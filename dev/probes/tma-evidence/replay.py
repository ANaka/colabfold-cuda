"""Recompute ratios from the two independent hardware-probe sessions."""
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

GRIDS = (1, 33, 132)
ENDS = (1, 2, 3, 10, 31, 32, 62, 63, 1023, 2045, 2046, 2047, 4000)
DEVICE = ["gpu", "NVIDIA H100 80GB HBM3", "132", "9", "0", "52428800"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, rounds):
    with path.open(newline="") as stream:
        rows = iter(csv.reader(stream))
        require(next(rows) == DEVICE, "unexpected hardware")
        for grid in GRIDS:
            for n in ENDS:
                require(next(rows) == ["match", str(grid), str(n), str(grid*131072)],
                        f"missing or failed verification at {grid} blocks, {n} iterations")
        samples = defaultdict(list)
        orders = defaultdict(Counter)
        for r in range(rounds):
            for j in range(len(GRIDS)):
                g = GRIDS[(r+j) % len(GRIDS)]
                sequence = ""
                for _ in "ABC":
                    label, rep, grid, arm, order, *times = next(rows)
                    require([label, rep, grid] == ["trial", str(r), str(g)], "wrong round")
                    require(arm in ("A", "B", "C") and arm not in sequence, "wrong arm")
                    require(order in ("ABBA", "BAAB"), "wrong order")
                    sequence += arm
                    t = list(map(float, times))
                    require(len(t) == 4 and all(math.isfinite(x) and 0 < x < 1000 for x in t),
                            "invalid event times")
                    # Labels in the order field represent the parent and comparator slots.
                    parent, other = [sum(x for x, slot in zip(t, order) if slot == who) / 2
                                     for who in "AB"]
                    samples[g, arm].append((order, parent, other))
                orders[g][sequence] += 1
        require(list(rows) == [["done", str(rounds)]], "extra rows or incomplete run")
    if rounds == 24:
        require(all(len(c) == 6 and set(c.values()) == {4} for c in orders.values()),
                "unbalanced comparator rotation")
    return samples


def report(path, rounds):
    samples = load(path, rounds)
    print(path.name, rounds, "quartets per comparison")
    print("blocks arm    A ms    X ms   gain %   ABBA %   BAAB %   min %   max %   X wins")
    for grid in GRIDS:
        for arm in "ABC":
            data = samples[grid, arm]
            a, x = [median(row[i] for row in data) for i in (1, 2)]
            gains = [100*(p/q-1) for _, p, q in data]
            by_order = [[100*(p/q-1) for slot, p, q in data if slot == order]
                        for order in ("ABBA", "BAAB")]
            require(all(len(vals)*2 == rounds for vals in by_order), "unbalanced orders")
            ab, ba = map(median, by_order)
            wins = sum(val > 0 for val in gains)
            print(f"{grid:6} {arm:>3} {a:7.4f} {x:7.4f} {median(gains):8.3f} {ab:8.3f}"
                  f" {ba:8.3f} {min(gains):7.3f} {max(gains):7.3f} {wins:4}/{rounds}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for name, n in [("pilot", 16), ("repeat", 24)]:
            report(Path(__file__).with_name(name + ".txt"), n)
    elif len(sys.argv) == 3:
        report(Path(sys.argv[1]), int(sys.argv[2]))
    else:
        raise SystemExit("usage: replay.py [data.txt rounds]")
