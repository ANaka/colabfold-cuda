"""Recalculate whole-call ratios from times.csv using only the Python standard library."""
import csv
from decimal import Decimal as D
from pathlib import Path
from statistics import mean


def compare(rows, n):
    rows = [r for r in rows if int(r["length"]) == n]
    arms = "S" + "P" * 16 + "PBBPBPPB"
    phases = ["stock"] + ["control"] * 16 + ["primary"] * 8
    if len(rows) != 3 * len(arms):
        raise ValueError("entry count")
    scores = []
    processes = []
    for j, (arm, phase) in enumerate(zip(arms, phases)):
        group = rows[3*j:3*j+3]
        process, = {int(r["process"]) for r in group}
        processes.append(process)
        if [(int(r["call"]), r["arm"], r["phase"]) for r in group] != [
            (i, arm, phase) for i in (1, 2, 3)
        ]:
            raise ValueError("unexpected schedule")
        scores.append(mean(D(r["total_ms"]) for r in group[1:]))
    if sorted(set(processes)) != processes or min(scores) <= 0:
        raise ValueError("invalid process order or timing")

    def ratio(i):
        a, b, c, d = scores[i:i+4]
        return (a + d) / (b + c)

    noise = max(max(ratio(i), 1 / ratio(i)) for i in range(1, 17, 4))
    abba, baab = ratio(17), 1 / ratio(21)
    speed = (abba * baab).sqrt()
    print(f"{n} stock {scores[0]} ms")
    for arm in "PB":
        value = mean(t for t, a in zip(scores[17:], arms[17:]) if a == arm)
        print(f"{n} {arm} {value} ms")
    print(f"{n} PBBP {abba:.8f} BPPB {baab:.8f} blend {speed:.8f} noise {noise:.8f}")
    if n == 400:
        return min(abba, baab) > 1 and speed >= D("1.01") and speed > noise
    return speed >= 1 and min(abba, baab) >= 1 / noise


if __name__ == "__main__":
    with Path(__file__).with_name("times.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 150 or len({r["process"] for r in rows}) != 50:
        raise ValueError("expected 50 uninstrumented processes")
    results = [compare(rows, n) for n in (200, 400)]
    print("advance" if all(results) else "stop")
