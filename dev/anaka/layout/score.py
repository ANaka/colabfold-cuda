"""Check and summarize one complete matrix.cu stdout file, using Python 3.9+."""

import argparse
import math
from pathlib import Path
from statistics import fmean, geometric_mean


def summarize(quartets):
    """Each row contains four elapsed times. The faster arm takes less time."""
    controls = []
    ratios = [[], []]
    baseline, trial = [], []
    for q, row in enumerate(quartets):
        outer, inner = (row[0], row[3]), (row[1], row[2])
        if q < 8:
            r = sum(outer) / sum(inner)
            controls.append(max(r, 1 / r))
            continue
        p, t = (outer, inner) if q % 2 == 0 else (inner, outer)
        baseline.extend(p)
        trial.extend(t)
        ratios[q % 2].append(sum(p) / sum(t))
    forward, reverse = map(geometric_mean, ratios)
    pooled = math.sqrt(forward * reverse)
    return dict(parent=fmean(baseline), trial=fmean(trial), forward=forward,
                reverse=reverse, pooled=pooled, noise=max(controls),
                wins=sum(r > 1 for order in ratios for r in order))


def parse(text):
    """Check marker coverage, slots, ordering and arm identifiers before reporting."""
    lines = iter(enumerate(text.splitlines(), 1))

    def take(prefix, timing=False):
        item = next(lines, None)
        if item is None:
            raise ValueError(f"missing {prefix!r}")
        lineno, line = item
        if timing:
            head, _, last = line.rpartition(" ")
            if head == prefix:
                us = float(last)
                if 1e-6 <= us <= 1e9:
                    return us
        elif line == prefix:
            return
        raise ValueError(f"unexpected line {lineno}, expected {prefix!r}")

    results = {}
    for m, shared in ((1008, 163904), (2000, 172080)):
        for bank, parts in enumerate(((3, 1), (1, 3))):
            take(f"BANK {m} {bank}")
            take(f"PASS {m} {1536*m} {768*m} 6144 {shared}")
            take(f"CYCLIC {m} 24 56623104 96")
            for part in parts:
                quartets = []
                for q in range(24):
                    pattern = "0000" if q < 8 else ("0110" if q % 2 == 0 else "1001")
                    quartets.append([
                        take(f"T {m} {part} {q} {slot} {arm}", timing=True)
                        for slot, arm in enumerate(pattern)
                    ])
                label = "A+B" if part == 3 else "A"
                results[m, bank, label] = summarize(quartets)
        take(f"DONE {m}")
    take("COMPLETE")
    if next(lines, None) is not None:
        raise ValueError("unexpected output after COMPLETE")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    try:
        rows = parse(args.log.read_text(encoding="ascii"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print("   M bank pack  base_us trial_us  PTTP%   TPPT%  pooled%  Pmax%   wins")
    for (m, bank, pack), r in rows.items():
        fields = " ".join(f"{100*(r[key]-1):7.3f}"
                          for key in ("forward", "reverse", "pooled", "noise"))
        print(f"{m:4} {bank:4} {pack:>4} {r['parent']:8.4f} {r['trial']:8.4f} "
              f"{fields}  {r['wins']:2}/16")


if __name__ == "__main__":
    main()
