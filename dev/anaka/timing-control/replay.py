"""Replay relative event timings from the same-work control. Standard library only."""
from fractions import Fraction
import gzip
import hashlib
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ORDER = "CFFCFCCF"
DURATION = 19_000_000
EVENT = re.compile(r"(?:0|[1-9][0-9]{0,8})(?:\.[0-9]{1,12})?(?:e[+-]?[0-9]{1,2})?")
COLUMNS = ("forward", "reverse", "ordered", "pool4", "both4", "mirror8", "strict8")


def parse(data):
    lines = data.decode("ascii").splitlines()
    if len(lines) < 4 or lines[0] != f"RUN {ORDER} 4 {len(lines)-2}":
        raise ValueError("missing or incorrect schedule or cycle count")
    if lines[-1] != "PASS copy=134217728B fma=4194304":
        raise ValueError("missing output validation")
    times = {"C": [], "F": []}
    bounds = []
    previous = 0
    for line_no, line in enumerate(lines[1:-1], 2):
        tag, start, end, *events = line.split()
        if tag != "T" or not start.isdecimal() or not end.isdecimal():
            raise ValueError(f"bad cycle at line {line_no}")
        start, end = int(start), int(end)
        if not (previous <= start < end and previous < DURATION):
            raise ValueError(f"bad cycle boundaries at line {line_no}")
        previous = end
        bounds.append((start, end))
        if len(events) != 8 or not all(EVENT.fullmatch(v) for v in events):
            raise ValueError(f"bad event fields at line {line_no}")
        slots = list(map(Fraction, events))
        if min(slots) < Fraction("1e-45") or max(slots) > Fraction("3.40282347e38"):
            raise ValueError(f"out-of-range duration at line {line_no}")
        for key in times:
            # Four event intervals of four launches, milliseconds to microseconds.
            times[key].append(sum(t for t, k in zip(slots, ORDER) if k == key) * 1000 / 16)
    seconds = [(start + end) // 2_000_000 for start, end in bounds]
    if previous < DURATION or not set(range(19)).issubset(seconds):
        raise ValueError("missing measurement seconds")
    return times, sum(s >= 19 for s in seconds), bounds


def pairs(values):
    return list(zip(values[::2], values[1::2]))


def counts(times, scale):
    fixed = pairs(times)
    # AB BA | BA AB. Put A first in every comparison.
    ordered = [p if i % 4 in (0, 3) else p[::-1] for i, p in enumerate(fixed)]
    fours = pairs(ordered)
    # Exact comparisons of decimal inputs. scale=102 divides every B by 1.02.
    def hit(pair):
        a, b = pair
        return scale * a >= 101 * b

    pooled = [(a+c, b+d) for (a, b), (c, d) in fours]
    mirrored = [(i, a/b, c/d) for i, ((a,b), (c,d)) in enumerate(pairs(pooled))
                if hit((a,b)) and hit((c,d))]
    both = [hit(p) and hit(q) for p, q in fours]
    totals = (sum(map(hit, fixed)), sum(hit(p[::-1]) for p in fixed), sum(map(hit, ordered)),
              sum(map(hit, pooled)), sum(both), len(mirrored), sum(map(all, pairs(both))))
    return totals, mirrored


def report(name, data):
    times, tail, bounds = parse(data)
    details = []
    n = len(times["C"])
    text = [f"{name}  {n} cycles, {tail} midpoint(s) at or beyond 19 s",
            "unused cycles  " + "  ".join(f"width {k} = {n%k}" for k in (2, 4, 8)),
            "work  scenario        " + " ".join(f"{k:>11}" for k in COLUMNS)]
    sizes = (n//2,)*3 + (n//4,)*2 + (n//8,)*2
    for work, values in times.items():
        for label, scale in (("observed", 100), ("what-if 1.02", 102)):
            totals, mirrored = counts(values, scale)
            cells = [f"{h}/{m}" for h, m in zip(totals, sizes)]
            if scale == 100:
                for i, first, second in mirrored:
                    start, end = bounds[8*i][0], bounds[8*i+7][1]
                    details.append(f"{work} mirror8 group {i}, cycles {8*i}-{8*i+7}, "
                                   f"{start/1e6:.6f}-{end/1e6:.6f} s, "
                                   f"ABBA {float(first):.8f}, BAAB {float(second):.8f}")
            text.append(f"{work:6}{label:16}" + " ".join(f"{s:>11}" for s in cells))
    return "\n".join(text + details)


def read(path, expected):
    raw = path.read_bytes()
    if path in expected and hashlib.sha256(raw).hexdigest() != expected[path]:
        raise ValueError(f"checksum mismatch for {path.name}")
    return report(path.name, gzip.decompress(raw) if path.suffix == ".gz" else raw)


if __name__ == "__main__":
    try:
        pins = {}
        for line in (HERE/"SHA256SUMS").read_text().splitlines():
            digest, filename = line.split()
            pins[HERE/filename] = digest
        paths = [Path(p).resolve() for p in sys.argv[1:]] or list(pins)
        if not paths:
            raise ValueError("no traces")
        print("\n\n".join(read(path, pins) for path in paths))
    except (ValueError, OSError, EOFError) as exc:
        sys.exit(f"invalid trace. {exc}")
