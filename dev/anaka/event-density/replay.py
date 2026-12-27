"""Read a density trace after verifying the process status separately."""
import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import re

CARDS = {"t4": ("7.5 40", "Tesla T4"), "h100": ("9.0 132", "NVIDIA H100 80GB HBM3")}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def replay(raw, card, totals=None):
    lines = raw.decode("ascii").splitlines()
    require(len(lines) == 1027 and raw.endswith(b"\n"), "incomplete trace")
    spec, name = CARDS[card]
    header = lines[0].split(" ", 5)
    require(len(header) == 6 and " ".join(header[:3]) == "GPU " + spec
            and header[-1] == name and all(re.fullmatch(r"[1-9][0-9]{4}", s)
            for s in header[3:5]), "unexpected device or versions")
    require(lines[1] == "RUN STTS ABBABAAB 32 1024 128 256 128", "wrong plan")
    result = 0
    for j in range(128):
        result = (1664525 * result + 1013904223 + j) % 2**32
    require(lines[-1] == f"PASS 1056 {1056 * 128 * 256} {result}", "missing output check")
    bins = defaultdict(list)
    last = records = 0
    for i, line in enumerate(lines[2:-1]):
        fields = line.split(" ")
        group, index = divmod(i, 8)
        kind = "S" if group % 4 in (0, 3) else "T"
        label = "A" if index in (0, 3, 5, 6) else "B"
        marks = 129 if (kind, label) == ("T", "B") else 2
        require(len(fields) == 10 and fields[:7] ==
                ["B", str(i), kind, label, str(32 + i), "128", str(marks)], f"wrong schedule at {i}")
        left, right, text = fields[7:]
        require(all(re.fullmatch(r"0|[1-9][0-9]{0,11}", v) for v in (left, right))
                and re.fullmatch(r"[0-9]{1,10}(?:\.[0-9]{1,12})?(?:e[+-]?[0-9]{1,2})?", text),
                f"malformed time at {i}")
        start, end, event = int(left), int(right), Fraction(text)
        require((i or start == 0) and last <= start < end and event > 0, f"invalid time at {i}")
        records += marks
        last = end
        order = "ABBA" if index < 4 else "BAAB"
        bins[f"{kind}/{1 + group // 64}/{order}", label].append((event, end - start))
    require(records == 34560 and len(bins) == 16, "coverage failure")
    ratios = {}
    for key, tag in bins:
        if tag == "A":
            a, b = bins[key, "A"], bins[key, "B"]
            require(len(a) == len(b) == 64, "unbalanced groups")
            if totals is not None:
                totals[key] = tuple(sum(x[j] for x in group) for group in (a, b) for j in (0, 1))
            ratios[key] = tuple(Fraction(sum(x[j] for x in b), sum(x[j] for x in a)) for j in (0, 1))
    sham, test = [[x[0] for k, x in ratios.items() if k.startswith(tag)] for tag in "ST"]
    limit = Fraction(101, 100)
    if not all(1 / limit < q < limit for q in sham):
        return ratios, "inconclusive_sham"
    if min(test) >= limit:
        return ratios, "counterexample_higher"
    if max(test) <= 1 / limit:
        return ratios, "counterexample_lower"
    return ratios, "no_clear_counterexample"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--card", choices=CARDS, default="t4")
    args = parser.parse_args()
    totals = {}
    stats, decision = replay(args.trace.read_bytes(), args.card, totals)
    print(CARDS[args.card][1], "1024 batches, 131072 measured launches, 34560 recorded events")
    print("Each row has 32 quartets with 64 batches per label. Ratios divide the sum for B by the sum for A.")
    for key, (event, host) in sorted(stats.items()):
        ae, ah, be, bh = totals[key]
        print(key, f"event {float(event):.8f} ({float(be):.9g}/{float(ae):.9g} ms)",
              f"host {float(host):.8f} ({bh}/{ah} ns)")
    print(decision)
