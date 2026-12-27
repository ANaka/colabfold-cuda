"""Replay warm paired wall time and peak RSS decisions using only standard Python."""
from hashlib import sha256
import json
from pathlib import Path
import sys

EXPECTED = "552b53b487715b9e505145a304a75b3dced766806d1247a0abeec2530c6099b2"
TAGS = ("top", "joint", "unique", "seq", "contiguous", "equal", "late")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def evaluate(case):
    tag = case["tag"]
    order = "AB" + ("ABBA" if tag == "seq" else "ABBABAAB")
    samples = case["measurements"]
    require(case["order"] == order and len(samples) == len(order), f"{tag} schedule")
    require(all(len(row) == 2 and all(type(n) is int and n > 0 for n in row)
                for row in samples), f"{tag} invalid measurement")
    # The archive has only completed sets. Reject any that should have stopped early.
    bound = 105 if tag in ("joint", "unique", "seq") else 99
    require(100 * samples[3][0] <= bound * samples[2][0], f"{tag} first-pair stop")

    paired = [dict(zip(order[i:i+2], samples[i:i+2])) for i in range(2, len(order), 2)]
    ranges = {}
    for arm in "AB":
        t = [p[arm][0] for p in paired]
        ranges[arm] = max(t) - min(t)
    speed = regression = memory = True
    pairs = []
    for pair in paired:
        (a, x), (b, y) = pair["A"], pair["B"]
        speed &= 100*(a-b) >= a and a-b > max(ranges.values())
        regression &= 100*(b-a) > a and b-a > max(ranges.values())
        memory &= 100*(x-y) >= 15*x
        pairs.append(dict(saved_ns=a-b, saved_kib=x-y, wall_pct=100*(a-b)/a, rss_pct=100*(x-y)/x))
    return dict(ranges_ns=ranges, pairs=pairs, speed=speed, regression=regression, memory=memory)


def replay(raw):
    require(sha256(raw).hexdigest() == EXPECTED, "evidence digest mismatch")
    cases = json.loads(raw)["reports"]
    require(tuple(c["tag"] for c in cases) == TAGS, "report order")
    return {c["tag"]: evaluate(c) for c in cases}


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--json"]):
        raise SystemExit("Usage: python3 -IB replay.py [--json]")
    try:
        results = replay(Path(__file__).with_name("evidence.json").read_bytes())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"Invalid evidence: {exc}")
    if sys.argv[1:]:
        print(json.dumps(results, indent=2))
    else:
        print("Paired savings in percent. Positive values favor B.")
        for tag, r in results.items():
            wall = "PASS" if r["speed"] else "LOSS" if r["regression"] else "UNRESOLVED"
            peak = "PASS" if r["memory"] else "BELOW 15%"
            times = [p["wall_pct"] for p in r["pairs"]]
            rss = [p["rss_pct"] for p in r["pairs"]]
            print(f"{tag:10}  wall {min(times):+7.3f} to {max(times):+7.3f} {wall:10}"
                  f"  RSS {min(rss):+7.3f} to {max(rss):+7.3f} {peak}")
