"""Offline arithmetic and fixture checks. No compiler or driver required."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

PIN = "930a61272110e97c489ea58922827f638d05524f29dec0ad565ef05b72f80b02"
ORDER = "ABBABAAB"
TRIALS = (("o33", "o16"), ("o34", "o37"), ("o35", "o38"))
SETS = dict(cycle892=(5221, 892), unique=(5221, 5221), cycle1025=(5221, 1025), single=(1, 1))
EDGE = dict(short=(1023, 1), threshold=(1024, 1023), late=(2048, 1024))


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def fixture(n, period):
    lines, expected = [], []
    for i in range(n):
        x = i % period
        reg, shared = 32 + x % 64, 4096 + 128 * (x // 64)
        c0, c2 = 512 + 16 * (x % 8), 8 + 4 * (x % 4)
        name = f"row_{n-i:05d}"
        lines.append(f"Function {name}:\n    REG:{reg} STACK:0 SHARED:{shared} LOCAL:0 "
                     f"CONSTANT[2]:{c2} CONSTANT[0]:{c0}\n")
        expected.append([name, [reg, 0, shared, 0, c0, c2]])
    return "".join(lines), digest(expected)


def positive(values, n):
    check(len(values) == n and all(type(x) is int and x > 0 for x in values), "invalid times")


def score(ns, calls, checker=False):
    stop = checker and 100 * ns[1] > 99 * ns[0]
    positive(ns, 2 if stop else 8)
    arms = {a: [v for tag, v in zip(ORDER, ns) if tag == a] for a in "AB"}
    spread = {} if stop else {a: max(v)-min(v) for a, v in arms.items()}
    pairs = []
    for a, b in zip(arms["A"], arms["B"]):
        d = a - b
        pairs.append(dict(A_ns=a, B_ns=b, saved_ns=d, pct=100*d/a, one_percent=100*d >= a,
                          beats_ranges=None if stop else d > max(spread.values())))
    if stop:
        verdict = "STOP"
    elif all(p["one_percent"] and p["beats_ranges"] for p in pairs):
        verdict = "PASS"
    elif checker:
        verdict = "NO PROMOTION"
    elif all(-100*p["saved_ns"] > p["A_ns"] and -p["saved_ns"] > max(spread.values()) for p in pairs):
        verdict = "LOSS"
    else:
        verdict = "UNRESOLVED"
    return dict(decision=verdict, ranges_ns=spread, pairs=pairs, calls_per_sample=calls,
                per_call_ns={a: [x/calls for x in v] for a, v in arms.items()},
                reduction_pct=100*(1-sum(arms["B"])/sum(arms["A"])))


def parser(key, row):
    controls, result = row["preflight"], {}
    shape = dict(SETS, **EDGE) if key == "o34" else SETS
    check(controls["sets"].keys() == shape.keys() and row["samples"].keys() == SETS.keys(), "inputs")
    for tag, (n, period) in shape.items():
        raw, expected = fixture(n, period)
        info = controls["sets"][tag]
        check(info["input"] == sha256(raw.encode()).hexdigest() and info["output"] == expected, tag)
        if tag == "cycle892":
            bad = raw.rstrip() + " REG:1\n"
            error = "Incomplete or ambiguous cuobjdump resource row: " + bad.splitlines()[-1].strip()
            check(controls["bad_input"] == sha256(bad.encode()).hexdigest() and
                  controls["error"] == sha256(error.encode()).hexdigest(), "error control")
        if key == "o34":
            use = n >= 1024 and period < 1024
            check(info["calls"] == dict(A=dict(caches=0, parses=n),
                                        B=dict(caches=int(use), parses=period if use else n)), "adaptive calls")
        else:
            b = period if key == "o33" and period <= 1024 else n
            check(info["parses"] == dict(A=n, B=b), "parse count")
        if tag in SETS:
            samples = row["samples"][tag]
            count, width = (250, 100) if tag == "single" else (16, 1)
            check(len(samples) == 10, "sample count")
            for batches in samples:
                positive(batches, count)
            result[tag] = score([sum(x) for x in samples[2:]], count*width)
    return result


def checker(row):
    positive(row["control_ns"], 5)
    order = row["order"]
    check(order in ("AB", ORDER) and len(row["sweep_ns"]) == len(order), "checker order")
    base = [row["slot"], row["cache"]]
    direct = base + [row["direct"], row["ordered"]]
    negative = base + [row["negative"]]
    sweep = base + [row["sweep"], row["ordered"]]
    check(digest([base, direct, direct, negative, negative] + [sweep]*len(order)) == row["checks"],
          "checker evidence")
    return score(row["sweep_ns"], 1, checker=True)


def replay():
    raw = gzip.decompress(Path(__file__).with_name("evidence.json.gz").read_bytes())
    check(sha256(raw).hexdigest() == PIN, "evidence digest")
    data = json.loads(raw)
    p, w = data["parser"], data["checker"]
    check(len({x["A"] for x in p.values()}) == 1 and len({x["B"] for x in p.values()}) == 3,
          "driver comparisons")
    results = {}
    for k, j in TRIALS:
        check(all(p[k][a] == w[j][a] for a in ("A", "B", "parser_pair")), "driver mismatch")
        for tag, value in parser(k, p[k]).items():
            results[k + " " + tag] = value
        results[j + " checker"] = checker(w[j])
    check(w["o39"]["parser_pair"] == w["o37"]["parser_pair"] and
          all(w["o39"][a] != w["o37"][a] for a in "AB"), "wrong confirmation drivers")
    results["o39 checker"] = checker(w["o39"])
    return results


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--json"]):
        raise SystemExit("Usage: python3 -IB replay.py [--json]")
    try:
        results = replay()
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError) as exc:
        raise SystemExit(f"Invalid evidence: {exc}")
    if sys.argv[1:]:
        print(json.dumps(results, indent=2))
    else:
        for name, result in results.items():
            pairs = " ".join(f"{p['pct']:+.3f}%" for p in result["pairs"])
            print(f"{name:14s} {result['decision']:13s} {pairs}")
            if result["decision"] == "NO PROMOTION":
                print("  Within-arm ranges (ns)", result["ranges_ns"])
                print("  Pair savings (ns)", [p["saved_ns"] for p in result["pairs"]])
