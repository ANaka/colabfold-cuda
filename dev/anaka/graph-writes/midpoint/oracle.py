"""Offline reader for MIDPOINT v=1. See PLAN.md. Exit zero denotes valid data only."""
import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import re


ARMS = {"A": "W44", "B": "W84", "C": "W88", "D": "F88"}
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")
# Zero-based gap indexes. The center after step 4 is index 3.
CENTERS = {"C": range(3, 255, 8), "R": range(7, 255, 8)}
COMPONENTS = ("W44-W84", "W84-W88")
CONTRASTS = (*COMPONENTS, "W44-W88")
CREATION = {"T4": ("forward",), "H100": ("forward", "reverse", "reverse", "forward")}
CARDS = {"T4": ("75", "40", "Tesla T4"), "H100": ("90", "132", "NVIDIA H100 80GB HBM3")}
UINT = r"(0|[1-9][0-9]{0,19})"
HEADER = re.compile(r"MIDPOINT v=1 runtime="+UINT+" driver="+UINT+" cc="+UINT+" sms="+UINT+
                    r" groups=16 warm=16 steps=256 creation=(forward|reverse) gpu=([ -~]+)")
ROW = re.compile("D " + " ".join([UINT] * 6))
FOOTER = "PASS launches=80 steps=20480 kernels=40960"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def geometry():
    c, r = map(set, CENTERS.values())
    edges = set(range(255))
    adjacent = {i+d for i in c | r for d in (-1, 1)}
    require(len(c) == 32 and len(r) == 31 and len(adjacent) == 126, "edge counts")
    require(c | r == {i for i in edges if (i+1) % 4 == 0} and
            r == {i for i in edges if (i+1) % 8 == 0} and
            adjacent <= edges - (c | r), "edge definitions")
    require(all(ORDER[i+2] == ORDER[i][::-1] for i in (0, 1)), "mirror rows")
    require(len({s[i:i+2] for s in ORDER for i in range(3)}) == 12, "carryover balance")
    require(all(set(s) == set(ARMS) for s in (*ORDER, *zip(*ORDER))), "order balance")


def launch(lines, run):
    x, prior = 1, 0
    gaps, brackets = [], []
    for i in range(256):
        row = ROW.fullmatch(next(lines))
        where = f"run {run}, step {i}"
        require(row, "row syntax at " + where)
        index, start, pre, end, a, b = map(int, row.groups())
        require(index == i and (i or start == 0) and prior <= start <= pre <= end < 2**64,
                "index or timestamps at " + where)
        require((i+1) % 4 == 0 or pre == end, "unexpected bracket at " + where)
        for observed in (a, b):
            x = (1664525*x + 1013904223) % 2**32
            require(observed == x, "unsigned recurrence at " + where)
        if i:
            gaps.append(start-prior)
        brackets.append(end-pre)
        prior = end
    require(prior and x == 2839073281 and len(gaps) == 255, f"span or state in run {run}")
    metrics = {"span": prior, "bracket64": Q(sum(brackets[3::4]), 64)}
    for position, indices in CENTERS.items():
        n = len(indices)
        gap = Q(sum(gaps[i] for i in indices), n)
        neighbors = Q(sum(gaps[i-1]+gaps[i+1] for i in indices), 2*n)
        bracket = Q(sum(brackets[i] for i in indices), n)
        # The pre and end timestamps match at both adjacent positions.
        metrics.update({position+"_gap": gap, position+"_neighbors": neighbors,
                        position+"_adjusted": gap-neighbors, position+"_bracket": bracket,
                        position+"_inclusive": gap+bracket-neighbors})
    return metrics


def parse(data, device):
    text = data.decode("ascii")
    require(text.endswith("\n") and "\r" not in text and text.count("\n") == 20562,
            "expected 20,562 LF-terminated lines")
    lines = iter(text[:-1].split("\n"))
    header = next(lines)
    m = HEADER.fullmatch(header)
    require(m and all(10000 <= int(v) < 100000 for v in m.groups()[:2]), "invalid header")
    require((m[3], m[4], m[6]) == CARDS[device], "unexpected device")
    require(m[5] in CREATION[device], "unsupported creation order")
    measured = {}
    for run in range(80):
        group, pos = run//4-4, run % 4
        arm = ARMS[ORDER[group % 4][pos]]
        prefix = f"RUN id={run} group={group} pos={pos} arm={arm} event_ns="
        line = next(lines)
        event = line[len(prefix):]
        require(line.startswith(prefix) and re.fullmatch(UINT, event) and 0 < int(event) < 2**64,
                f"schedule or event in run {run}")
        row = launch(lines, run)
        if group >= 0:
            measured.setdefault(group, {})[arm] = dict(row, event=int(event))
    require(next(lines) == FOOTER and next(lines, None) is None, "invalid footer")
    return header, measured


def means(rows):
    return {key: Q(sum(r[key] for r in rows), len(rows)) for key in rows[0]}


def subtract(arms, contrast):
    left, right = contrast.split("-")
    return {k: v-arms[right][k] for k, v in arms[left].items()}


def retained(arms):
    values = {key: subtract(arms, key)["R_gap"] for key in CONTRASTS}
    require(values["W44-W84"] + values["W84-W88"] == values["W44-W88"], "nonadditive")
    # Exact numerators also allow checking the identity in the JSON output.
    totals = {arm: m["R_gap"]*62 for arm, m in arms.items()}
    require(all(v.denominator == 1 for v in totals.values()), "noninteger retained sum")
    return {"sums_62_ns": {k: int(v) for k, v in totals.items()},
            "arm_means_ns": {k: m["R_gap"] for k, m in arms.items()},
            "contrasts_ns": values}


def direction(signs):
    if signs.count("+") >= 7:
        return "positive"
    if signs.count("-") >= 7:
        return "negative"
    return "unresolved"


def score(groups):
    blocks, paired = [], []
    for base in range(0, 16, 4):
        for i in (base, base+1):
            arms = {a: means([groups[i][a], groups[i+2][a]]) for a in ARMS.values()}
            blocks.append(dict(groups=[i, i+2], **retained(arms)))
            paired.append(arms)

    def sign(x):
        return "+" if x > 0 else "-" if x < 0 else "0"
    signs = {k: "".join(sign(b["contrasts_ns"][k]) for b in blocks) for k in CONTRASTS}
    controls = {a: means([b[a] for b in paired]) for a in ARMS.values()}
    for key in (*CONTRASTS, "W88-F88"):
        controls[key] = means([subtract(b, key) for b in paired])
    return dict(blocks=blocks, signs=signs, directions={k: direction(signs[k]) for k in COMPONENTS},
                means_ns=means([b["contrasts_ns"] for b in blocks]), controls_ns=controls)


def series(records, card):
    """Score ordered (raw stdout bytes, integer return code) pairs."""
    geometry()
    device, records = card.upper(), list(records)
    require(device in CREATION and len(records) == len(CREATION[device]), "wrong device or process count")
    processes, headers, seen = [], set(), set()
    for i, (data, rc) in enumerate(records):
        require(type(rc) is int and rc == 0, f"bad exit status at process {i}")
        require(isinstance(data, bytes), "expected stdout bytes")
        digest = sha256(data.partition(b"\n")[2]).digest()
        require(digest not in seen, f"duplicate output at process {i}")
        seen.add(digest)
        header, groups = parse(data, device)
        creation = HEADER.fullmatch(header)[5]
        require(creation == CREATION[device][i], f"creation order at process {i}")
        headers.add(header.replace(" creation="+creation, ""))
        processes.append(dict(index=i, creation=creation, header=header,
                              sha256=sha256(data).hexdigest(), **score(groups)))
    require(len(headers) == 1, "different hardware or software headers")
    directions = {}
    for key in COMPONENTS:
        labels = {p["directions"][key] for p in processes}
        directions[key] = labels.pop() if len(labels) == 1 else "unresolved"
    return dict(device=device, directions=directions, processes=processes)


def evaluate(files, device):
    """For files whose successful exit statuses have already been confirmed."""
    return series(((path.read_bytes(), 0) for path in files), device)


def summary(report):
    for proc in report["processes"]:
        print(report["device"], proc["index"], proc["creation"])
        for k in CONTRASTS:
            label = proc["directions"].get(k, "descriptive")
            print(f"  {k} {proc['signs'][k]} {float(proc['means_ns'][k]):.3f} ns {label}")
    for k, label in report["directions"].items():
        print(report["device"], k, label)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True, choices=tuple(CREATION))
    p.add_argument("files", type=Path, nargs="+", help="successful captures in execution order")
    p.add_argument("--summary", action="store_true", help="show primary means, signs and directions")
    args = p.parse_args()
    try:
        result = evaluate(args.files, args.device)
        if args.summary:
            summary(result)
        else:
            print(json.dumps(result, default=float, indent=2))
    except (OSError, ValueError) as e:
        p.exit(2, f"inconclusive data: {e}\n")
