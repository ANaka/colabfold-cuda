"""Offline reader for DENSE v=1. See PLAN.md. Exit zero denotes valid data only."""
import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

ARMS = {"A": "F4", "B": "W4", "C": "F8", "D": "W8"}
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")
# Zero-based gap indexes. The center after step 4 is index 3.
CENTERS = {"C": range(3, 255, 8), "R": range(7, 255, 8)}
RULE = ("C4", "R4", "R8", "drop", "selective_drop")
CREATION = {"T4": ("forward",), "H100": ("forward", "reverse", "reverse", "forward")}
CARDS = {"T4": ("75", "40", "Tesla T4"), "H100": ("90", "132", "NVIDIA H100 80GB HBM3")}
UINT = r"(0|[1-9][0-9]{0,19})"
HEADER = re.compile(r"DENSE v=1 runtime="+UINT+" driver="+UINT+" cc="+UINT+" sms="+UINT+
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
        for observed in (a, b):
            x = (1664525*x + 1013904223) % 2**32
            require(observed == x, "unsigned recurrence at " + where)
        if i:
            gaps.append(start-prior)
        brackets.append(end-pre)
        prior = end
    require(prior and x == 2839073281 and len(gaps) == 255, f"span or state in run {run}")
    metrics = {"span": prior, "bracket256": median(map(Q, brackets))}
    inclusive = [g+b for g, b in zip(gaps, brackets)]
    for position, indices in CENTERS.items():
        means = [Q(gaps[i-1]+gaps[i+1], 2) for i in indices]
        excess = [gaps[i]-m for i, m in zip(indices, means)]
        for name, values in (
            ("gap", [Q(gaps[i]) for i in indices]), ("neighbors", means),
            ("adjusted", excess), ("bracket", [Q(brackets[i]) for i in indices]),
            ("inclusive", [inclusive[i]-Q(inclusive[i-1]+inclusive[i+1], 2) for i in indices]),
        ):
            metrics[position+"_"+name] = median(values)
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


def paired(groups):
    for base in range(0, 16, 4):
        for i in (base, base+1):
            yield {arm: {k: Q(v + groups[i+2][arm][k], 2) for k, v in row.items()}
                   for arm, row in groups[i].items()}


def contrasts(block, metric):
    result = {}
    for p in ("C", "R"):
        key = p+"_"+metric
        for u in ("4", "8"):
            result[p+u] = block["W"+u][key] - block["F"+u][key]
        for graph in ("W", "F"):
            result[p+"_"+graph+"_drop"] = block[graph+"4"][key] - block[graph+"8"][key]
    result["drop"] = result["C4"]-result["C8"]
    result["retained_drop"] = result["R4"]-result["R8"]
    result["selective_drop"] = result["drop"]-result["retained_drop"]
    return result


def medians(rows):
    return {k: median(r[k] for r in rows) for k in rows[0]}


def score(groups):
    blocks = list(paired(groups))
    rows = [contrasts(b, "adjusted") for b in blocks]
    joint = [all(r[k] > 0 for k in RULE) for r in rows]
    signs = {k: dict(positive=sum(r[k] > 0 for r in rows), zero=sum(r[k] == 0 for r in rows),
                     negative=sum(r[k] < 0 for r in rows)) for k in rows[0]}
    return dict(joint_positive=joint, criterion_met=sum(joint) >= 7,
                adjusted_blocks_ns=rows, adjusted_medians_ns=medians(rows), signs=signs,
                arm_medians_ns={a: medians([b[a] for b in blocks]) for a in ARMS.values()},
                descriptive_medians_ns={m: medians([contrasts(b, m) for b in blocks])
                                        for m in ("gap", "neighbors", "bracket", "inclusive")})


def evaluate(files, device):
    geometry()
    require(len(files) == len(CREATION[device]), "wrong number of processes")
    processes, headers, seen = [], set(), set()
    for i, path in enumerate(files):
        data = path.read_bytes()
        digest = sha256(data.partition(b"\n")[2]).hexdigest()
        require(digest not in seen, f"duplicate output at process {i}")
        seen.add(digest)
        header, groups = parse(data, device)
        creation = HEADER.fullmatch(header)[5]
        require(creation == CREATION[device][i], f"creation order at process {i}")
        headers.add(header.replace(" creation="+creation, ""))
        processes.append(dict(index=i, creation=creation, header=header,
                              sha256=sha256(data).hexdigest(), **score(groups)))
    require(len(headers) == 1, "different hardware or software headers")
    return dict(common_header=headers.pop(), measured_edges_per_arm=dict(gaps=4080, C=512, R=496),
                all_processes_met=all(r["criterion_met"] for r in processes), processes=processes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True, choices=("H100", "T4"))
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--summary", action="store_true", help="print primary medians and joint outcomes")
    args = p.parse_args()
    try:
        report = evaluate(args.files, args.device)
        if args.summary:
            keys = ("C4", "C8", "R4", "R8", "drop", "selective_drop")
            for proc in report["processes"]:
                values = " ".join(f"{k}={float(proc['adjusted_medians_ns'][k]):g}" for k in keys)
                mask = "".join("+" if ok else "." for ok in proc["joint_positive"])
                print(args.device, proc["index"], proc["creation"], values, "ns", mask, mask.count("+"), "/8")
            print("All processes met the rule", report["all_processes_met"])
        else:
            print(json.dumps(report, default=float, indent=2))
    except (OSError, ValueError) as e:
        p.exit(2, f"inconclusive data: {e}\n")
