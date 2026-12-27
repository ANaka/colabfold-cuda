"""Replay the published traces. Exit zero means all replay checks passed."""
import argparse
import json
from fractions import Fraction as Q
import lzma
import runpy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
SERIES = {"H100": 4, "T4": 1}
KEYS = ("C4", "C8", "R4", "R8", "drop", "selective_drop")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verify(data, digest, label):
    check(sha256(data).hexdigest() == digest, f"SHA-256 mismatch for {label}")
    return data


def records(mode, device, files):
    for i in range(SERIES[device]):
        name = f"{mode}/{device.lower()}-{i}.out.xz"
        entry = files[name]
        packed = verify((ROOT/name).read_bytes(), entry["xz_sha256"], name)
        raw = lzma.decompress(packed, format=lzma.FORMAT_XZ)
        yield verify(raw, entry["stdout_sha256"], name), entry["rc"]


def compare(a, b):
    check(a["creation"] == b["creation"], "creation order")
    check(a["sha256"] == b["sha256"], "different inputs")
    check(a["criterion_met"] == b["passed"], "decision mismatch")
    check(a["joint_positive"] == [r["joint"] for r in b["blocks"]], "joint outcomes")
    for k in KEYS:
        check([r[k] for r in a["adjusted_blocks_ns"]] == [r[k] for r in b["blocks"]], k)
        check(a["adjusted_medians_ns"][k] == b["medians"][k], k)
        s = b["signs"][k]
        check(a["signs"][k] == dict(positive=s.count("+"), negative=s.count("-"),
                                    zero=s.count("0")), f"{k} signs")
    for arm, metrics in a["arm_medians_ns"].items():
        for key, v in metrics.items():
            check(v == b["controls"][arm][key.replace("neighbors", "neighbor")], arm+" "+key)
    pairs = {"4": "W4-F4", "8": "W8-F8", "_W_drop": "W4-W8", "_F_drop": "F4-F8"}
    for metric, estimates in dict(a["descriptive_medians_ns"], adjusted=a["adjusted_medians_ns"]).items():
        for p in "CR":
            for suffix, pair in pairs.items():
                key = p+"_"+metric.replace("neighbors", "neighbor")
                check(estimates[p+suffix] == b["controls"][pair][key], pair+" "+key)


def retained(raw, arms):
    # Independent reduction from the validated bytes. Skip exactly 16 warm launches.
    groups = [{} for _ in range(16)]
    for launch, section in enumerate(raw.split(b"RUN ")[17:]):
        lines = section.splitlines()
        arm = lines[0].split()[3].split(b"=")[1].decode()
        # Line k is one-based step k. Fields 2 and 4 are start and end.
        groups[launch//4][arm] = sum(int(lines[k+1].split()[2]) - int(lines[k].split()[4])
                                     for k in range(8, 256, 8))
    check(all(set(g) == set(arms) for g in groups), "retained groups")
    return groups, {a: Q(sum(g[a] for g in groups), 496) for a in arms}


def midpoint(report, data):
    pairs = ("W44-W84", "W84-W88", "W44-W88")
    for r, (raw, _) in zip(report["processes"], data):
        groups, means = retained(raw, ("W44", "W84", "W88", "F88"))
        check(all(r["controls_ns"][a]["R_gap"] == v for a, v in means.items()), "raw means")
        check(len(r["blocks"]) == 8, "midpoint block count")
        signs = {k: "" for k in pairs}
        for i, block in enumerate(r["blocks"]):
            first = (0, 1, 4, 5, 8, 9, 12, 13)[i]
            check(block["groups"] == [first, first+2], "mirrored groups")
            sums = {a: groups[first][a]+groups[first+2][a] for a in means}
            check(sums == block["sums_62_ns"], "retained gap sums")
            for key in pairs:
                a, b = key.split("-")
                delta = sums[a] - sums[b]
                check(delta == block["contrasts_ns"][key]*62, key)
                signs[key] += "+" if delta > 0 else "-" if delta < 0 else "0"
        check(signs == r["signs"], "contrast signs")
        for key in pairs:
            a, b = key.split("-")
            check(means[a]-means[b] == r["means_ns"][key], "mean contrast")
        for key in pairs[:2]:
            s = signs[key]
            label = "positive" if s.count("+") >= 7 else "negative" if s.count("-") >= 7 else "unresolved"
            check(r["directions"][key] == label, key+" direction")
        r["retained_raw_means_ns"] = means
    for key in pairs[:2]:
        labels = [r["directions"][key] for r in report["processes"]]
        expected = labels[0] if all(x == labels[0] for x in labels) else "unresolved"
        check(report["directions"][key] == expected, key+" series direction")


def replay():
    manifest = json.loads((ROOT/"manifest.json").read_text())
    for mode in ("dense", "midpoint"):
        names = ["PLAN.md", mode+".cu", "oracle.py"]
        for name in names + (["independent.py"] if mode == "dense" else []):
            path = mode+"/"+name
            verify((ROOT/path).read_bytes(), manifest["inputs"][path], path)
    evaluate = runpy.run_path(str(ROOT/"dense/oracle.py"))["evaluate"]
    series = runpy.run_path(str(ROOT/"dense/independent.py"))["series"]
    score = runpy.run_path(str(ROOT/"midpoint/oracle.py"))["series"]
    files = manifest["captures"]
    check(len(files) == 2*sum(SERIES.values()), "capture count")
    reports = {"dense": {}, "midpoint": {}}
    for device in SERIES:
        data = list(records("dense", device, files))
        readers = [SimpleNamespace(read_bytes=lambda d=d: d) for d, _ in data]
        a, b = evaluate(readers, device), series(data, device.lower())
        check(a["all_processes_met"] == b["passed"], device+" decision")
        for r, s, (raw, _) in zip(a["processes"], b["processes"], data):
            compare(r, s)
            r["block_signs"] = s["signs"]
            r["paired_controls_ns"] = {k: v for k, v in s["controls"].items() if "-" in k}
            _, r["retained_raw_means_ns"] = retained(raw, ("F4", "W4", "F8", "W8"))
        reports["dense"][device] = a
        data = list(records("midpoint", device, files))
        m = score(data, device)
        midpoint(m, data)
        reports["midpoint"][device] = m
    return reports


def summary(reports):
    print("DENSE   Process medians of adjusted block contrasts in ns")
    for device, report in reports["dense"].items():
        for r in report["processes"]:
            mask = "".join("+" if ok else "." for ok in r["joint_positive"])
            values = " ".join(f"{k}={float(r['adjusted_medians_ns'][k]):g}" for k in KEYS)
            print(f"{device}-{r['index']} {r['creation']} {values}   joint {mask.count('+')}/8 {mask}")
        print(device, "criterion", "met" if report["all_processes_met"] else "not met")
    print("\nMIDPOINT   Raw retained means in ns and contrast signs for blocks 0–7")
    for device, report in reports["midpoint"].items():
        for r in report["processes"]:
            arms = " ".join(f"{k}={float(v):.2f}" for k, v in r["retained_raw_means_ns"].items())
            print(f"{device}-{r['index']} {r['creation']} {arms}")
            for k, s in r["signs"].items():
                print(f"  {k} {float(r['means_ns'][k]):8.2f}  {s}  {r['directions'].get(k, 'descriptive')}")
        print(device, *(k+" "+v for k, v in report["directions"].items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true", help="include all estimates, signs and controls")
    args = p.parse_args()
    try:
        results = replay()
    except (OSError, ValueError, KeyError, TypeError, lzma.LZMAError) as err:
        p.error(f"inconclusive data ({err})")
    if args.json:
        print(json.dumps(results, default=float, indent=2))
    else:
        summary(results)
