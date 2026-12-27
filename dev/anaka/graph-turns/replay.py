"""Replay the published traces. Exit zero means both readers agree on valid data."""
import argparse
import json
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


def records(device, files):
    for i in range(SERIES[device]):
        name = f"{device.lower()}-{i}.out.xz"
        entry = files[name]
        packed = verify((ROOT/name).read_bytes(), entry["xz_sha256"], name)
        raw = lzma.decompress(packed, format=lzma.FORMAT_XZ)
        yield verify(raw, entry["stdout_sha256"], name), entry["rc"]


def compare(a, b):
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


def replay():
    manifest = json.loads((ROOT/"manifest.json").read_text())
    for name in ("PLAN.md", "turns.cu", "oracle.py", "independent.py"):
        verify((ROOT/name).read_bytes(), manifest["inputs"][name], name)
    evaluate = runpy.run_path(str(ROOT/"oracle.py"))["evaluate"]
    series = runpy.run_path(str(ROOT/"independent.py"))["series"]
    files = manifest["captures"]
    check(len(files) == sum(SERIES.values()), "capture count")
    reports = {}
    for device in SERIES:
        data = list(records(device, files))
        readers = [SimpleNamespace(read_bytes=lambda d=d: d) for d, _ in data]
        a, b = evaluate(readers, device), series(data, device.lower())
        check(a["all_processes_met"] == b["passed"], device+" decision")
        for r, s in zip(a["processes"], b["processes"]):
            compare(r, s)
            r["block_signs"] = s["signs"]
            r["paired_controls_ns"] = {k: v for k, v in s["controls"].items() if "-" in k}
        reports[device] = a
    return reports


def summary(reports):
    print("Process   " + "".join(f"{k:>10}" for k in KEYS[:-1]) + "  selective_drop   joint  blocks 0..7")
    for device, report in reports.items():
        for r in report["processes"]:
            mask = "".join("+" if ok else "." for ok in r["joint_positive"])
            m = r["adjusted_medians_ns"]
            values = "".join(f"{float(m[k]):10g}" for k in KEYS[:-1])
            print(f"{device+'-'+str(r['index']):10}{values}{float(m[KEYS[-1]]):16g}   {mask.count('+'):>2}/8   {mask}")
        print(f"{device} criterion " + ("met" if report["all_processes_met"] else "not met"))
    print("Block medians in ns. + means all five conditions held. Both readers agree.")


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
