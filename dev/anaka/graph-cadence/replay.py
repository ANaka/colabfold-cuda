"""Offline replay. Run python3 -IB replay.py with Python 3.10 or newer.

SHA256SUMS checks file integrity. Process modes, exit codes, order and the
physical H100 check are recorded observations. These cannot be inferred from
the timing text alone. No CUDA installation, compiler or GPU is needed.
"""
from hashlib import sha256
from pathlib import Path
import re
import lzma
import sys

ROOT = Path(__file__).resolve().parent
COMMON = set("replay.py loop.cu trace.cuh oracle.py review.py nodes.py strata.py returns.txt PLAN.md".split())
T4 = {"plain.out", "traced.out", "nodes.txt"}
H100 = {"0.out", "1.out", "2.out", "3.out", "1.nodes", "2.nodes"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bundle():
    files = {}
    for row in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9][A-Za-z0-9_.-]*)", row)
        require(m and m[2] not in files, "invalid or duplicate manifest line")
        name = m[2]
        data = (ROOT / name).read_bytes()
        require(sha256(data).hexdigest() == m[1], "digest mismatch for "+name)
        if name.endswith(".xz"):
            name = name[:-3]
            require(name in T4|H100, "unexpected compressed entry")
            dec = lzma.LZMADecompressor(memlimit=64<<20)
            data = dec.decompress(data, max_length=(10<<20)+1)
            require(dec.eof and not dec.unused_data and len(data) <= 10<<20, "invalid compressed data")
        require(name not in files,"duplicate logical filename")
        files[name] = data
    hopper = any(name in files or (ROOT / name).exists() or (ROOT / (name+".xz")).exists() for name in H100)
    required = COMMON | T4 | (H100 if hopper else set())
    require(required <= files.keys(), "incomplete manifest or partial capture set")
    receipt = ["plain.out 0", "traced.out 0"]
    if hopper:
        receipt += [f"{i}.out 0" for i in range(4)] + ["PTTP 700W verified"]
    require(files["returns.txt"].decode("ascii").splitlines() == receipt, "unexpected capture receipt")
    print("Verified", len(files), "file digests and recorded zero exit codes")
    return files, hopper


def mismatch(activity, stdout):
    """Bundle-only sanity diagnostic on the retained serial captures."""
    k = sorted(tuple(map(int, row.split()[1:3])) for row in activity.splitlines()[1:])
    text = stdout.splitlines()
    require(len(k) == 68*512 and len(text) == 68*257+2, "span counts")
    misses = []
    for j in range(68):
        event = int(text[1+257*j].split(b"=")[-1])
        device = int(text[257*(j+1)].split()[4])
        span = k[512*j+511][1] - k[512*j][0]
        if not device <= span <= event:
            misses.append(j)
    return len(misses)


def metadata(label, activity, stdout, card):
    import strata
    result = strata.stratify(activity, stdout, card, 0)
    require(mismatch(activity, stdout) == 0, "inconsistent spans in " + label)
    gate = result["frozen_gate"]
    require(gate == "mixed device, context or stream", "unexpected original stream check")
    print(label, "original single-stream check", gate)
    print("  Per-arm checks passed, missing 0, overlaps 0, adjacent inversions",
          result["callback_start_inversions"])
    for key, arm in result["arms"].items():
        require(arm["records"] == 17408 and arm["zero_corr"] == (17408 if key=="W" else 0),
                "unexpected retained correlation counts")
        print(f"  {key} launches {arm['launches']} distinct nodes {arm['node_ids']} "
              f"zero correlation {arm['zero_corr']}/{arm['records']}")


def main():
    require(sys.version_info >= (3,10), "Python 3.10 or newer required")
    files, hopper = bundle()
    sys.path.insert(0, str(ROOT))
    import nodes, oracle

    pilot = []
    for mode in ("plain","traced"):
        raw = files[mode+".out"]
        row = oracle.summarize(raw, "t4", 0)
        require(nodes.validate_log(raw, "t4") == row["versions"], "T4 readers disagree")
        pilot.append(row)
        p = row["primary"]
        print(f"T4 {mode} primary {float(p['estimate_ns']):.4f} ns "
              f"signs +{p['both_positive']} -{p['both_negative']} other {p['mixed_or_tied']} "
              f"event W/F {float(row['event_W_over_F']['all']):.6f}")
    a,b = pilot
    require(a["versions"] == b["versions"] and a["sha256"] != b["sha256"], "invalid T4 pair")
    metadata("T4 traced", files["nodes.txt"], files["traced.out"], "t4")

    if hopper:
        import review
        captures = [(role,files[f"{i}.out"],0) for i,role in enumerate(("P1","T1","T2","P2"))]
        report = review.check(captures, device_ok=True)
        require(not report["issues"], "inconsistent PTTP captures")
        for role,raw,rc in captures:
            require(oracle.summarize(raw,"h100",rc) == report["processes"][role],
                    "H100 readers disagree for "+role)
        print("H100 timer readers agree")
        print(review.table(report).replace("\u2212", "-"))
        for i in (1,2):
            metadata(f"H100 T{i}", files[f"{i}.nodes"], files[f"{i}.out"], "h100")


if __name__ == "__main__":
    try:
        main()
    except OSError:
        sys.exit("Cannot read all required replay files")
    except ValueError as exc:
        sys.exit(f"Invalid replay input. {exc}")
