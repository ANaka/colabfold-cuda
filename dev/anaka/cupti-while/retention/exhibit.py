"""CPU replay of archived per-process stdout, using identical device log hashes."""
from pathlib import Path
from collections import Counter
import json
import read


def replay(label):
    data = json.loads(Path(__file__).with_name(label + ".json").read_text())
    meta = data["metadata"]
    out = data["stdout"]
    reference = read.reference()
    read.require(meta["status"] == "complete" and len(meta["rows"]) == len(out) == 20, "incomplete")
    results = []
    by_arm = {}
    for i, row in enumerate(meta["rows"]):
        arm = read.ORDER[i]
        key = f"{i:02d}-{arm}"
        read.require(row["key"] == key and row["rc"] == 0, key)
        expected = {"device.tsv": reference, "stderr": b"", "stdout": out[key].encode("ascii")}
        read.require(row["files"] == {k: read.digest(v) for k, v in expected.items()}, key)
        env, windows = read.transcript(out[key], arm)
        if i == 0:
            version = env
        read.require(env == version and env[2] == meta["provider"]["path"], "provider mismatch")
        stale = tuple(w["earlier"] for w in windows)
        clean = all(not w["missing"] and not w["excess"] for w in windows)
        results.append(dict(arm=arm, earlier=stale, matched=clean))
        by_arm.setdefault(arm, Counter())[stale] += 1
    print(label, meta["device"], version)
    for arm in sorted(by_arm):
        for vector, count in by_arm[arm].items():
            print(f"{arm} x{count}", vector, "per process", sum(vector))
    print(read.verdict(results))


if __name__ == "__main__":
    for label in ("h100", "t4"):
        replay(label)
