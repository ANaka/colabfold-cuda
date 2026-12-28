"""Check the recorded comparisons, or materialize a standalone rerun from git."""
import ast
import hashlib
import json
from pathlib import Path
import runpy
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
BASE = "f4243b1630b362bbc07528e1eb0dc00cccfca96c"
PATCH = "a870d824c3c0d9fe074a77b85fe12cacef409f6d"
SCHEDULE = ["run10a", "run10b", "run11a", "run11b"]
FILES = ["export-family.py", "warp-quick.py", "warp-pins.py", "warp-stage.py", "warp-split.py"]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def replay():
    score = runpy.run_path(str(HERE / "score.py"))
    entries = score["read"](HERE / "run02b" / "results.jsonl")
    assert entries[-1] == ["ok", 23, 17]
    assert entries[-20][0] == "suite" and entries[-20][-1].strip().endswith("host-only relink and replay passed.")
    checks = entries[9:-20]
    assert entries[-19][0] == "calls"
    calls = entries[-19][1]
    assert len(checks) == len(calls) == 23
    images = {h: blobs for kind, h, size, blobs in entries[-18:-1] if kind == "pieces"}
    assert len(images) == 17 and all(len(row) == 5 for row in images.values())
    seen, unique = {}, {}
    for check, call in zip(checks, calls):
        tag, label, count, cached, direct_ns, nested_ns, fingerprint = check
        assert tag == "equal" and (label, count, direct_ns) == (call[0], call[4], call[2])
        assert count in (12, 13) and min(direct_ns, nested_ns) > 0 and len(fingerprint) == 64
        assert seen.setdefault(call[1], fingerprint) == fingerprint
        for size, key in images[call[1]]:
            assert unique.setdefault(key, size) == size
        assert len(unique) == cached
    assert len(seen) == 17
    print("same-file comparisons / sequences / distinct images / bytes",
          len(checks), sum(c[2] for c in checks), len(unique), sum(unique.values()))
    score["score"]([HERE / x / "results.jsonl" for x in SCHEDULE])


def extract(label, out):
    assert label in SCHEDULE + ["run02b"]
    def source(rev, name):
        return sp.check_output(["git", "show", rev + ":dev/opus/build/" + name], cwd=HERE)
    files = {name: source(BASE, name) for name in FILES}
    files["original.py"] = source(BASE, "verify-split.py")
    files["candidate.py"] = source(PATCH, "verify-split.py")
    files["verify-split.py"] = files["candidate.py"]
    files["order.txt"] = label.encode()
    files["measure.py"] = (HERE / ("compare.py" if label == "run02b" else "measure.py")).read_bytes()
    for name in ("candidate", "original"):
        code = files[name + ".py"].decode()
        fn, = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.FunctionDef) and n.name == "instructions"]
        assert ast.get_source_segment(code, fn) + "\n" == (HERE / "tests" / (name + ".txt")).read_text()
    manifest = (HERE / label / "manifest.txt").read_text().splitlines()
    saved = {k: h for h, k in (line.split("  ") for line in manifest)}
    assert set(saved) == set(files) | {"start.sh"}
    assert all(saved[name] == digest(data) for name, data in files.items())
    out.mkdir()
    for name, data in files.items():
        (out / name).write_bytes(data)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    if len(sys.argv) == 1:
        replay()
    elif len(sys.argv) == 3:
        extract(sys.argv[1], Path(sys.argv[2]))
    else:
        sys.exit("Usage: python3 -IBS replay.py [LABEL FRESH_DIRECTORY]")
