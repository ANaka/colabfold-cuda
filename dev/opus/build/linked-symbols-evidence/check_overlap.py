"""Run python3 check_overlap.py DIRECTORY with trusted A.py and B.py extracts.
Only inspect_linked is loaded. Threads are real, all command responses synthetic.
"""
import ast
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FLAGS = ("qb_ptr", "LF_FL_PVOVF", "TOK_S192_OVF_MASK", "TOK_S192_OVF_MAX")
EARLY = ("bad exe", "bad object", "missing", "changed", "duplicate", "wrong count")
CASES = ("ok", "same line", *EARLY, "symbol failure", "ptr count", "missing flag", "extra flag")
INITIAL = ("exe", "symbols")


def load(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    fn, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "inspect_linked"]
    return compile(ast.Module([fn], type_ignores=[]), str(path), "exec")


def run(code, case, jobs=1, first=None):
    main = threading.current_thread()
    limit = min(jobs, 4)
    joint = threading.Barrier(2, timeout=5)
    window = threading.Barrier(limit, timeout=5)
    released = threading.Event()
    lock = threading.Lock()
    events, checks, logs = [], [], []

    def read(tag, produce):
        with lock:
            events.append(("start", tag, threading.current_thread()))
        try:
            if tag in INITIAL and first:
                joint.wait()  # Neither linked read can finish until both have entered.
                if tag != first:
                    assert released.wait(5)
            elif isinstance(tag, int) and case == "ok" and tag < limit:
                window.wait()
            return produce()
        finally:
            with lock:
                events.append(("end", tag, threading.current_thread()))
                if tag == first:
                    released.set()

    def resources(path):
        def produce():
            if path == "exe":
                if case == "bad exe":
                    raise ValueError("bad executable")
                return {f"_ZUnit{i}": (1,) for i in range(8)}
            if path == 0 and case == "bad object":
                raise RuntimeError("bad object")
            if path == 0 and case == "missing":
                return {"_ZUnitX": (1,)}
            if path == 1 and case == "duplicate":
                return {"_ZUnit0": (2,)}  # Duplicate before mismatch.
            return {f"_ZUnit{path}": (2 if path == 0 and case == "changed" else 1,)}
        return read(path, produce)

    def capture(cmd):
        assert cmd == ["cuobjdump", "-symbols", "exe"]
        def produce():
            if case in EARLY or case == "symbol failure":
                raise OSError("symbol capture failed")
            if case == "same line":
                return "STT_FUNC qb_ptr\nSTT_OBJECT " + " ".join(FLAGS * 2)
            lines = ["STT_OBJECT " + tag for tag in FLAGS]
            if case == "ptr count":
                lines.append(lines[0])
            if case == "missing flag":
                lines.pop()
            if case == "extra flag":
                lines.append(lines[1])
            return "\r\n".join(lines)
        return read("symbols", produce)

    def require(ok, message):
        assert threading.current_thread() is main
        checks.append((ok, message))
        if not ok:
            raise ValueError(message)

    ns = dict(ThreadPoolExecutor=ThreadPoolExecutor, resource_table=resources,
              capture=capture, require=require, log=logs.append)
    exec(code, ns)
    try:
        ns["inspect_linked"]("exe", list(range(8)), {"Unit": 9 if case == "wrong count" else 8}, 1, jobs=jobs)
        outcome = None
    except (ValueError, RuntimeError, OSError) as error:
        outcome = type(error), error.args, str(error)

    live, ends, peak = set(), [], 0
    for action, tag, thread in events:
        assert thread is main or (jobs > 1 and not thread.is_alive())
        if action == "start":
            assert tag not in live and tag not in ends
            if isinstance(tag, int):
                assert "exe" in ends and (not first or "symbols" in ends)
            live.add(tag)
            peak = max(peak, len(live))
        else:
            live.remove(tag)
            ends.append(tag)
    assert not live and peak <= limit
    if first:
        assert ends[0] == first and set(ends[:2]) == set(INITIAL)
    elif case in EARLY:
        assert "symbols" not in ends
    if case == "ok":
        assert peak == limit and len(ends) == 10 and len(logs) == 1
    return outcome, checks, logs


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    root = Path(sys.argv[1])
    old, new = (load(root / name) for name in ("A.py", "B.py"))
    for case in CASES:
        expected = run(old, case)
        assert (expected[0] is None) == (case in ("ok", "same line"))
        for jobs in (1, 2, 4, 8):
            for first in (INITIAL if jobs > 1 else (None,)):
                assert run(new, case, jobs, first) == expected, (case, jobs, first)
    print(f"PASS: {len(CASES)} cases, jobs 1/2/4/8, both parallel completion orders")
