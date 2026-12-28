"""Run with python3 -IB check_ordered.py [directory containing A.py and C.py]."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading as th
from unittest.mock import patch

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
a, c = [(root / name).read_text() for name in ("A.py", "C.py")]
prefix = "from concurrent.futures import ThreadPoolExecutor\n"
assert c.split("def inspect_linked(")[0] == prefix + a.split("def inspect_linked(")[0]
assert c.split("require(len(found) ==")[1] == a.split("require(len(found) ==")[1]
names = [str(i) for i in range(17)]
flags = ["LF_FL_PVOVF", "TOK_S192_OVF_MASK", "TOK_S192_OVF_MAX"]

def row(i, regs=8):
    return f"Function _Zadd{i}:\n REG:{regs} STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:16\n"

def run(source, jobs=(), mode="", form=list, hook=lambda i: None, executor=ThreadPoolExecutor):
    env, calls, checked, submitted, logs, threads = {}, [], [], [], [], []
    exec(compile(source, "reader", "exec"), env)
    main, original_require = th.current_thread(), env["require"]
    limit = min(jobs[0] or 1, 4) if jobs else 1
    serial = limit == 1 or form is iter

    class Observe(executor):
        def submit(self, fn, path):
            submitted.append(path)
            assert not serial and len(submitted) - len(checked) <= limit
            return super().submit(fn, path)

    def require(ok, why):
        original_require(ok, why)
        if why.startswith("Linked kernel missing"):
            assert th.current_thread() is main
            checked.append(why.split("_Zadd")[1])
            assert checked == names[:len(checked)]

    def dump(cmd, **kwargs):
        tool, option, path = cmd
        assert tool == "cuobjdump"
        threads.append(th.current_thread())
        calls.append((option, path))
        if option == "-symbols":
            assert path == "linked" and checked == names and not any(t.is_alive() for t in threads if t != main)
            return "".join("STT_OBJECT " + f + "\n" for f in flags + ([flags[0]] if mode == "flags" else []))
        assert option == "-res-usage"
        if path == "linked":
            assert len(calls) == 1
            return "".join(map(row, names))
        hook(int(path))
        if path == "1" and mode == "parse":
            return "Function _Zadd1:\n REG:9\n"
        key = 0 if mode == "duplicate" and path == "1" else path
        return row(key, 9 if path == "0" and mode == "mismatch" else 8)

    env.update(ThreadPoolExecutor=Observe, require=require, log=logs.append)
    with patch("subprocess.check_output", dump):
        try:
            env["inspect_linked"]("linked", form(names), {"add": len(names)}, 0, *jobs)
            result = ("ok", logs)
        except (RuntimeError, ValueError) as exc:
            result = (type(exc).__name__, str(exc))
    assert not any(t.is_alive() for t in threads if t != main)
    assert not serial or (not submitted and all(t is main for t in threads))
    assert sum(op == "-symbols" for op, _ in calls) == int(result[0] == "ok" or mode == "flags")
    return result, calls, submitted

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    for mode in ("", "duplicate", "mismatch", "parse", "flags"):
        ref = run(a, mode=mode)
        assert (ref[0][0] == "ok") == (not mode)
        for jobs, form in [((), list), ((1,), tuple), ((8,), iter), ((2,), list), ((16,), tuple)]:
            result, calls, sent = run(c, jobs, mode, form)
            assert result == ref[0]
            assert sent or calls == ref[1]

    def wait(event):
        assert event.wait(5), "worker ordering or shutdown timeout"

    refill = th.Event()
    def delayed(i):
        if i == 1:
            wait(refill)
        if i == 2:
            refill.set()
    assert run(c, (2,), hook=delayed)[0][0] == "ok"

    class Controlled(ThreadPoolExecutor):
        def __init__(self, max_workers):
            assert max_workers == min(4, jobs)
            self.size = max_workers
            # One physical worker leaves real futures queued for the cancellation check.
            super().__init__(1 if jobs == 8 else 2)

        def submit(self, fn, path):
            f = super().submit(fn, path)
            futures.append(f)
            if len(futures) == self.size:
                f.add_done_callback(lambda _: done.set())
                queued.set()
            return f

    def gate(i):
        if jobs == 8:
            wait(queued if i == 0 else done)
        elif i == 0:
            wait(done)
        elif i == 1:
            raise RuntimeError("later capture failed")

    for mode, jobs in [("", 2), ("mismatch", 2), ("mismatch", 8)]:
        queued, done, futures = th.Event(), th.Event(), []
        result, _, sent = run(c, (jobs,), mode, hook=gate, executor=Controlled)
        assert result == (run(a, mode=mode)[0] if mode else ("RuntimeError", "later capture failed"))
        assert sent == names[:min(jobs, 4)]
        assert jobs != 8 or all(f.cancelled() for f in futures[2:])
    print("Matched helpers, ordered diagnostics, iterator fallback, admission bounds and shutdown")
