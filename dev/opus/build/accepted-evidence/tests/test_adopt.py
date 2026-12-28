"""python3 -IBS test_adopt.py path/to/trusted/warp-split.py -v"""
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "warp-split.py"
TIMEOUT = 5


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def extract(path):
    wanted = {"compile_and_scan", "checked_overlap"}
    nodes = [f for f in ast.parse(path.read_text()).body if isinstance(f, ast.FunctionDef) and f.name in wanted]
    if len(nodes) != 2:
        raise ValueError("missing scheduler functions")
    return compile(ast.Module(nodes, type_ignores=[]), str(path), "exec")


class Trial:
    """Synthetic metadata and callbacks with a real caller-owned worker pool."""
    def __init__(self, case, mode, jobs, n=4):
        self.case, self.mode, self.jobs, self.n = case, mode, jobs, n
        temp = tempfile.TemporaryDirectory(dir=HERE)
        case.addCleanup(temp.cleanup)
        self.folder, self.previous = Path(temp.name)/"new", Path(temp.name)/"old"
        self.folder.mkdir()
        (self.previous/".sp").mkdir(parents=True)
        (self.previous/".sp"/"stub.c").write_text("old registration list")
        (self.previous/".sp-pin").write_text("_Z0")
        self.names = {f"_Z{i}" for i in range(n+1)}
        self.current = {"_Z0", "_ZExtra"}
        self.sent, self.started, self.errors, self.audits, self.stops = [], [], [], [], []
        self.lock = threading.Lock()
        self.events, self.futures = {}, {}
        self.live = self.peak = 0
        self.main_error, self.other_error = OSError("main build"), OSError("side build")
        self.first_read, self.second_read = LookupError("read 1"), LookupError("read 2")
        self.front_error, self.aux_error = ValueError("validation"), ValueError("auxiliary")
        self.audit_error = ValueError("audit")
        self.interrupted = BaseException("synthetic interruption")
        self.pools = []

    def event(self, key):
        with self.lock:
            return self.events.setdefault(key, threading.Event())

    def wait(self, key):
        event = key if isinstance(key, threading.Event) else self.event(key)
        if not event.wait(TIMEOUT):
            self.errors.append(f"timed out waiting for {key}")
            raise AssertionError(self.errors[-1])

    def executor(self, max_workers):
        t = self
        class Pool(ThreadPoolExecutor):
            def submit(pool, fn, *args, **kwargs):
                if fn == t.build:
                    key = ("build", args[0])
                elif fn.__name__ in ("validate", "auxiliary"):
                    key = fn.__name__
                else:
                    key = ("read", args[0])
                    parent = t.futures.get(("build", args[0]))
                    if not t.event("audited").is_set() or not parent or not parent.done() or parent.exception():
                        t.errors.append(("premature read submission", key))
                t.sent.append(key)

                def run():
                    with t.lock:
                        t.live += 1
                        t.peak = max(t.peak, t.live)
                        t.started.append(key)
                    t.event(("started", key)).set()
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        with t.lock:
                            t.live -= 1

                f = t.futures[key] = super().submit(run)
                f.add_done_callback(lambda _: t.event(("done", key)).set())
                if key == ("build", 0) and t.mode in ("cancel", "audit_and_build"):
                    f.add_done_callback(lambda _: t.wait("closing"))
                return f

            def shutdown(pool, *a, **kw):
                t.event("closing").set()
                return super().shutdown(*a, **kw)

        self.pools.append(max_workers)
        return Pool(max_workers=max_workers)

    def assign(self, stub, folder, n, keep):
        initial = folder == self.folder
        self.case.assertEqual(keep, {"_Z0"} if initial else self.current)
        for i in range(n+1):
            for ext in ("inc", "syms"):
                change = not initial and i == 2 and self.mode == "mismatch_" + ext
                (folder/f"part{i}.{ext}").write_text("_ZOther" if change else f"_Z{i}")

    def collect(self):
        if self.mode in ("validation_last", "audit_last"):
            self.wait(("done", ("build", 1)))
            self.wait(("done", "auxiliary"))
        if self.mode.startswith("mismatch"):
            self.wait(("started", ("build", 0)))
        if self.mode in ("validation_error", "both_gates_fail"):
            raise self.front_error
        (self.folder/"stub.c").write_text("new registration list")

    def extra(self):
        if self.mode == "auxiliary_last":
            self.wait(("done", ("build", 1)))
            self.wait(("done", "validate"))
        if self.mode in ("aux_error", "both_gates_fail"):
            raise self.aux_error

    def audit(self, keep):
        self.audits.append(keep.copy())
        for gate in ("validate", "auxiliary"):
            f = self.futures[gate]
            if not f.done() or f.exception():
                self.errors.append("audit before prerequisite")
        if self.mode == "audit_last":
            for i in range(self.n+1):
                self.wait(("done", ("build", i)))
        self.event("audit entered").set()
        if self.mode == "interrupt":
            for i in (0, 1):
                self.wait(("held", i))
            raise self.interrupted
        if self.mode in ("audit_error", "audit_and_build"):
            raise self.audit_error
        self.event("audited").set()

    def build(self, i, stop):
        self.stops.append(stop)
        if i == 0 and self.mode.startswith("mismatch"):
            self.wait(stop)
            (self.folder/"p0.log").write_text("last write before drain")
            return
        if stop.is_set():
            return
        if self.mode == "interrupt" and i in (0, 1):
            self.event(("held", i)).set()
            self.wait(stop)
            self.event(("drained", i)).set()
            return
        if self.mode in ("cancel", "audit_and_build"):
            if i == 0:
                self.wait("audit entered")
                self.wait("blocked build")
                raise self.main_error
            if i == 1:
                self.event("blocked build").set()
                self.wait(stop)
                self.event("drained").set()
                return
        if self.mode in ("validation_last", "auxiliary_last", "slow_main") and i == 0:
            for j in range(1, self.n+1):
                self.wait(("done", ("read", j)))
        if self.mode == "competing" and i in (0,2):
            self.wait(("done", ("read", 1)))
            if i == 2:
                raise self.other_error
            self.wait(("done", ("build", 2)))
            raise self.main_error
        if self.mode in ("slow_side", "read_order") and i == 1:
            self.wait(("done", ("read", 2)))
        (self.folder/f"p{i}.raw.o").write_text(f"object {i}")

    def scan(self, folder, i):
        self.case.assertIn(i, range(1, self.n+1))
        self.case.assertEqual((folder/f"p{i}.raw.o").read_text(), f"object {i}")
        if self.mode in ("validation_last", "auxiliary_last", "slow_main"):
            self.wait(("started", ("build", 0)))
        if self.mode == "read_order" and i == 2:
            raise self.second_read
        if self.mode in ("competing", "read_order") and i == 1:
            raise self.first_read
        return set() if self.mode == "audit_last" else {i}

    def execute(self):
        current_names = (self.names | {"_ZExtra"}) - ({"_Z2"} if self.mode == "mismatch_names" else set())
        pins = dict(names=lambda p: set(p.read_text().split()), registered=lambda p: current_names,
                    inventory=lambda p: (None, None, self.names, self.names, set()),
                    preflight=lambda p, stub, include: self.current.copy())
        env = dict(ThreadPoolExecutor=self.executor, as_completed=as_completed, Path=Path,
                   time=time, tempfile=tempfile, threading=threading, scan=self.scan,
                   pins=pins, assign=self.assign, ensure=ensure)
        exec(self.case.code, env)
        with redirect_stdout(io.StringIO()):
            return env["checked_overlap"](self.collect, self.folder, self.previous, self.n,
                                          self.build, self.extra, self.jobs, self.audit)

    def verify(self):
        self.case.assertEqual(self.errors, [])
        self.case.assertEqual(self.pools, [self.jobs])
        self.case.assertLessEqual(self.peak, self.jobs)
        self.case.assertEqual(self.live, 0)
        self.case.assertEqual(len(self.sent), len(set(self.sent)))
        self.case.assertTrue(all(f.done() for f in self.futures.values()))
        self.case.assertTrue(all(s.is_set() for s in self.stops))
        self.case.assertFalse(list(self.folder.glob("validate-*")))

    def reads(self):
        return [k[1] for k in self.sent if isinstance(k, tuple) and k[0] == "read"]


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = extract(SOURCE)

    def test_adoption_and_eligibility(self):
        for mode, jobs in [("validation_last", 4), ("auxiliary_last", 4), ("audit_last", 4),
                           ("slow_main", 2), ("slow_side", 2)]:
            with self.subTest(mode=mode):
                t = Trial(self, mode, jobs)
                current, results = t.execute()
                t.verify()
                self.assertEqual((current, t.audits), (t.current, [t.current]))
                self.assertEqual(t.sent[:7], ["validate", "auxiliary"] + [("build", i) for i in range(5)])
                self.assertCountEqual(t.reads(), [1,2,3,4])
                self.assertEqual(results, [set() if mode == "audit_last" else {i} for i in range(1,5)])

    def test_single_worker_defers_ordinary_pass(self):
        t = Trial(self, "serial", 1)
        self.assertEqual(t.execute(), (t.current, None))
        t.verify()
        self.assertEqual((t.sent, t.audits), (["validate", "auxiliary"], []))

    def test_mismatch_stops_before_retiring(self):
        for suffix in ("inc", "syms", "names"):
            with self.subTest(suffix=suffix):
                t = Trial(self, "mismatch_" + suffix, 3)
                self.assertEqual(t.execute(), (t.current, None))
                t.verify()
                self.assertEqual((t.reads(), t.audits), ([], []))
                self.assertEqual((t.folder/"discarded"/"p0.log").read_text(), "last write before drain")

    def test_errors(self):
        for mode, reason in [("validation_error","front_error"), ("both_gates_fail","front_error"),
                             ("aux_error","aux_error"), ("audit_error","audit_error"),
                             ("competing","main_error"), ("read_order","first_read")]:
            with self.subTest(mode=mode):
                t = Trial(self, mode, 3)
                expected = getattr(t, reason)
                with self.assertRaises(type(expected)) as caught:
                    t.execute()
                self.assertIs(caught.exception, expected)
                t.verify()
                if mode not in ("competing", "read_order"):
                    self.assertEqual(t.reads(), [])
                if mode == "competing":
                    self.assertNotIn(2, t.reads())

    def test_interrupt_during_audit(self):
        t = Trial(self, "interrupt", 2)
        with self.assertRaises(BaseException) as caught:
            t.execute()
        t.verify()
        self.assertIs(caught.exception, t.interrupted)
        self.assertEqual(t.reads(), [])
        self.assertTrue(all(t.event(("drained", i)).is_set() for i in (0, 1)))
        self.assertTrue(all(t.futures["build", i].cancelled() for i in (2, 3, 4)))

    def test_queued_cancellation_and_running_drain(self):
        self.check_cancellation("cancel")

    def test_competing_audit_and_build_cancel_pending(self):
        self.check_cancellation("audit_and_build")

    def check_cancellation(self, mode):
        t = Trial(self, mode, 2)
        with self.assertRaises(OSError) as caught:
            t.execute()
        t.verify()
        self.assertIs(caught.exception, t.main_error)
        self.assertTrue(t.event("drained").is_set())
        self.assertEqual(t.reads(), [])
        self.assertFalse(list(t.folder.glob("*.raw.o")))
        self.assertTrue(all(t.futures["build", i].cancelled() for i in (2,3,4)),
                        f"callbacks started: {t.started}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        SOURCE = Path(sys.argv.pop(1)).resolve()
    unittest.main()
