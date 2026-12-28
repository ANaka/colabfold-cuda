"""python3 -IBS test_dispatch.py path/to/trusted/helper.py -v"""
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
from threading import Event, Lock, local
import unittest

TIMEOUT = 5  # A deadlock guard. No test asserts elapsed time.
SOURCE = Path(__file__).with_name("warp-split.py")


def extract(path):
    [fn] = [f for f in ast.parse(path.read_text()).body
            if isinstance(f, ast.FunctionDef) and f.name == "compile_and_scan"]
    scope = {"as_completed": as_completed}
    exec(compile(ast.Module([fn], type_ignores=[]), str(path), "exec"), scope)
    return scope[fn.name]


class Probe(ThreadPoolExecutor):
    """Keep the real executor. Observe submits and expose actual Future completion events."""
    def __init__(self, workers, rebuild, sides):
        super().__init__(max_workers=workers)
        self.rebuild = rebuild
        self.lock, self.worker = Lock(), local()
        self.closing = Event()
        self.live = self.peak = 0
        self.sent, self.errors, self.ran = [], [], []
        self.futures = {}
        self.done = {("build", i): Event() for i in rebuild}
        self.done.update({("read", i): Event() for i in sides})

    def submit(self, fn, /, *args, **kwargs):
        if not hasattr(fn, "stage"):
            return super().submit(fn, *args, **kwargs)
        key = stage, i = (fn.stage, args[0])
        self.sent.append(key)
        if stage == "read" and i in self.rebuild:
            parent = self.futures.get(("build", i))
            if parent is None or not parent.done() or parent.exception() is not None:
                self.errors.append(("premature or failed owner", key))

        def job():
            self.worker.key = key
            try:
                return fn(*args, **kwargs)
            finally:
                del self.worker.key

        future = self.futures[key] = super().submit(job)
        future.add_done_callback(lambda f: self.done[key].set())
        return future

    def shutdown(self, *args, **kwargs):
        self.closing.set()
        return super().shutdown(*args, **kwargs)

    def callback(self, stage, fn):
        def call(i):
            with self.lock:
                key = (stage, i)
                if getattr(self.worker, "key", None) != key:
                    self.errors.append(("outside supplied pool", key))
                self.ran.append(key)
                self.live += 1
                self.peak = max(self.live, self.peak)
            try:
                return fn(i)
            finally:
                with self.lock:
                    self.live -= 1
        call.stage = stage
        return call

    def wait_for(self, event):
        if not event.wait(TIMEOUT):
            self.errors.append("missing dependency or overlap")
            raise AssertionError("dependency never completed")


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schedule = staticmethod(extract(SOURCE))

    def trial(self, rebuild, n, workers, build=None, read=None, failure=None):
        sides = range(1, n + 1)
        pool = self.pool = Probe(workers, rebuild, sides)
        self.values = [None, False, None, set()] + [object() for _ in sides]
        compiler = pool.callback("build", build or (lambda i: None))
        reader = pool.callback("read", read or self.values.__getitem__)
        with pool:
            if failure is None:
                result = self.schedule(pool, rebuild, sides, compiler, reader)
                self.assertEqual(result, self.values[1:n+1])
            else:
                with self.assertRaises(type(failure)) as caught:
                    self.schedule(pool, rebuild, sides, compiler, reader)
                self.assertIs(caught.exception, failure)
            # Only the caller owns this pool. It must still accept work.
            self.assertTrue(pool.submit(lambda: True).result(timeout=TIMEOUT))
        self.assertEqual(pool.errors, [])
        self.assertEqual(pool.live, 0)
        self.assertLessEqual(pool.peak, workers)
        self.assertTrue(all(f.done() for f in pool.futures.values()))
        cancelled = [key for key, f in pool.futures.items() if f.cancelled()]
        if failure is None:
            self.assertFalse(cancelled)
        self.assertEqual(Counter(pool.sent), Counter(pool.ran + cancelled))
        self.assertEqual(len(set(pool.sent)), len(pool.sent))
        self.assertEqual(pool.sent[:len(rebuild)], [("build", i) for i in rebuild])
        reads = pool.sent[len(rebuild):]
        self.assertTrue(all(stage == "read" and i in sides for stage, i in reads))
        if failure is None:
            self.assertCountEqual(reads, [("read", i) for i in sides])

    def test_shape_and_order(self):
        for rebuild, n, workers in [([], 0, 1), ([0], 0, 2), ([], 6, 3), ([0], 6, 1),
                                     ([3, 1], 5, 2), ([3, 0, 1, 2], 3, 1),
                                     ([1, 0, 2], 2, 8), ([7, 3, 0, 12], 15, 4)]:
            with self.subTest(rebuild=rebuild, sides=n, jobs=workers):
                self.trial(rebuild, n, workers)

    def test_blocked_build_allows_every_other_read(self):
        for rebuild, slow in [([0], 0), ([0, 3, 1, 2, 4], 0), ([1, 3], 1)]:
            with self.subTest(rebuild=rebuild):
                entered = Event()

                def build(i):
                    if i == slow:
                        entered.set()
                        for j in range(1, 5):
                            if j != slow:
                                self.pool.wait_for(self.pool.done["read", j])

                def read(i):
                    self.pool.wait_for(entered)
                    return self.values[i]

                self.trial(rebuild, 4, 2, build, read)
                self.assertEqual(self.pool.peak, 2)

    def test_out_of_order_reads_return_in_side_order(self):
        def read(i):
            if i == 1:
                self.pool.wait_for(self.pool.done["read", 2])
            return self.values[i]
        self.trial([], 2, 2, read=read)

    def test_earliest_build_in_input_wins_even_when_later_number(self):
        first = ValueError("first in rebuild")
        def build(i):
            if i == 3:
                self.pool.wait_for(self.pool.done["build", 1])
                raise first
            if i == 1:
                raise ValueError("completed first")
        self.trial([3, 1, 2, 0], 3, 2, build, failure=first)
        for i in (1, 3):
            self.assertNotIn(("read", i), self.pool.sent)

    def test_early_read_error_cannot_mask_late_build_error(self):
        first = OSError("compiler")
        def build(i):
            self.pool.wait_for(self.pool.done["read", 1])
            raise first
        def read(i):
            raise OSError("reader")
        self.trial([2], 2, 2, build, read, first)
        self.assertNotIn(("read", 2), self.pool.sent)

    def test_earlier_side_becomes_ready_after_other_read_fails(self):
        first = LookupError("side 1")
        def build(i):
            self.pool.wait_for(self.pool.done["read", 2])
        def read(i):
            raise first if i == 1 else LookupError("side 2")
        self.trial([1], 2, 2, build, read, first)
        self.assertEqual(self.pool.sent, [("build", 1), ("read", 2), ("read", 1)])

    def test_caller_drains_active_reader_after_build_failure(self):
        entered, finished = Event(), Event()
        failure = OSError("main compile")
        def build(i):
            self.pool.wait_for(entered)
            raise failure
        def read(i):
            entered.set()
            self.pool.wait_for(self.pool.done["build", 0])
            self.pool.wait_for(self.pool.closing)
            finished.set()
            return self.values[i]
        self.trial([0], 1, 2, build, read, failure)
        self.assertTrue(finished.is_set())


class CancellationProbe(Probe):
    """Hold both real workers so all subsequent jobs stay queued until the caller exits."""
    def __init__(self, rebuild, sides, queued):
        super().__init__(2, rebuild, sides)
        self.queued = queued
        self.ready, self.running, self.drained = Event(), Event(), Event()

    def submit(self, fn, /, *args, **kwargs):
        future = super().submit(fn, *args, **kwargs)
        if hasattr(fn, "stage"):
            key = fn.stage, args[0]
            if len(self.sent) == 1:
                # The first job cannot complete before the last submission. Its future
                # can report failure while the worker remains in this done callback.
                future.add_done_callback(lambda _: self.wait_for(self.closing))
            if key in self.queued:
                def observe(f):
                    if f.cancelled() and not self.futures[self.sent[0]].done():
                        self.errors.append(("early cancellation", key))
                future.add_done_callback(observe)
            if key == self.queued[-1]:
                self.ready.set()
        return future


class Cancellation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schedule = staticmethod(extract(SOURCE))

    def check_pending(self, rebuild):
        sides = range(1, 9)
        submitted = ([("build", i) for i in rebuild] +
                     [("read", i) for i in sides if i not in rebuild])
        primary, later, occupied, *queued = submitted
        pool = CancellationProbe(rebuild, sides, queued)
        first_error = OSError("first in input")
        later_error = OSError("first to finish")

        def task(key):
            if key == primary:
                pool.wait_for(pool.ready)
                pool.wait_for(pool.done[later])
                pool.wait_for(pool.running)
                if any(pool.futures[k].done() for k in queued):
                    pool.errors.append("cancelled or ran while earlier failure still unresolved")
                raise first_error
            if key == later:
                raise later_error
            if key == occupied:
                pool.running.set()
                pool.wait_for(pool.closing)
                pool.drained.set()
            return key

        build = pool.callback("build", lambda i: task(("build", i)))
        read = pool.callback("read", lambda i: task(("read", i)))
        with pool:
            with self.assertRaises(OSError) as caught:
                self.schedule(pool, rebuild, sides, build, read)
            self.assertIs(caught.exception, first_error)
            self.assertIs(pool.futures[later].exception(), later_error)
            self.assertEqual(pool.sent, submitted)
            self.assertTrue(pool.futures[occupied].running())
            self.assertFalse(pool.closing.is_set())
            before_close = [k for k, f in pool.futures.items() if f.cancelled()]
            sentinel = pool.submit(lambda: True)
        self.assertTrue(sentinel.result(timeout=TIMEOUT))
        self.assertTrue(pool.drained.is_set())
        self.assertEqual(pool.errors, [])
        self.assertEqual(pool.live, 0)
        self.assertTrue(all(f.done() for f in pool.futures.values()))
        self.assertCountEqual(before_close, queued, f"ran after error: {pool.ran[3:]}")
        self.assertCountEqual(pool.ran, [primary, later, occupied])

    def test_cancel_queued_builds_and_reads(self):
        self.check_pending([4, 1, 2, 3, 0, 5])

    def test_cancel_queued_reads_after_known_side_error(self):
        self.check_pending([])


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        SOURCE = Path(sys.argv.pop(1)).resolve()
    unittest.main()
