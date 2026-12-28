"""Run python3 -IBS test_schedule.py path/to/trusted/schedule.py -v"""
from collections import Counter
from pathlib import Path
import runpy
import sys
from threading import Barrier, Event, Lock
import unittest

TIMEOUT = 5  # Deadlock guard only. Ordering is controlled by events, never by elapsed time.
TARGET = Path(__file__).with_name("schedule.py")


class ScheduleChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schedule = staticmethod(runpy.run_path(str(TARGET))["schedule"])

    def setUp(self):
        self.timeouts = []

    def wait(self, event):
        if not event.wait(TIMEOUT):
            self.timeouts.append(event)
            raise AssertionError("a required callback never ran")

    def tearDown(self):
        self.assertEqual(self.timeouts, [])

    def test_reject_empty_budget(self):
        for n, workers in [(0, 4), (-1, 1), (1, 0), (5, -2)]:
            with self.assertRaises(ValueError):
                self.schedule(n, workers, True, self.fail, self.fail)

    def test_budget_dependencies_and_events(self):
        for mode in (False, True):
            for n, workers in [(1, 4), (5, 1), (3, 9), (16, 2), (53, 7)]:
                with self.subTest(mode=mode, n=n, workers=workers):
                    self.check_success(n, workers, mode)

    def check_success(self, n, workers, mode):
        width = min(n, workers)
        gate = Barrier(width, timeout=TIMEOUT)
        read_width = min(n - 1, workers)
        read_gate = Barrier(max(1, read_width), timeout=TIMEOUT)
        lock = Lock()
        built, seen = set(), Counter()
        active = peak = 0
        values = [None, False, None] + [object() for _ in range(n)]

        def callback(phase, i):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                seen[phase, i] += 1
            try:
                if phase:
                    with lock:
                        self.assertIn(i, built)
                        if not mode:
                            self.assertEqual(len(built), n)
                    if i <= read_width:
                        read_gate.wait()
                    return values[i]
                if i < width:
                    gate.wait()
                with lock:
                    built.add(i)
            finally:
                with lock:
                    active -= 1

        results, events = self.schedule(n, workers, mode, lambda i: callback(0, i),
                                        lambda i: callback(1, i))
        expected = Counter([(0, i) for i in range(n)] + [(1, i) for i in range(1, n)])
        self.assertEqual((active, peak), (0, width))
        self.assertEqual(results, values[1:n])
        self.assertEqual(seen, expected)
        self.assertEqual(Counter((p, i) for p, i, *_ in events), expected)
        self.assertEqual(events, sorted(events))
        dispatch = [sent for p, _, sent, _, _ in events if p == 0]
        self.assertEqual(dispatch, sorted(dispatch))
        finishes = {i: end for p, i, _, _, end in events if p == 0}
        for phase, i, sent, start, end in events:
            self.assertLessEqual(sent, start)
            self.assertLessEqual(start, end)
            if phase:
                self.assertGreaterEqual(sent, max(dispatch))
                self.assertGreaterEqual(sent, finishes[i] if mode else max(finishes.values()))

    def test_all_ready_work_uses_only_free_slot(self):
        for slow in (0, 1):
            with self.subTest(slow=slow):
                release = Event()
                order = []

                def build(i):
                    if i == slow:
                        self.wait(release)
                    else:
                        order.append(("build", i))

                def inspect(i):
                    order.append(("inspect", i))
                    if i == 4:
                        release.set()
                    return i

                values, _ = self.schedule(5, 2, True, build, inspect)
                self.assertEqual(values, [1, 2, 3, 4])
                self.assertEqual(order, [("build", j) for j in range(5) if j != slow] +
                                 [("inspect", j) for j in range(1, 5) if j != slow] +
                                 ([("inspect", 1)] if slow else []))

    def test_compile_failure_input_order(self):
        for mode in (False, True):
            release, first = Event(), RuntimeError("earlier build")
            builds, reads = [], []

            def build(i):
                builds.append(i)
                if i == 0:
                    self.wait(release)
                    raise first
                if i == 1:
                    raise ValueError("earlier completion")
                if i == 2:
                    release.set()  # With build 0 held, 1 must have finished.

            with self.assertRaises(RuntimeError) as caught:
                self.schedule(6, 2, mode, build, reads.append)
            self.assertIs(caught.exception, first)
            self.assertCountEqual(builds, range(6))
            self.assertEqual(reads, [])

    def test_late_compile_error_beats_early_inspection_error(self):
        release, error = Event(), OSError("last build")
        reads = []

        def build(i):
            if i == 0:
                self.wait(release)
                raise error

        def inspect(i):
            reads.append(i)
            if i == 1:
                raise ValueError("first observed failure")
            if i == 2:
                release.set()

        with self.assertRaises(OSError) as caught:
            self.schedule(5, 2, True, build, inspect)
        self.assertIs(caught.exception, error)
        self.assertEqual(reads[:2], [1, 2])

    def test_slow_owner_inspection_beats_higher_ordinal(self):
        release, error = Event(), LookupError("inspection 1")
        reads = []

        def build(i):
            if i == 1:
                self.wait(release)

        def inspect(i):
            reads.append(i)
            if i == 2:
                raise ValueError("inspection 2 finished first")
            if i == 3:
                release.set()
            if i == 1:
                raise error

        with self.assertRaises(LookupError) as caught:
            self.schedule(5, 2, True, build, inspect)
        self.assertIs(caught.exception, error)
        self.assertEqual(reads[:2], [2, 3])
        self.assertCountEqual(reads, range(1, 5))


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        TARGET = Path(sys.argv.pop(1)).resolve()
    unittest.main()
