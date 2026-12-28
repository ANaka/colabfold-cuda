"""Synthetic validation-first scheduler review, with the adjacent assignment test harness."""
import runpy
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
SUPPORT = runpy.run_path(str(HERE/"test_adopt.py"))
Trial = SUPPORT["Trial"]
Trial.__init__.__globals__["HERE"] = HERE
SOURCE = Path(sys.argv[1]).resolve()


class Early(Trial):
    def __init__(self, case, mode):
        super().__init__(case, mode, 2 if mode == "submit_failure" else 4)
        self.submit_error = RuntimeError("synthetic submit failure")
        self.stop_at_shutdown = []

    def extra(self):
        self.wait(("done", "validate"))
        if self.mode != "submit_failure":
            for i in range(1, self.n+1):
                self.wait(("done", ("build", i)))
        if self.mode == "preexisting_failure":
            self.wait(("done", ("build", 0)))
        if self.mode in ("late_aux", "late_aux_and_side"):
            raise self.aux_error

    def build(self, i, stop):
        self.stops.append(stop)
        if self.mode == "submit_failure":
            if i <= 1:
                self.wait("closing")
                self.stop_at_shutdown.append(stop.is_set())
            return
        if i == 0:
            if self.mode in ("late_aux", "late_aux_and_side"):
                self.wait(stop)
                return
            if self.mode == "early":
                self.wait(("done", ("read", 1)))
        if i == 2 and self.mode in ("late_aux_and_side", "preexisting_failure"):
            raise self.other_error
        (self.folder/f"p{i}.raw.o").write_text(f"object {i}")

    def executor(self, max_workers):
        pool = super().executor(max_workers)
        normal = pool.submit
        def submit(fn, *args, **kwargs):
            if fn == self.build and self.mode == "submit_failure" and args[0] == 4:
                self.wait(("done", "auxiliary"))
                for i in (0, 1):
                    self.wait(("started", ("build", i)))
                raise self.submit_error
            return normal(fn, *args, **kwargs)
        pool.submit = submit
        return pool


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = SUPPORT["extract"](SOURCE)

    def test_validation_then_sides_then_auxiliary_then_main(self):
        t = Early(self, "early")
        current, results = t.execute()
        t.verify()
        self.assertEqual((current, t.audits), (t.current, [t.current]))
        self.assertEqual(results, [{1}, {2}, {3}, {4}])
        self.assertCountEqual(t.reads(), [1,2,3,4])

    def test_auxiliary_beats_earlier_side_failure(self):
        for mode in ("late_aux", "late_aux_and_side"):
            t = Early(self, mode)
            with self.assertRaises(ValueError) as got:
                t.execute()
            t.verify()
            self.assertIs(got.exception, t.aux_error)
            self.assertEqual((t.audits, t.reads()), ([], []))

    def test_legal_already_done_orders(self):
        for order in ([1, 2, 0, 3, 4], [2, 1, 0, 3, 4]):
            t = Early(self, "preexisting_failure")
            def deliver(futures):
                parts = list(futures)
                self.assertTrue(all(f.done() for f in parts))
                return iter(parts[i] for i in order)
            scope = Trial.execute.__globals__
            orig = scope["as_completed"]
            scope["as_completed"] = deliver
            try:
                with self.assertRaises(OSError) as got:
                    t.execute()
            finally:
                scope["as_completed"] = orig
            t.verify()
            self.assertIs(got.exception, t.other_error)
            self.assertEqual(t.reads(), [])
            print(f"Already-finished order {order}, read submissions {t.reads()}")

    def test_partial_submit_cleanup(self):
        t = Early(self, "submit_failure")
        with self.assertRaises(RuntimeError) as got:
            t.execute()
        self.assertIs(got.exception, t.submit_error)
        self.assertEqual(t.errors, [])
        self.assertEqual((t.audits, t.reads()), ([], []))
        self.assertEqual(t.live, 0)
        self.assertTrue(all(f.done() for f in t.futures.values()))
        cancelled = [i for i in (2,3) if t.futures["build",i].cancelled()]
        print(f"Partial submit, stop at shutdown {t.stop_at_shutdown}, queued cancellations {cancelled}")
        self.assertEqual((t.stop_at_shutdown, cancelled), ([True, True], [2,3]))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *sys.argv[2:]], verbosity=2)
