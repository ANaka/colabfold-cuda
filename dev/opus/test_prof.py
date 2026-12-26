"""Run with python3 dev/opus/test_prof.py. Only synthetic intervals, in ms."""
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ProfileTest(unittest.TestCase):
    def profile(self, intervals, *args):
        script = Path(__file__).with_name("prof.py")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.sqlite"
            db = sqlite3.connect(path)
            db.execute("create table StringIds(id, value)")
            db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL(start, end, shortName, gridX, gridY, gridZ)")
            for i, (a, b, name) in enumerate(intervals):
                db.execute("insert into StringIds values (?,?)", (i, name))
                db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?,?,?,1,1,1)",
                           (a * 1000000, b * 1000000, i))
            db.commit()
            db.close()
            return subprocess.check_output([sys.executable, "-B", script, path, *args],
                                           stderr=subprocess.STDOUT, text=True)

    def test_nested_intervals(self):
        # The only gap is 100..120. Both the preceding and last rows end early.
        out = self.profile([(0, 100, "long"), (1, 2, "short"), (90, 94, "nested"),
                            (120, 190, "wide"), (121, 122, "inner")], "1")
        self.assertIn("span 70.0 ms, kernel sum 71.0 ms", out)
        self.assertEqual(len(out.splitlines()), 2)
        self.assertTrue(out.strip().endswith("wide"))

    def test_boundaries(self):
        for rows, span in [
            ([(0, 7, "only")], 7),
            ([(0, 10, "a"), (2, 4, "b"), (10, 14, "c")], 14),
            ([(0, 1, "a"), (4, 6, "b"), (9, 10, "c")], 1),
        ]:
            self.assertIn(f"span {span}.0 ms", self.profile(rows))

    def test_joint(self):
        rows = [(0, 3, "A"), (20, 30, "A"), (20, 28, "A"), (23, 24, "other"),
                (25, 32, "B"), (27, 29, "B"), (32, 33, "A")]
        out = self.profile(rows, "--joint", "A", "B")
        self.assertEqual(out.splitlines()[1],
                         "joint ns: A=11000000 B=7000000 overlap=5000000 union=13000000")
        # Reverse order and clip inside both names. A third name cannot add coverage.
        out = self.profile(rows, "--window-ns", "23500000", "28000001", "--joint", "B", "A")
        self.assertEqual(out.splitlines()[1],
                         "joint ns: A=3000001 B=4500001 overlap=3000001 union=4500001")
        self.assertIn("kernel range [23500000, 28000001) ns, A='B' x 2, B='A' x 2", out)

    def test_joint_early_gap(self):
        # A pause inside the first call exceeds the gap before the second.
        rows = [(0, 1, "init"), (15, 18, "A"), (17, 19, "B"), (22, 24, "A"), (23, 25, "B")]
        out = self.profile(rows, "--joint", "A", "B")
        self.assertIn("estimated after largest gap", out)
        self.assertIn("kernel range [15000000, 25000000) ns, A='A' x 2, B='B' x 2", out)
        out = self.profile(rows, "--joint", "A", "B", "--window-ns", "21000000", "26000000")
        self.assertIn("kernel range [22000000, 25000000) ns, A='A' x 1, B='B' x 1", out)
        self.assertIn("overlap=1000000 union=3000000", out)

    def test_joint_disjoint(self):
        rows = [(1, 3, "left"), (3, 4, "leftAgain"), (5, 9, "right")]
        out = self.profile(rows, "--joint", "left", "right", "--window-ns", "0", "10000000")
        self.assertEqual(out.splitlines()[1],
                         "joint ns: A=2000000 B=4000000 overlap=0 union=6000000")

    def test_joint_invalid(self):
        rows = [(0, 8, "early"), (20, 25, "late")]
        for names, message in [(("late", "late"), "distinct"), (("early", "late"), "no kernel named early")]:
            with self.assertRaises(subprocess.CalledProcessError) as error:
                self.profile(rows, "--joint", *names)
            self.assertIn(message, error.exception.output)
            self.assertNotIn("span ", error.exception.output)

    def test_sequence(self):
        rows = [(0, 100, "first"), (5, 10, "second"), (20, 25, "third"),
                (60, 110, "target"), (115, 117, "last")]
        for name, count, added in [
            ("first", "2", [100000, 0]),
            ("second", "1", [100000, 0]),
            # The first row covers 100 ms even when outside the view. Idle 110..115 is excluded.
            ("target", "2", [0, 0, 10000, 2000]),
        ]:
            out = self.profile(rows, "--seq", name, count)
            self.assertEqual([float(t) for t in re.findall(r"\+\s*([0-9.]+)", out)], added)

    def test_simultaneous_start(self):
        out = self.profile([(1, 3, "short"), (1, 6, "long")], "--seq", "long")
        self.assertEqual(re.findall(r"\+\s*([0-9.]+)\s+(\w+)", out),
                         [("5000.0", "long"), ("0.0", "short")])

    def test_explicit_window(self):
        rows = [(0, 10, "before"), (8, 12, "left"), (12, 13, "middle"),
                (18, 25, "right"), (20, 25, "after")]
        window = ["--window-ns", "10000000", "20000000"]
        out = self.profile(rows, *window)
        self.assertIn("window: span 10.0 ms, kernel sum 5.0 ms", out)
        self.assertNotRegex(out, r"before|after")
        out = self.profile(rows, "--seq", "left", "3", *window)
        self.assertEqual(re.findall(r"\+\s*([0-9.]+)\s+(\w+)", out),
                         [("2000.0", "left"), ("1000.0", "middle"), ("2000.0", "right")])


if __name__ == "__main__":
    unittest.main()
