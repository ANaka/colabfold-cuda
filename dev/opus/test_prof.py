"""Run with python3 dev/opus/test_prof.py. Only synthetic intervals, in ms by default."""
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class OrderTest(unittest.TestCase):
    def audit(self, rows, *args, pid=True):
        # An order check only needs raw kernel metadata.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.sqlite"
            db = sqlite3.connect(path)
            keys = "deviceId,contextId,streamId,start,end,graphNodeId,gridId"
            if pid:
                keys = "globalPid," + keys
            db.execute(f"create table CUPTI_ACTIVITY_KIND_KERNEL({keys})")
            values = ",".join("?" for _ in keys.split(","))
            db.executemany(f"insert into CUPTI_ACTIVITY_KIND_KERNEL values ({values})",
                           [r if pid else r[1:] for r in rows])
            db.commit()
            db.close()
            script = Path(__file__).with_name("prof.py")
            return subprocess.check_output([sys.executable, "-B", script, path, "--check-order", *args],
                                           stderr=subprocess.STDOUT, text=True)

    @staticmethod
    def run_rows(n):
        return [(7, 0, 1, 2, i * 10, i * 10 + 3, 100 - i, 200 - i) for i in range(n)]

    def test_threshold_and_overlapping_end(self):
        rows = self.run_rows(13)
        self.assertNotIn("warning", self.audit(rows[:-1]))
        rows[1] = (*rows[1][:5], 500, *rows[1][6:])
        out = self.audit(rows[::-1], pid=False)
        self.assertIn("deviceId=0 contextId=1 streamId=2, [0, 500) ns, 13 launches", out)
        self.assertIn("1 run, 13 flagged launches", out)

    def test_streams_and_processes(self):
        rows = self.run_rows(15)
        other = [(7, 0, 1, 3, *row[4:]) for row in rows]
        out = self.audit(rows + other)
        self.assertIn("2 runs, 30 flagged launches", out)
        for col in range(4):
            broken = [list(row) for row in rows]
            broken[7][col] += 1
            self.assertNotIn("warning", self.audit(broken))

    def test_breaks_and_restarts(self):
        rows = self.run_rows(27)
        for col, value in ((6, 0), (7, None), (6, 501), (7, 502)):
            broken = [list(row) for row in rows]
            broken[13][col] = value
            out = self.audit(broken)
            self.assertIn("2 runs, 26 flagged launches", out)
        tied = [list(row) for row in rows]
        tied[13][4] = tied[12][4]
        self.assertIn("2 runs, 27 flagged launches", self.audit(tied))
        # A missing ID between otherwise consecutive rows must break the run.
        self.assertNotIn("warning", self.audit(rows[:18] + [(7, 0, 1, 2, 75, 76, 0, 0)]))

    def test_equal_real_stream_id_breaks_chain(self):
        # SQLite and groupby keep 2.0 beside 2. Check every row in the group.
        rows = [list(row) for row in self.run_rows(27)]
        rows[13][3] = 2.0
        for pid in (False, True):
            self.assertIn("2 runs, 26 flagged launches", self.audit(rows, pid=pid))

    def test_empty_and_conflicting_options(self):
        with self.assertRaises(subprocess.CalledProcessError) as exc:
            self.audit([])
        self.assertIn("no kernel intervals found", exc.exception.output)
        for args in (("--window-ns", "0", "5"), ("--last-from", "A"), ("--seq", "A")):
            with self.assertRaises(subprocess.CalledProcessError):
                self.audit(self.run_rows(13), *args)


class ProfileTest(unittest.TestCase):
    def test_order_check_missing_ids(self):
        with self.assertRaises(subprocess.CalledProcessError) as exc:
            self.profile([(0, 1, "A")], "--check-order")
        self.assertIn("missing deviceId, contextId, streamId, graphNodeId, gridId", exc.exception.output)

    def profile(self, intervals, *args, devices=None, processes=None, ns_per_unit=1000000, nocase=False):
        script = Path(__file__).with_name("prof.py")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.sqlite"
            db = sqlite3.connect(path)
            collation = " collate nocase" if nocase else ""
            db.execute(f"create table StringIds(id, value{collation})")
            db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL(start, end, shortName, gridX, gridY, gridZ)")
            for i, (a, b, name) in enumerate(intervals):
                if name is not None:
                    db.execute("insert into StringIds values (?,?)", (i, name))
                db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?,?,?,1,1,1)",
                           (a * ns_per_unit, None if b is None else b * ns_per_unit, i))
            for key, values in (("deviceId", devices), ("globalPid", processes)):
                if values is not None:
                    self.assertEqual(len(values), len(intervals))
                    db.execute(f"alter table CUPTI_ACTIVITY_KIND_KERNEL add column {key} integer")
                    db.executemany(f"update CUPTI_ACTIVITY_KIND_KERNEL set {key}=? where shortName=?",
                                   [(value, i) for i, value in enumerate(values)])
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

    def test_empty_intervals_do_not_split_gaps(self):
        # The largest gap is 10..30, even with a launch at 20 covering no time.
        rows = [(0, 10, "old"), (20, 20, "point"), (30, 40, "A"), (55, 65, "B")]
        out = self.profile(rows, "--joint", "A", "B")
        self.assertIn("span 35.0 ms, kernel sum 20.0 ms", out)
        self.assertIn("A=10000000 B=10000000 overlap=0 union=20000000", out)

    def test_empty_intervals_do_not_create_gaps(self):
        for middle in [(40, 50, "B"), (40, 40, "B")]:
            rows = [(0, 0, "A"), middle, (100, 100, "A")]
            out = self.profile(rows, "--joint", "A", "B")
            self.assertIn("no gap, whole trace", out)
            self.assertIn("A='A' x 2, B='B' x 1", out)

    def test_top_after_repeated_equal_gaps(self):
        # The third 5 ms gap wins. The trailing point extends the span only.
        rows = [(0, 3, "old"), (3, 4, "old"), (9, 10, "old"), (15, 16, "old"),
                (21, 22, "B"), (22, 24, "A"), (24, 25, "B"), (80, 80, "point")]
        header, *table = self.profile(rows).splitlines()
        self.assertIn("span 59.0 ms, kernel sum 4.0 ms", header)
        # Equal duration totals retain first-seen order in the selected group.
        self.assertEqual([(r.split()[-1], int(r.split()[2])) for r in table],
                         [("B", 2), ("A", 1), ("point", 1)])

    def test_top_singleton_after_multiple_resets(self):
        rows = [(0, 2, "A"), (1, 2, "B"), (8, 10, "A"), (9, 9, "point"),
                (16, 17, "A"), (23, 26, "B")]
        header, row = self.profile(rows).splitlines()
        self.assertIn("span 3.0 ms, kernel sum 3.0 ms", header)
        self.assertEqual(row.split(), ["3.0", "ms", "1", "3000.00", "us", "B"])

    def test_top_points_only(self):
        header, *table = self.profile([(2, 2, "B"), (5, 5, "A"), (9, 9, "B")]).splitlines()
        self.assertIn("span 7.0 ms, kernel sum 0.0 ms (no gap, whole trace)", header)
        self.assertEqual([(row.split()[-1], row.split()[2]) for row in table],
                         [("B", "2"), ("A", "1")])

    def test_top_points_delay_arithmetic_until_gap_checks(self):
        rows = [("a", "a", "A"), ("b", "b", "B"), (b"x", b"y", "C")]
        with self.assertRaises(subprocess.CalledProcessError) as cm:
            self.profile(rows, ns_per_unit=1)
        self.assertIn("unsupported operand type(s) for -: 'bytes' and 'bytes'", cm.exception.output)

    def test_gap_precision(self):
        # INTEGER can compare greater than REAL while their difference rounds to zero.
        n = 1 << 53
        for end, expected in [(float(n), ["A", "B"]), (n, ["B"])]:
            rows = [(0, end, "A"), (n + 1, n + 7, "B")]
            table = self.profile(rows, ns_per_unit=1).splitlines()[1:]
            self.assertEqual([line.split()[-1] for line in table], expected)

    def test_validation_before_gap(self):
        rows = [(0, 1, None), (5, 4, "bad"), (100, 110, "last")]
        for devices, processes, key in [([0, 0, 1], [7, 8, 8], "deviceId"),
                                        (None, [7, 8, 8], "globalPid"),
                                        (None, None, "shortName")]:
            with self.assertRaises(subprocess.CalledProcessError) as err:
                self.profile(rows, devices=devices, processes=processes)
            self.assertIn(key, err.exception.output)

    def test_reversed_durations(self):
        # Equal integer totals near the half-unit rounding point for ms or mean us.
        for durations in ([16656, 16672, 16672], [1088] * 9 + [1104] * 7):
            rows, t = [], 0
            for name, values in (("A", durations), ("B", reversed(durations))):
                for ns in values:
                    rows.append((t, t + ns, name))
                    t += ns
            table = self.profile(rows, ns_per_unit=1).splitlines()[1:]
            a, b = (line.split() for line in table)
            self.assertEqual([a[-1], b[-1]], ["A", "B"])
            self.assertEqual(a[:-1], b[:-1])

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

    def test_joint_duplicate_launches(self):
        rows = [(0, 7, "A"), (0, 7, "A"), (0, 7, "B"), (2, 6, "B"),
                (6, 10, "B"), (8, 11, "A"), (8, 11, "A")]
        out = self.profile(rows, "--joint", "A", "B", ns_per_unit=1)
        self.assertIn("A='A' x 4, B='B' x 3", out)
        self.assertEqual(out.splitlines()[1], "joint ns: A=10 B=10 overlap=9 union=11")

    def test_joint_mixed_endpoints(self):
        # A zero-length REAL contributes integer zero. Adding 0.0 instead loses one ns.
        n = 1 << 53
        rows = [(0, 1, "other"), (1.5, 1.5, "A"), (2, n + 3, "A"), (2, 3, "B")]
        out = self.profile(rows, "--joint", "A", "B", "--window-ns", "0", str(n + 4), ns_per_unit=1)
        self.assertEqual(out.splitlines()[1], f"joint ns: A={n + 1} B=1 overlap=1 union={n + 1}")

    def test_joint_window_real_suffix(self):
        # A late REAL switches to Python's sum() even after an integer prefix.
        rows = [(0, 3, "B"), (0, 1, "A"), (1.0, 1.1, "A"), (1.2, 2.1, "A"), (2.2, 2.4, "A")]
        out = self.profile(rows, "--joint", "A", "B", "--window-ns", "0", "4", ns_per_unit=1)
        total = sum([1, 1.1 - 1.0, 2.1 - 1.2, 2.4 - 2.2])
        self.assertEqual(out.splitlines()[1], f"joint ns: A={total} B=3 overlap={total + 3 - 3} union=3")

    def test_joint_early_gap(self):
        # A pause inside the first call exceeds the gap before the second.
        rows = [(0, 1, "init"), (15, 18, "A"), (17, 19, "B"), (22, 24, "A"), (23, 25, "B")]
        out = self.profile(rows, "--joint", "A", "B")
        self.assertIn("estimated after largest gap", out)
        self.assertIn("kernel range [15000000, 25000000) ns, A='A' x 2, B='B' x 2", out)
        out = self.profile(rows, "--joint", "A", "B", "--window-ns", "21000000", "26000000")
        self.assertIn("kernel range [22000000, 25000000) ns, A='A' x 1, B='B' x 1", out)
        self.assertIn("overlap=1000000 union=3000000", out)

    def test_joint_latest_equal_gap_resets_real_prefix(self):
        # Discard an overlapping REAL pair, then two consecutive singletons.
        # The point at 31 doesn't split the final gap and the one at 60
        # extends the selected span without adding coverage.
        rows = [(0, 1.5, "A"), (1, 2, "B"), (12, 13, "A"), (23, 24, "B"),
                (31, 31, "A"), (34, 38, "A"), (35, 39, "B"), (36, 42, "other"),
                (41, 43, "A"), (60, 60, "B")]
        header, totals = self.profile(rows, "--joint", "A", "B").splitlines()
        self.assertIn("span 26.0 ms, kernel sum 16.0 ms", header)
        self.assertIn("kernel range [34000000, 60000000) ns, A='A' x 2, B='B' x 2", header)
        self.assertEqual(totals, "joint ns: A=6000000 B=4000000 overlap=3000000 union=7000000")

    def test_joint_final_group_singleton(self):
        with self.assertRaises(subprocess.CalledProcessError) as err:
            self.profile([(0, 1, "A"), (0, 2, "B"), (12, 13, "B")], "--joint", "B", "A")
        self.assertEqual(err.exception.output.strip(), "no kernel named A in last fold")

    def test_joint_checks_sources_before_malformed_point(self):
        rows = [(0, 2, "A"), ("t", "t", "A"), ("t", "t", "B")]
        with self.assertRaises(subprocess.CalledProcessError) as err:
            self.profile(rows, "--joint", "A", "B", processes=[1, 1, 2], ns_per_unit=1)
        self.assertEqual(err.exception.output.strip(), "expected one non-null globalPid in selected kernel intervals")

    def test_last_from(self):
        # The largest idle gap is before the cold call. A crossing launch
        # belongs to that call, but both launches tied with the marker count.
        rows = [(0, 1, "init"), (20, 21, "start"), (21, 27, "cold"),
                (25, 26, "start"), (25, 28, "A"), (27, 29, "B"), (30, 31, "start2")]
        out = self.profile(rows, "--last-from", "start")
        self.assertIn("last of 2 'start' launches at 25000000 ns", out)
        self.assertIn("span 6.0 ms, kernel sum 7.0 ms", out)
        self.assertNotIn("cold", out)
        out = self.profile(rows, "--joint", "A", "B", "--last-from", "start")
        self.assertIn("overlap=1000000 union=4000000", out)
        out = self.profile(rows, "--last-from", "start", "--seq", "B", "1")
        self.assertNotIn("cold", out)
        self.assertEqual([line.split("(", 1)[0].split()[-1] for line in out.splitlines()],
                         ["A", "start", "B"])

    def test_last_from_tied_markers(self):
        t = (1 << 53) + 1
        rows = [(t - 1, t + 9, "early"), (t, t + 6, "A"),
                (t, t + 5, "mark"), (t, t + 4, "mark"), (t + 90, t + 93, "B")]
        out = self.profile(rows, "--last-from", "mark", "--joint", "A", "mark", ns_per_unit=1)
        self.assertIn(f"last of 2 'mark' launches at {t} ns", out)
        self.assertIn("A='A' x 1, B='mark' x 2", out)
        self.assertIn("overlap=5 union=6", out)

    def test_last_from_resets_joint_coverage(self):
        # The first A covers the entire second call. Its end, fractional
        # contributions and the prefix-only name must all be forgotten.
        rows = [(0, 1, "mark"), (1.25, 100.5, "A"), (2, 30, "B"), (3, 4, "prefixOnly"),
                (10, 19, "B"), (10, 15, "mark"), (10, 12, "mark"),
                (11, 14, "A"), (18, 24, "A"), (18, 20, "B")]
        args = ("--last-from", "mark")
        out = self.profile(rows, *args)
        self.assertIn("span 14.0 ms, kernel sum 27.0 ms", out)
        self.assertNotIn("prefixOnly", out)
        out = self.profile(rows, *args, "--joint", "A", "B")
        self.assertIn("last of 3 'mark' launches at 10000000 ns", out)
        self.assertIn("A='A' x 2, B='B' x 2", out)
        self.assertIn("overlap=5000000 union=14000000", out)

    def test_last_from_marker_in_final_start_group(self):
        rows = [(1, 8, "mark"), (2, 50, "A"), (8, 20, "B"), (8, 12, "mark")]
        out = self.profile(rows, "--last-from", "mark", "--joint", "B", "mark")
        self.assertIn("kernel range [8000000, 20000000) ns", out)
        self.assertIn("overlap=4000000 union=12000000", out)
        with self.assertRaises(subprocess.CalledProcessError) as cm:
            self.profile(rows, "--last-from", "mark", "--joint", "A", "B")
        self.assertIn("no kernel named A in last fold", cm.exception.output)

    def test_last_from_validates_prefix(self):
        for prefix, kwargs, message in [
            ((0, 1, "A"), {"processes": [7, 8]}, "globalPid"),
            ((0, 1, "A"), {"devices": [None, 0]}, "deviceId"),
            ((0, 1, None), {}, "shortName"),
            ((1, 0, "A"), {}, "end precedes start"),
        ]:
            with self.assertRaises(subprocess.CalledProcessError) as cm:
                self.profile([prefix, (2, 3, "mark")], "--last-from", "mark", **kwargs)
            self.assertIn(message, cm.exception.output)

    def test_last_from_invalid(self):
        rows = [(1, 2, "start")]
        for args, message in [
            (["--last-from", "star"], "no kernel named star"),
            (["--last-from", "start", "--window-ns", "0", "9"], "not allowed"),
        ]:
            with self.assertRaises(subprocess.CalledProcessError) as cm:
                self.profile(rows, *args)
            self.assertIn(message, cm.exception.output)

    def test_joint_window_span_includes_other_names(self):
        rows = [(0, 12, "other"), (3, 7, "A"), (6, 9, "B")]
        out = self.profile(rows, "--joint", "A", "B", "--window-ns", "1000000", "11000000")
        self.assertIn("span 10.0 ms, kernel sum 17.0 ms", out)
        self.assertIn("kernel range [1000000, 11000000) ns, A='A' x 1, B='B' x 1", out)
        self.assertEqual(out.splitlines()[1],
                         "joint ns: A=4000000 B=3000000 overlap=1000000 union=6000000")

    def test_joint_disjoint(self):
        rows = [(1, 3, "left"), (3, 4, "leftAgain"), (5, 9, "right")]
        out = self.profile(rows, "--joint", "left", "right", "--window-ns", "0", "10000000")
        self.assertEqual(out.splitlines()[1],
                         "joint ns: A=2000000 B=4000000 overlap=0 union=6000000")

    def test_mixed_sources(self):
        # Complete overlap in trace time can be two independent GPUs or jobs.
        rows = [(2, 8, "A"), (2, 8, "B")]
        for arguments in [(), ("--seq", "B"), ("--joint", "A", "B")]:
            for devices, processes, key in [([0, 1], None, "deviceId"),
                                            ([0, 0], [11, 22], "globalPid"),
                                            (None, [None, None], "globalPid")]:
                with self.subTest(arguments=arguments, key=key):
                    with self.assertRaises(subprocess.CalledProcessError) as err:
                        self.profile(rows, *arguments, devices=devices, processes=processes)
                    self.assertIn(key, err.exception.output)
                    self.assertNotIn("span ", err.exception.output)

    def test_foreign_kernel_bridges_gap(self):
        # X changes the largest gap but disappears from the resulting fold.
        rows = [(0, 1, "A"), (1, 10, "X"), (10, 11, "B"), (15, 17, "A"), (16, 18, "B")]
        view = ["--joint", "A", "B"]
        self.assertIn("B='B' x 1", self.profile(rows, *view))
        for column in ("devices", "processes"):
            ids = {column: [0, 1, 0, 0, 0]}
            with self.subTest(column=column):
                with self.assertRaises(subprocess.CalledProcessError) as err:
                    self.profile(rows, *view, **ids)
                self.assertIn("expected one non-null", err.exception.output)
                out = self.profile(rows, *view, "--window-ns", "10000000", "18000000", **ids)
                self.assertIn("B='B' x 2", out)

    def test_invalid_timestamps_before_last_group(self):
        for row, message in [((2, None, None), "kernel shortName missing from StringIds in selected intervals"),
                             ((3, 2, "bad"), "kernel end precedes start")]:
            with self.subTest(row=row):
                with self.assertRaises(subprocess.CalledProcessError) as err:
                    self.profile([(0, 1, "first"), row, (100, 110, "last")])
                self.assertEqual(err.exception.output.strip(), message)

    def test_missing_string_id(self):
        # An inner join would hide the foreign kernel before the identity check.
        rows = [(0, 1, None), (1, 3, "A"), (2, 4, "B")]
        pid = 7 + (1 << 32)
        for ids, message in [({"devices": [0, 1, 1]}, "deviceId"),
                             ({"processes": [7, pid, pid]}, "globalPid"),
                             ({"processes": [pid] * 3}, "shortName")]:
            with self.subTest(message=message):
                with self.assertRaises(subprocess.CalledProcessError) as err:
                    self.profile(rows, **ids)
                self.assertIn(message, err.exception.output)
                out = self.profile(rows, "--joint", "A", "B", "--window-ns", "1000000", "4000000", **ids)
                self.assertIn("overlap=1000000 union=3000000", out)

    def test_sources_in_window(self):
        rows = [(1, 3, "other"), (2, 8, "A"), (3, 9, "B"), (8, 12, "other")]
        ids = dict(devices=[1, 0, 0, 2], processes=[7, 8, 8, 9])
        window = ["--window-ns", "3000000", "8000000"]
        out = self.profile(rows, "--joint", "A", "B", *window, **ids)
        self.assertIn("overlap=5000000 union=5000000", out)
        self.assertEqual(self.profile(rows, "--seq", "B", *window, **ids),
                         self.profile(rows, "--seq", "B", *window))
        # One ns on the other GPU now enters the selected window.
        with self.assertRaises(subprocess.CalledProcessError) as err:
            self.profile(rows, "--window-ns", "2999999", "8000000", **ids)
        self.assertIn("deviceId", err.exception.output)

    def test_joint_invalid(self):
        rows = [(0, 8, "early"), (20, 25, "late")]
        for names, message in [(("late", "late"), "distinct"), (("early", "late"), "no kernel named early")]:
            with self.assertRaises(subprocess.CalledProcessError) as error:
                self.profile(rows, "--joint", *names)
            self.assertIn(message, error.exception.output)
            self.assertNotIn("span ", error.exception.output)

    def test_full_names(self):
        # The variants match stage for 34 characters and each other for 80.
        stage = "demo::copy::vectorized_store_stage"
        prefix = stage + "_shared_to_global_contiguous_aligned_threads_"
        a, b = prefix + "16", prefix + "128"
        rows = [(0, 1, a), (1, 6, b), (6, 8, a), (8, 10, stage), (10, 11, "copy")]
        table = [line.split() for line in self.profile(rows).splitlines()[1:]]
        self.assertEqual([(r[-1], r[2]) for r in table],
                         [(b, "1"), (a, "2"), (stage, "1"), ("copy", "1")])
        seq = self.profile(rows, "--seq", table[0][-1], "4")
        self.assertEqual(re.findall(r"\+\s*[\d.]+\s+(\S+)", seq), [a, b, a, stage, "copy"])
        self.assertTrue(seq.splitlines()[-1].endswith("copy".ljust(34) + " (1, 1, 1)"))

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

    def test_sequence_repeated_name_after_many_distinct_launches(self):
        # An offscreen launch covers both context rows and most of the
        # middle match. Keep its end even across a long nested prefix.
        rows = [(0, 2000, "outer"), (2, 3, "target")]
        rows.extend((i, i + 1, f"k{i}") for i in range(3, 1053))
        rows.extend([(1205, 2003, "target"), (2006, 2008, "target")])
        out = self.profile(rows, "--seq", "target", "2", processes=[9999] * len(rows))
        self.assertEqual(re.findall(r"\+\s*([0-9.]+)\s+(\w+)", out),
                         [("0.0", "k1051"), ("0.0", "k1052"),
                          ("3000.0", "target"), ("2000.0", "target")])
        self.assertTrue(all(line.endswith("(1, 1, 1)") for line in out.splitlines()))

    def test_sequence_window_counts_only_clipped_matches(self):
        rows = [(0, 1, "K"), (2, 3, "K"), (3, 20, "outer"), (5, 6, "K"),
                (7, 8, "x"), (8, 9, "y"), (9, 21, "K"), (21, 22, "K"), (22, 23, "K")]
        out = self.profile(rows, "--seq", "K", "1", "--window-ns", "4000000", "22000000")
        self.assertEqual(re.findall(r"\+\s*([0-9.]+)\s+(\w+)", out),
                         [("0.0", "x"), ("0.0", "y"), ("1000.0", "K")])

    def test_sequence_exact_name_count(self):
        # SQL must count the same exact matches as the Python display pass.
        rows = [(0, 1, "k"), (1, 2, "k"), (2, 3, "K"), (3, 4, "k")]
        out = self.profile(rows, "--seq", "K", "1", nocase=True)
        self.assertEqual(re.findall(r"\+\s*[0-9.]+\s+(\w+)", out), ["k", "k", "K"])

    def test_sequence_even_count_and_ties(self):
        rows = [(0, 1, "K"), (1, 2, "K"), (2, 3, "K"), (2, 6, "long"), (7, 8, "K")]
        out = self.profile(rows, "--seq", "K", "1")
        self.assertEqual(re.findall(r"\+\s*([0-9.]+)\s+(\w+)", out),
                         [("1000.0", "K"), ("4000.0", "long"), ("0.0", "K")])

    def test_sequence_validates_hidden_tail(self):
        for tail, devices, message in [((7, 8, "away"), [0, 0, 1], "deviceId"),
                                       ((7, 8, None), None, "shortName"),
                                       ((8, 7, "away"), None, "kernel end precedes start")]:
            with self.subTest(tail=tail):
                with self.assertRaises(subprocess.CalledProcessError) as err:
                    self.profile([(1, 2, "K"), (3, 4, "x"), tail], "--seq", "K", "1", devices=devices)
                self.assertIn(message, err.exception.output)

    def test_sequence_counts_only_final_marker_suffix(self):
        # The marker sorts behind longer ties. The hidden outer row still
        # covers the visible context, but the old crossing row is excluded.
        rows = [(0, 100, "old"), (0, 1, "M"), (1, 2, "T"), (2, 3, "T"),
                (10, 30, "outer"), (10, 16, "T"), (10, 11, "M"), (12, 14, "T"),
                (14, 15, "m"), (15, 31, "T"), (32, 34, "T")]
        out = self.profile(rows, "--last-from", "M", "--seq", "T", "2", nocase=True)
        self.assertEqual(re.findall(r"\+\s*([0-9.]+)\s+(\w+)", out),
                         [("0.0", "T"), ("0.0", "m"), ("1000.0", "T"), ("2000.0", "T")])

    def test_sequence_checks_sources_before_marker(self):
        rows = [(1, 10, "old"), (5, 7, "mark"), (6, 9, "target")]
        with self.assertRaises(subprocess.CalledProcessError) as err:
            self.profile(rows, "--last-from", "mark", "--seq", "target", processes=[2, 3, 3])
        self.assertEqual(err.exception.output.strip(), "expected one non-null globalPid in selected kernel intervals")

    def test_simultaneous_start(self):
        out = self.profile([(1, 3, "short"), (1, 6, "long")], "--seq", "long")
        self.assertEqual(re.findall(r"\+\s*([0-9.]+)\s+(\w+)", out),
                         [("5000.0", "long"), ("0.0", "short")])

    def test_top_window_ties_and_gaps(self):
        # Clipping ties B with A. Keep both sides of the gap and the latest end.
        rows = [(0, 8, "B"), (0, 5, "A"), (3, 6, "A"), (11, 15, "late"), (12, 13, "inner")]
        out = self.profile(rows, "2", "--window-ns", "1000000", "14000000")
        self.assertIn("span 13.0 ms, kernel sum 18.0 ms", out)
        table = [line.split() for line in out.splitlines()[1:]]
        self.assertEqual([(r[-1], r[2]) for r in table], [("B", "1"), ("A", "2")])

    def test_top_window_validation(self):
        window = ["--window-ns", "1000000", "8000000"]
        for devices, last, message in [([0, 0, 1], None, "deviceId"),
                                       (None, None, "shortName"),
                                       (None, "last", "kernel end precedes start")]:
            rows = [(0, 4, "ok"), (4, 3, "bad"), (6, 7, last)]
            with self.assertRaises(subprocess.CalledProcessError) as err:
                self.profile(rows, *window, devices=devices)
            self.assertIn(message, err.exception.output)

    def test_window_validates_before_clipping(self):
        window = ["--window-ns", "0", "10"]
        rows = [(0, 1, "A"), (1, 2.5, "B")]
        for view in ((), ("--joint", "A", "B"), ("--seq", "A", "1")):
            for bad in ((2, "unknown"), (2, b"x"), (2, float("inf")), (-float("inf"), 1)):
                with self.subTest(view=view, bad=bad):
                    with self.assertRaises(subprocess.CalledProcessError) as err:
                        self.profile([*rows, (*bad, "X")], *window, *view, ns_per_unit=1)
                    self.assertEqual(err.exception.output.strip(), "expected finite numeric kernel timestamps")
        # Keep the original selection and check source and name errors first.
        for devices, key in [([0, 1], "deviceId"), ([0, 0], "shortName")]:
            with self.assertRaises(subprocess.CalledProcessError) as err:
                self.profile([(0, "unknown", "A"), (1, 2, None)], *window, ns_per_unit=1, devices=devices)
            self.assertIn(key, err.exception.output)
        out = self.profile([*rows, (10, "unknown", None)], *window, "--joint", "A", "B", ns_per_unit=1)
        self.assertIn("A=1 B=1.5 overlap=0.0 union=2.5", out)
        out = self.profile([(-1, 1, "A"), (1, 20, "B")], *window, "--joint", "A", "B", ns_per_unit=1)
        self.assertIn("A=1 B=9 overlap=0 union=10", out)
        out = self.profile([(0.0, 1, "A"), (1, 10.0, "B")], *window, "--joint", "A", "B", ns_per_unit=1)
        self.assertIn("kernel range [0.0, 10) ns", out)

    def test_timestamp_errors(self):
        # M is outside the sequence display, but an infinite prefix would
        # silently reduce the added time for A, B and T to zero.
        hidden = [(0, float("inf"), "M"), (1, 2, "A"), (2, 3, "B"), (3, 4, "T")]
        for view, rows in [
            ([], [(0, None, "A")]),
            ([], [(float("-inf"), 1, "A")]),
            (["--joint", "M", "A"], hidden),
            (["--seq", "T", "1"], hidden),
            (["--last-from", "M", "--seq", "T", "1"], hidden),
            (["--window-ns", "0", "10"], [(2, 1, "B"), (3, "unknown", "A")]),
        ]:
            with self.assertRaises(subprocess.CalledProcessError) as err:
                self.profile(rows, *view, ns_per_unit=1)
            self.assertEqual(err.exception.output.strip(), "expected finite numeric kernel timestamps")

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


class NameDiagnosticTest(unittest.TestCase):
    SCRIPT = Path(__file__).with_name("prof.py")
    MS = 1_000_000

    def make_trace(self, rows, ids=(), column="demangledName integer", encoding="UTF-8"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "trace.sqlite"
        with sqlite3.connect(path) as db:
            db.execute(f"pragma encoding = '{encoding}'")
            db.execute("create table StringIds(id, value)")
            db.executemany("insert into StringIds values (?, ?)",
                           [(1, "flashGrid2R"), (2, "mark"), (3, "other"), *ids])
            optional = f", {column}" if column else ""
            db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL("
                       "start, end, shortName, gridX, gridY, gridZ, deviceId, globalPid" + optional + ")")
            for start, stop, short, full in rows:
                values = (start, stop, short, 22, 512, 1, 0, 7)
                if column:
                    values += full if isinstance(full, tuple) else (full,)
                marks = ",".join("?" for _ in values)
                db.execute(f"insert into CUPTI_ACTIVITY_KIND_KERNEL values ({marks})", values)
        return path

    def run_prof(self, trace, *args):
        return subprocess.check_output([sys.executable, "-B", self.SCRIPT, trace, *args],
                                       stderr=subprocess.STDOUT, text=True)

    def diagnostic(self, trace, *args):
        plain = self.run_prof(trace, *args)
        annotated = self.run_prof(trace, *args, "--diagnose-names")
        self.assertTrue(annotated.startswith(plain), annotated)
        return plain, annotated[len(plain):]

    def test_423_and_97_shared_name_and_grid(self):
        a = "void flashGrid2R<32, 2, __half>"
        b = "void flashGrid2R<16, 2, __half>"
        rows = [(0, 0, 2, 13), (0, self.MS, 1, 12), (100 * self.MS, 100 * self.MS, 2, 13)]
        for i in range(520):
            rows.append(((100 + i) * self.MS, (101 + i) * self.MS, 1, 10 if i < 423 else 11))
        # A collision below the displayed top row must stay out of the diagnostic.
        rows.extend([(105 * self.MS, 105 * self.MS, 3, 12),
                     (106 * self.MS, 106 * self.MS, 3, 13)])
        trace = self.make_trace(rows, [(10, a), (11, b), (12, "previous_fold"), (13, "hidden")])
        opts = ((), ("--last-from", "mark"),
                ("--window-ns", str(100 * self.MS + 500_000), str(620 * self.MS - 250_000)))
        for option in opts:
            with self.subTest(option=option):
                plain, diagnostic = self.diagnostic(trace, "1", *option)
                self.assertRegex(plain, r"520 +[0-9.]+ us +flashGrid2R")
                self.assertIn("ambiguous: flashGrid2R (520 launches, demangledName, same grid (22, 512, 1), 0 missing)",
                              diagnostic)
                self.assertNotIn("previous_fold", diagnostic)
                self.assertNotIn("other", diagnostic)
                expected = ("422.5", "96.8") if option and option[0] == "--window-ns" else ("423.0", "97.0")
                self.assertRegex(diagnostic, rf"{re.escape(expected[0])} ms +423 +[0-9.]+ us +{re.escape(a)}")
                self.assertRegex(diagnostic, rf"{re.escape(expected[1])} ms +97 +[0-9.]+ us +{re.escape(b)}")

    def test_missing_ambiguous_ids_and_utf8(self):
        trace = self.make_trace([(i, i + 1, 1, i + 10) for i in range(5)],
                                [(10, "NameA"), (11, "namea"), (12, "duplicate-a"), (12, "duplicate-b")])
        with sqlite3.connect(trace) as db:
            db.execute("insert into StringIds values (13, cast(x'ff' as text))")
        plain, diagnostic = self.diagnostic(trace)
        self.assertRegex(plain, r"5 +[0-9.]+ us +flashGrid2R")
        self.assertIn("3 missing", diagnostic)
        self.assertIn("NameA", diagnostic)
        self.assertIn("namea", diagnostic)
        self.assertRegex(diagnostic, r"3 +[0-9.]+ us +<missing>")
        self.assertNotIn("duplicate-", diagnostic)

    def test_comparable_column_and_inline_names(self):
        trace = self.make_trace([(0, 1, 1, (10, "name-a")), (1, 2, 1, (10, "name-b"))],
                                [(10, "template")], "demangledName integer, mangledName text")
        _, diagnostic = self.diagnostic(trace)
        self.assertIn("2 launches, mangledName", diagnostic)
        self.assertIn("name-a", diagnostic)
        self.assertIn("name-b", diagnostic)

    def test_utf16_full_names(self):
        for encoding in ("UTF-16le", "UTF-16be"):
            with self.subTest(encoding=encoding):
                trace = self.make_trace([(0, 1, 1, 10), (1, 2, 1, 11)],
                                        [(10, "foo<π>"), (11, "foo<λ>")], encoding=encoding)
                _, diagnostic = self.diagnostic(trace)
                self.assertIn("ambiguous: flashGrid2R (2 launches", diagnostic)
                self.assertIn("foo<π>", diagnostic)
                self.assertIn("foo<λ>", diagnostic)

    def test_unknown_full_name_is_missing(self):
        trace = self.make_trace([(0, 1, 1, 0), (1, 2, 1, 10), (2, 3, 1, 0), (3, 4, 1, 10)],
                                [(0, "[Unknown]"), (10, "void flashGrid2R<32>")])
        _, diagnostic = self.diagnostic(trace)
        self.assertIn("unresolved: flashGrid2R (4 launches", diagnostic)
        self.assertIn("2 missing", diagnostic)
        self.assertIn("void flashGrid2R<32>", diagnostic)
        self.assertIn("<missing>", diagnostic)
        self.assertNotIn("[Unknown]", diagnostic)

    def test_no_metadata_and_no_other_views(self):
        trace = self.make_trace([(0, 1, 1, None), (1, 2, 1, None)], column="")
        _, diagnostic = self.diagnostic(trace)
        self.assertEqual(diagnostic, "name diagnostic: unavailable (no full-name columns)\n")
        for option in (("--seq", "flashGrid2R"), ("--joint", "flashGrid2R", "other"), ("--check-order",)):
            with self.assertRaises(subprocess.CalledProcessError) as failure:
                self.run_prof(trace, "--diagnose-names", *option)
            self.assertIn("only applies to the summary table", failure.exception.output)


if __name__ == "__main__":
    unittest.main()
