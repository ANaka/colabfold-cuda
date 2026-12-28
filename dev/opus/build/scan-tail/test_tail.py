"""Portable synthetic checks. Run python3 -IBS test_tail.py -v."""
import json
from pathlib import Path
import runpy
import unittest

check = runpy.run_path(str(Path(__file__).with_name("check_tail.py")))["check"]


def record(builds, scans, joined, elapsed, attempt=1, ready=False, new=0):
    return dict(compile_ns=builds, scan_ns=scans, joined_ns=joined, tail_ms=elapsed/1_000_000,
                attempt=attempt, ready=ready, new_pins=new)


def line(row):
    return "WARP_SCAN_TAIL " + json.dumps(row)


class Timing(unittest.TestCase):
    def setUp(self):
        self.base = record({0:[100,109], 1:[60,68], 2:[95,96], 3:[80,82]},
                           {3:[115,123], 1:[90,106], 2:[98,111]}, 130, 23)

    def test_overlap_and_gaps(self):
        [t] = check([line(self.base)], sides=3)
        self.assertEqual(t["after_compiler_wrapper"], dict(elapsed_ns=23, active_ns=19, gap_ns=4, peak_scans=2))
        self.assertEqual(t["after_compile_callback"], dict(elapsed_ns=14, active_ns=10, gap_ns=4, peak_scans=1))
        self.assertEqual(t["join_residual_ns"], 7)
        with self.assertRaisesRegex(ValueError, "barrier"):
            check([line(self.base)], barrier=True)

    def test_ready_gap(self):
        row = record({0:[45,50], 1:[41,42], 2:[43,44]}, {1:[80,86], 2:[82,90]}, 95, 45, ready=True)
        [t] = check([line(row)], sides=2)
        self.assertEqual(t["after_compiler_wrapper"], dict(elapsed_ns=45, active_ns=10, gap_ns=35, peak_scans=2))

    def test_reused_side_and_rescan(self):
        one = record({0:[50,50], 1:[44,45], 2:[37,39]}, {1:[48,59], 2:[46,57]}, 60, 9, new=1)
        two = record({0:[66,68], 1:[61,62]}, {1:[63,70], 2:[68,74]}, 75, 8, attempt=2)
        a,b = check([line(one), line(two)], sides=2)
        self.assertEqual(a["after_compiler_wrapper"]["active_ns"], 9)
        self.assertEqual(b["after_compiler_wrapper"]["active_ns"], 8)
        self.assertEqual(b["reused_sides"], [2])
        with self.assertRaisesRegex(ValueError, "unsettled"):
            check([line(one)])
        two["scan_ns"][2] = [59,74]
        with self.assertRaisesRegex(ValueError, "bounds"):
            check([line(one),line(two)])

    def test_scan_finished_before_main_or_before_cleanup(self):
        for end in (95, 100, 103):
            row = record({0:[100,110],1:[75,75]}, {1:[80,end]}, 111, max(0,end-100))
            [t] = check([line(row)])
            self.assertEqual(t["after_compile_callback"]["elapsed_ns"], 0)
            self.assertEqual(t["after_compiler_wrapper"]["active_ns"], max(0,end-100))

    def test_barrier_and_control(self):
        row = record({0:[100,101],1:[75,80]}, {1:[101,105]}, 108, 5)
        self.assertEqual(len(check([line(row)], barrier=True)), 1)
        self.assertEqual(check(["normal output"], off=True), [])
        with self.assertRaisesRegex(ValueError, "control"):
            check([line(row)], off=True)

    def test_incomplete_or_inconsistent(self):
        for changes in [dict(tail_ms=0), dict(attempt=2), dict(ready=True), dict(joined_ns=122),
                        dict(scan_ns={1:[70,90]}), dict(compile_ns={1:[20,40]}),
                        dict(scan_ns={1:[90,80],2:[98,111],3:[115,123]}),
                        dict(scan_ns={1:[66,90],2:[98,111],3:[115,123]})]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check([line(dict(self.base, **changes))], sides=3)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            check(['WARP_SCAN_TAIL {"attempt":1,"attempt":2}'])


if __name__ == "__main__":
    unittest.main()
