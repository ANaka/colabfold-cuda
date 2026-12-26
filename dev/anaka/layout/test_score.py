"""Run from this directory with python3 -B -m unittest -v test_score."""

import unittest
from pathlib import Path

from score import parse, summarize


class TestScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = Path(__file__).with_name("sample.txt").read_text(encoding="ascii")

    def test_sample(self):
        results = parse(self.raw)
        self.assertEqual(len(results), 8)
        for key, ratio in [
            ((1008, 0, "A+B"), 1.032724),
            ((1008, 1, "A"), 1.020884),
            ((2000, 0, "A"), 1.011384),
            ((2000, 1, "A+B"), 1.015901),
        ]:
            self.assertAlmostEqual(results[key]["pooled"], ratio, places=6)
            self.assertEqual(results[key]["wins"], 16)

    def test_direction_and_reciprocal(self):
        # Controls take no part in the mixed-arm times. Reverse order loses.
        control = [[1, 5, 5, 1]] * 8
        result = summarize(control + [[4, 1, 1, 4], [6, 3, 3, 6]] * 8)
        self.assertEqual(result["noise"], 5)
        self.assertEqual(result["wins"], 8)
        self.assertAlmostEqual(result["forward"], 4)
        self.assertAlmostEqual(result["reverse"], 0.5)
        self.assertAlmostEqual(result["pooled"], 2 ** 0.5)
        self.assertEqual(result["parent"], 3.5)
        self.assertEqual(result["trial"], 3.5)

    def test_bad_records(self):
        for a, b in [
            ("BANK 1008 1", "BANK 1008 0"),
            ("PASS 2000", "FAIL 2000"),
            ("24 56623104 96", "24 56623104 4"),
            ("T 1008 3 8 0 0", "T 1008 3 8 0 1"),
            ("T 2000 1 9 3 1", "T 2000 1 9 2 1"),
            ("DONE 2000", "DONE 1008"),
            ("COMPLETE", ""),
            ("COMPLETE", "COMPLETE\nCOMPLETE"),
        ]:
            with self.subTest(replacing=a):
                self.assertIn(a, self.raw)
                with self.assertRaises(ValueError):
                    parse(self.raw.replace(a, b, 1))

    def test_time_fields(self):
        original = self.raw.splitlines()[3]
        for value in ("nan", "inf", "0", "-1", "1e-330", "oops", ""):
            with self.subTest(value=value):
                line = original.rsplit(" ", 1)[0] + " " + value
                with self.assertRaises(ValueError):
                    parse(self.raw.replace(original, line, 1))


if __name__ == "__main__":
    unittest.main()
