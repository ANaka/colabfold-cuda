"""Synthetic receipts only. No actual capture or CUDA tools are used."""
from collections import Counter
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import LIMIT, cell_at, describe, replay


def fixture(hopper=False, delta=8, aa=0, reverse_event=False, misses=0):
    if hopper:
        sms = 132
        model = "H100 sms=132 cc=90 smem=131072 per_sm=233472 runtime=13000 driver=13050 gpu=NVIDIA H100 80GB HBM3"
    else:
        sms = 40
        model = "T4 sms=40 cc=75 smem=49152 per_sm=65536 runtime=13000 driver=13050 gpu=Tesla T4"
    out = ["BARRIER v=1 device=" + model]
    for b in (2, 5):
        for w in (12, 16):
            out.append(f"KERNEL b={b} w={w} binary={90 if hopper else 75} regs=17 local=0 resident=1")
    ordinal, gaps = 0, 0
    for batch, stride in enumerate((1, 3, 5, 7)):
        for cycle in range(16):
            seq = [(batch + stride * (cycle + x)) % 8 for x in (0, 1, -1, 2, -2, 3, -3, 4)]
            for step, c in enumerate(seq + seq[::-1]):
                w, b, n = (12, 16)[c//4], (2, 5)[c//2 % 2], (256, 2048)[c%2]
                d = 0 if w == 12 else delta + (aa if step < 8 else -aa)
                # Constant setup cost, fixed loop work and one nonrepresentative rank.
                span = 100 + (10 + (24 + d) * b) * n
                grid = 3000 + (10 + (24 + (-d if reverse_event else d)) * b) * n // 2
                gap = c == 0 and gaps < misses
                gaps += gap
                common = -10 if gap else grid - 200
                ranks = ",".join(f"{rank}:{span + (1000 if rank == 0 else 0)}:"
                                 f"{grid - 160 if gap and rank == 0 else 30}:"
                                 f"{grid - 170 if rank else grid - 40}" for rank in range(sms))
                out.append(f"RUN i={ordinal} batch={batch} round={cycle} step={step} b={b} w={w} n={n} "
                           f"ns={grid} unique={sms} foreign=0 moved=0 invalid=0 common={common} sm={ranks}")
                ordinal += 1
    out.append(f"END runs=1024 mixed=0 no_overlap={gaps}")
    return ("\n".join(out) + "\n").encode("ascii")


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = fixture()

    def test_design(self):
        for batch in range(4):
            rows = [[cell_at(batch, r, s) for s in range(16)] for r in range(16)]
            self.assertTrue(all(row == row[::-1] and len(set(row)) == 8 for row in rows))
            for col in zip(*rows):
                self.assertEqual(set(Counter(col).values()), {2})
            for start in (0, 8):
                pairs = Counter((row[j], row[j+1]) for row in rows for j in range(start, start + 7))
                self.assertEqual(len(pairs), 56)
                self.assertEqual(set(pairs.values()), {2})

    def test_known_numbers(self):
        for gpu, raw in (("T4", self.raw), ("H100", fixture(True))):
            self.assertLess(len(raw), LIMIT)
            report = replay(raw, gpu)
            self.assertEqual(report["conditional_width_direction"], "positive")
            self.assertTrue(report["manual_sass_audit_required"])
            for metric, scale in (("clock_cycles", 1), ("event_ns", 0.5)):
                stats = report[metric]
                for name, expected in (("C12", 24), ("C16", 32), ("D", 8), ("T12_2", 58),
                                       ("T16_5", 170), ("group_change", 112)):
                    self.assertEqual(stats[name]["median"], expected * scale)
                    self.assertEqual(stats[name]["p95_abs_aa"], 0)
                self.assertAlmostEqual(stats["ratio_of_medians"], 4 / 3)

    def test_negative_null_aa_and_disagreement(self):
        for options, expect in ((dict(delta=-4), "negative"), (dict(delta=0), "unresolved"),
                                (dict(aa=2), "unresolved"), (dict(reverse_event=True), "unresolved")):
            with self.subTest(options=options):
                report = replay(fixture(**options), "T4")
                self.assertEqual(report["conditional_width_direction"], expect)

    def test_nearest_rank_and_direction_checks(self):
        widths = [12, 16] * 32
        for count, expected in ((3, "positive"), (4, "unresolved")):
            pairs = [(1, 9)] * count + [(5, 5)] * (64-count)
            self.assertEqual(describe(pairs, widths)["direction"], expected)
        mismatched = [(-1, -1)] * 16 + [(3, 3)] * 48
        self.assertEqual(describe(mismatched, widths)["direction"], "unresolved")
        self.assertEqual(describe([(-1, -1), (3, 3)] * 32, widths)["direction"], "unresolved")

    def test_coverage_threshold(self):
        self.assertEqual(replay(fixture(misses=6), "T4")["no_common_window_by_cell"]["w12_b2_n256"], 6)
        with self.assertRaisesRegex(ValueError, "insufficient common coverage"):
            replay(fixture(misses=7), "T4")

    def test_corruptions(self):
        raw = self.raw
        with self.assertRaises(ValueError):
            replay(raw, "H100")
        for candidate in (raw[:-1], raw + b"\n", raw + b"A" * LIMIT, raw.replace(b"END runs=1024", b"END runs=1023")):
            with self.assertRaises(ValueError):
                replay(candidate, "T4")
        for old, new in [
                ("Tesla T4", "Other"), ("sms=40", "sms=41"), ("per_sm=65536", "per_sm=98304"),
                ("local=0", "local=4"), ("resident=1", "resident=2"), ("binary=75", "binary=90"),
                ("w=16 binary=75 regs=17", "w=16 binary=75 regs=18"),
                ("RUN i=0", "RUN i=1"), ("step=0 b=2", "step=0 b=5"),
                ("n=256 ns=", "n=2048 ns="), ("unique=40", "unique=39"), ("foreign=0", "foreign=1"),
                ("moved=0", "moved=1"), ("invalid=0", "invalid=1"), ("common=", "common=-"),
                ("sm=0:", "sm=1:"), ("sm=0:", "sm=-1:"), ("sm=0:15948:", "sm=0:0:"),
                ("sm=0:15948:30:", "sm=0:15948:999999:"), ("ns=10424", "ns=1")]:
            with self.subTest(old=old):
                self.assertIn(old.encode(), raw)
                with self.assertRaises(ValueError):
                    replay(raw.replace(old.encode(), new.encode(), 1), "T4")


if __name__ == "__main__":
    unittest.main()
