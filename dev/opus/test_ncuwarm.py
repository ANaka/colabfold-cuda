"""CPU-only ncuwarm.sh tests. Replace the profiler call before invoking Bash."""
import csv
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().with_name("ncuwarm.sh")
HEADER = ("ID", "Process ID", "Device", "Stream", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value")
A = "void demo::tiledKernel<float, 16, 64>"
B = "void demo::tiledKernel<float, 16, 128>"


def launch(i, name=A, ns="1,000"):
    values = [
        ("gpu__time_duration.sum", "ns", ns),
        ("dram__bytes_read.sum", "byte", 1000000),
        ("dram__bytes_write.sum", "byte", 2000000),
        ("lts__t_bytes.sum", "byte", 3000000),
        ("smsp__inst_executed.sum", "inst", 4000000),
        ("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed", "%", 50),
    ]
    return [[i, 72, "GPU (0)", 8, name, *metric] for metric in values]


class WarmTest(unittest.TestCase):
    def report(self, rows, status=0, truncate=False, reader=True):
        script = SCRIPT.read_text()
        command = "sudo -n /usr/local/cuda/bin/ncu"
        self.assertEqual(script.count(command), 1)
        self.assertIn("--print-units base", script)
        script = 'fixture() { cat "$DATA"; return "$STATUS"; }\n' + script.replace(command, "fixture")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.csv"
            with path.open("w", newline="") as f:
                csv.writer(f, quoting=csv.QUOTE_ALL).writerows([("preamble",), HEADER, *rows])
            if truncate:
                # Keep the first digit of the last quoted value and drop the closing quote.
                path.write_bytes(path.read_bytes().rsplit(b'"', 2)[0] + b'"5')
            command_path = SCRIPT if reader else Path(tmp) / "ncuwarm.sh"
            p = subprocess.run(["bash", "-c", script, str(command_path), "demo", "0", "3", "unused"],
                               env=dict(os.environ, TMPDIR=tmp, DATA=str(path), STATUS=str(status)),
                               text=True, capture_output=True)
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            return p

    def test_names(self):
        self.assertEqual(A[:30], B[:30])
        p = self.report(launch(0) + launch(1, B, 9000) + launch(2, A, 3000))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(p.stdout.splitlines()), 2)
        self.assertIn(A + " n=  2     2.0 us", p.stdout)
        self.assertIn(B + " n=  1     9.0 us", p.stdout)
        self.assertIn("3/3 launches in 1 group", p.stderr)

    def test_missing_reader_before_capture(self):
        p = self.report(launch(1), status=37, reader=False)
        self.assertEqual(p.returncode, 2)
        self.assertIn("ncu_summary.py", p.stderr)
        self.assertEqual(p.stdout, "")

    def test_streams(self):
        second = launch(2)
        for row in second:
            row[HEADER.index("Stream")] = 9
        p = self.report(launch(1) + second)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("n=  2", p.stdout)

        # One ID, two half-records. The six counters must not be spliced.
        for row in second:
            row[0] = 1
        p = self.report(launch(1)[:3] + second[3:])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("ambiguous launch ID", p.stderr)
        self.assertEqual(p.stdout, "")

    def test_scaled_units(self):
        rows = launch(2)
        rows[0][HEADER.index("Metric Unit")] = "usecond"
        p = self.report(launch(1) + rows)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "")

    def test_failed_capture(self):
        p = self.report(launch(1), status=37)
        self.assertEqual(p.returncode, 37)
        self.assertEqual(p.stdout, "")

    def test_truncated_value(self):
        p = self.report(launch(1), truncate=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "")

    def test_bad_capture(self):
        for case, rows in [("empty", []), ("short", [(1, A)]),
                           ("partial", launch(1) + launch(2, B)[:-1]),
                           ("duplicate", launch(1) * 2), ("nan", launch(1, A, "nan")),
                           ("negative", launch(1, A, "-1")), ("nonnumeric", launch(1, A, "n/a"))]:
            with self.subTest(case=case):
                p = self.report(rows)
                self.assertNotEqual(p.returncode, 0)
                self.assertEqual(p.stdout, "")


if __name__ == "__main__":
    unittest.main()
