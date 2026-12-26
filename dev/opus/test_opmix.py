"""Exercise the shell pipeline and CSV reader with inert, CPU-only producers."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HEADER = ('"Source","Warp Stall Sampling (All Samples)","stall_wait",'
          '"stall_wait (Not Issued)","Instructions Executed"\n')
A = '"@!P0 LDG.E R1, [R2]",1,1,n/a,"1,000"\n'
B = '"FADD R0, R0, R1",3,3,n/a,"9,000"\n'
FIXTURE = """
fixture() {
    case "$1" in
        --metrics) printf '%s' "$METRICS"; return "$METRIC_RC" ;;
        --set) cat input.csv; return "$SOURCE_RC" ;;
        *) return 99 ;;
    esac
}
NCU=fixture
"""


class Opmix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lines = Path(__file__).with_name("opmix.sh").read_text().splitlines()
        i, = [i for i, line in enumerate(lines) if line.startswith("NCU=")]
        lines[i] = FIXTURE
        cls.script = "\n".join(lines) + "\n"
        if cls.script.count("$NCU ") != 2 or "sudo" in cls.script or "/bin/ncu" in cls.script:
            raise ValueError("expected two inert captures")

    def capture(self, data=HEADER + A + B, metrics="gpu__time_duration.sum 2\n",
                metric_rc=0, source_rc=0, expected=0, pipefail=False):
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work) / "temp files"
            tmp.mkdir()
            (Path(work) / "input.csv").write_text(data)
            env = dict(PATH=os.environ["PATH"], TMPDIR=str(tmp), METRICS=metrics,
                       METRIC_RC=str(metric_rc), SOURCE_RC=str(source_rc))
            result = subprocess.run(
                ["bash", *(["-o", "pipefail"] if pipefail else []), "-c", self.script, "opmix.sh", "example", "unused", "unused"],
                cwd=work, env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, expected, result.stderr)
            self.assertFalse([p for p in tmp.iterdir() if p.is_dir()])
            if expected:
                self.assertEqual(result.stdout, "")
                self.assertIn("opmix:", result.stderr)
            return result.stdout

    def test_success(self):
        self.assertEqual(self.capture("preamble\n" + HEADER + A + B),
                         "gpu__time_duration.sum 2\n"
                         "stalls: wait 100.0%\n"
                         "  FADD             9,000  90.0%  stall  75.0%\n"
                         "  LDG              1,000  10.0%  stall  25.0%\n")

    def test_duration(self):
        row = "    gpu__time_duration.sum" + " " * 120 + "us    33.54\n"
        self.assertTrue(self.capture(metrics=row).startswith(row))
        self.capture(metrics="Warning: missing gpu__time_duration.sum\n", expected=1)
        self.capture(metrics="gpu__time_duration.sum n/a\n", expected=1)

    def test_duration_values(self):
        for value in ("0", "1234", "9,000", "123,456,789.01", "3e+2", "1.23E-05", "9,876.5e3"):
            with self.subTest(value=value):
                row = f"gpu__time_duration.sum us {value}\n"
                self.assertTrue(self.capture(metrics=row).startswith(row))
        for value in ("3e+", "12x", "9,", "3e", "3.", "1,23", "1234,567", "1,,000", "1.0.5", "2e-3x"):
            with self.subTest(value=value):
                self.capture(metrics=f"gpu__time_duration.sum us {value}\n", expected=1)
        self.capture(metrics="gpu__time_duration.sum us 2\ngpu__time_duration.sum us 3e+\n", expected=1)

    def test_zeros(self):
        self.assertIn("stall  75.0%", self.capture(HEADER + A + B.replace("9,000", "0")))
        self.assertIn("stalls: wait 0.0%", self.capture(HEADER + A.replace(",1,1,", ",0,0,")))

    def test_capture_failures(self):
        self.capture(metric_rc=37, expected=37)
        self.capture(metrics="gpu__time_duration.sum us 3e+\n", metric_rc=37, expected=37)
        self.capture(metrics="", metric_rc=37, expected=37)
        self.capture(metrics="", metric_rc=37, expected=37, pipefail=True)
        self.capture(metrics="", expected=1)
        self.capture(source_rc=28, expected=28)

    def test_bad_csv(self):
        for data in ("", HEADER, HEADER + A + B[:-5], HEADER + A + '"FADD",3\n',
                     HEADER + A.replace("LDG.E", "0000"), HEADER + A.replace("LDG.E", "MOV?bad"),
                     HEADER + A + HEADER, HEADER + A.replace("1,000", "0"),
                     HEADER.replace("Source", "Other") + A,
                     HEADER.replace("stall_wait (Not Issued)", "stall_wait") + A,
                     HEADER.replace("stall_", "other_") + A, HEADER + A + '"",3,3,n/a,5\n',
                     HEADER + A + B.replace(",3,3,", ",3,n/a,"),
                     HEADER + A + B.replace(",3,3,", ",,3,"),
                     *(HEADER + A + B.replace("9,000", n) for n in ("", "1,23", "-1", "n/a"))):
            with self.subTest(data=data):
                self.capture(data=data, expected=1)


if __name__ == "__main__":
    unittest.main()
