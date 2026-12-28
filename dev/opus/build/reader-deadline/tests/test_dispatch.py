"""Run with python3 -IBS test_dispatch.py PATH_TO_TRUSTED_BUILD_DIRECTORY."""
import ast
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BUILD = HERE
CUTOFF = 2 * 1024**2
MAIN = "_ZA _ZB _ZC _ZD".split()
PINS = sorted(MAIN + ["_ZAux", "_ZOld"])
SASS = (b"Function : _ZA\nFunction : _ZB\n c[0x3]\nFunction : _ZC\n c[0x2]\n"
        b"Function : _ZD\nFunction : _ZOther\n c[0x4]\nFunction : _ZA:\n c[0x4]")


def snapshot(root):
    result = {}
    for path in [root, *root.rglob("*")]:
        st = path.lstat()
        data = path.readlink() if path.is_symlink() else path.read_bytes() if path.is_file() else None
        result[path.relative_to(root)] = (st.st_mode, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, data)
    return result


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = runpy.run_path(str(BUILD / "warp-pins.py"))
        cls.split = BUILD / "warp-split.py"
        tree = ast.parse(cls.split.read_text())
        [scan] = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "scan"]
        cls.scan = compile(ast.Module([scan], type_ignores=[]), str(cls.split), "exec")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.root = self.work / "completed slot"
        self.sp = self.root / ".sp"
        self.sp.mkdir(parents=True)
        self.data, self.code, self.missing_tool = SASS, 0, False
        self.direct = {"_ZA", "_ZB"}
        self.index_error = None
        self.missing_index = False
        self.seed()

    def seed(self):
        names = MAIN + ["_ZSide1", "_ZSide2", "_ZAux"]
        (self.sp / "stub.c").write_text(
            "".join(f"void __device_stub_{n}(int);\n" for n in names) +
            "".join(f"__cudaRegisterEntry(handle, ((void ( *)(int))fn{n}), {n}, 1);\n" for n in names))
        (self.root / ".sp-pin").write_text(" ".join(reversed(PINS)) + "\n_ZA _ZOld\n")
        (self.root / "cf-af3-sp").write_text("placeholder\n")
        (self.sp / "part0.syms").write_text("_ZD _ZB _ZC _ZA _ZC\n")
        (self.sp / "newpin").write_text("")
        (self.sp / "p0.o").write_text("final object placeholder")
        for ext in ("raw.o", "cubin", "gl", "sasserr"):
            (self.sp / ("p0." + ext)).write_text("stale " + ext)
        for part in (1, 2):
            side = f"_ZSide{part}"
            tag = hashlib.sha256(side.encode()).hexdigest()
            (self.sp / f"part{part}.syms").write_text(side)
            (self.sp / f"p{part}.gl").write_text(f"#functions 1\n#owners-sha256 {tag}\n")
            (self.sp / f"p{part}.o").write_text("side object placeholder")

    def check_copy(self, raw):
        self.assertEqual(raw.name, "p0.raw.o")
        self.assertEqual(raw.parent.parent, self.work)
        self.assertNotEqual(raw.parent, self.root)
        self.assertFalse(raw.is_symlink() or raw.samefile(self.sp / "p0.o"))
        self.assertEqual(raw.read_bytes(), (self.sp / "p0.o").read_bytes())

    def indexed(self, raw, active, jobs):
        self.check_copy(Path(raw))
        self.assertEqual(active, set(MAIN))
        self.indexed_calls.append(jobs)
        if self.index_error:
            (Path(raw).parent / "provisional.txt").write_text("discard")
            raise self.index_error
        return self.direct.copy()

    @contextmanager
    def disassembler(self, command, stdout, stderr):
        raw = Path(command[-1])
        scratch = raw.parent
        self.launches.append(scratch)
        self.assertEqual(command, ["cuobjdump", "-sass", str(scratch / "p0.raw.o")])
        self.assertEqual(stdout, subprocess.PIPE)
        self.assertEqual(Path(stderr.name), scratch / "p0.sasserr")
        self.check_copy(raw)
        self.assertEqual((scratch / "part0.syms").read_text().split(), MAIN)
        if self.missing_tool:
            raise FileNotFoundError("missing fake tool")
        stderr.write(b"simulated log\n")
        yield SimpleNamespace(stdout=io.BytesIO(self.data), wait=lambda: self.code)

    def scanner(self, path):
        if Path(path) == BUILD / "warp-indexed.py":
            self.index_loads += 1
            if self.missing_index:
                raise FileNotFoundError("mock indexed helper missing")
            return {"scan_main": self.indexed}
        self.loader_calls += 1
        self.assertEqual(Path(path), self.split)
        env = dict(pins=self.pins, ensure=self.pins["ensure"],
                   sp=SimpleNamespace(PIPE=subprocess.PIPE, Popen=self.disassembler))
        exec(self.scan, env)
        return env

    def cli(self, *args, rc=0, calls=0, indexed=0, direct_api=False):
        before = snapshot(self.root)
        self.launches = []
        self.loader_calls = self.index_loads = 0
        self.indexed_calls = []
        out, err = io.StringIO(), io.StringIO()
        with (patch.object(sys, "argv", ["warp-pins.py", str(self.root), *args]),
              patch.object(tempfile, "tempdir", str(self.work)),
              patch.object(runpy, "run_path", self.scanner),
              patch.object(subprocess, "Popen", side_effect=AssertionError("external process")),
              redirect_stdout(out), redirect_stderr(err)):
            try:
                if direct_api:
                    self.pins["review_main"](self.root, args[-1])
                    actual = 0
                else:
                    actual = self.pins["main"]()
            except SystemExit as exc:
                actual = exc.code
        self.assertEqual(snapshot(self.root), before)
        self.assertEqual(list(self.work.iterdir()), [self.root])
        self.assertEqual(actual, rc, err.getvalue())
        self.assertEqual(len(self.launches), calls)
        self.assertEqual(self.index_loads, int(bool(indexed)))
        self.assertEqual(self.indexed_calls, [indexed] if indexed and not self.missing_index else [])
        if not calls and not indexed:
            self.assertEqual(self.loader_calls, 0)
        if rc:
            self.assertEqual(out.getvalue(), "")
            self.assertNotIn("Hints only", err.getvalue())
            self.assertIn("Split check failed." if rc == 1 else "error:", err.getvalue())
        diagnostics = err.getvalue()
        if indexed or (calls and "--review-jobs" in args and args[args.index("--review-jobs")+1] != "1"):
            if calls:
                reason = ("small object" if not indexed else "mock indexed helper missing" if self.missing_index
                          else str(self.index_error) if self.index_error else "unexpected main owners")
                status = f"Indexed review unavailable ({reason}). Retrying with cuobjdump.\n"
            else:
                status = f"Indexed main review with {indexed} readers.\n"
            self.assertEqual(diagnostics.count(status), 1, diagnostics)
            diagnostics = diagnostics.replace(status, "", 1)
        return out.getvalue(), diagnostics

    def test_usage(self):
        stub = str(self.sp / "stub.c")
        for jobs in ("1", "2", "3", "4"):
            for args in [(), ("--stage", "front"), ("--stage", "final"), ("--stub", stub),
                         ("--stub", stub, "--include-existing")]:
                with self.subTest(jobs=jobs, args=args):
                    self.cli("--review-jobs", jobs, *args, rc=2)
        for jobs in ("none", "0", "5", "-1", "1.25", ""):
            self.cli("--review-main", "report", "--review-jobs", jobs, rc=2)
        self.cli("--review-main", "report", "--review-jobs", rc=2)
        for args in [("--stub", stub), ("--include-existing",), ("--stage", "final")]:
            self.cli("--review-main", "hints", "--review-jobs", "2", *args, rc=2)

    def test_normal_modes(self):
        for stage in ("front", "final"):
            self.assertIn(stage + " checked", self.cli("--stage", stage)[0])
        stub = str(self.sp / "stub.c")
        self.assertEqual(self.cli("--stub", stub)[0], "")
        self.assertEqual(self.cli("--stub", stub, "--include-existing")[0].splitlines(), PINS)

    def test_default_and_explicit_one(self):
        (self.sp / "p0.o").write_bytes(b"m" * CUTOFF)
        for mode in ("report", "hints"):
            expected = self.cli("--review-main", mode, calls=1)
            self.assertEqual(self.loader_calls, 1)
            if mode == "report":
                self.assertEqual(json.loads(expected[0]), dict(active=4, direct=2, unmatched=2,
                                                               no_direct_marker=["_ZC", "_ZD"]))
            else:
                self.assertEqual(expected[0], "_ZA\n_ZAux\n_ZB\n_ZOld\n")
            self.assertEqual(self.cli(mode, calls=1, direct_api=True), expected)
            self.assertEqual(self.cli("--review-jobs", "1", "--review-main", mode, calls=1), expected)
            self.assertEqual(self.loader_calls, 1)

    def test_empty_review(self):
        (self.sp / "p0.o").write_bytes(b"m" * CUTOFF)
        (self.sp / "part0.syms").write_text("")
        (self.root / ".sp-pin").write_text("_ZOld\n")
        with patch.object(tempfile, "TemporaryDirectory", side_effect=AssertionError("unexpected scratch")):
            for mode in ("report", "hints"):
                expected = self.cli("--review-main", mode)
                for jobs in ("1", "2", "3", "4"):
                    self.assertEqual(self.cli("--review-jobs", jobs, "--review-main", mode), expected)

    def test_audit_failure_precedes_workers(self):
        for name, data in [("newpin", "_ZA"), ("failed.glfail", ""),
                           ("p1.gl", "#functions 1\n#owners-sha256 bad"),
                           ("p2.gl", "#functions 1\n_ZSide2\n"), ("p0.o", "")]:
            with self.subTest(name=name):
                path = self.sp / name
                path.write_text(data)
                with patch.object(tempfile, "TemporaryDirectory", side_effect=AssertionError("unexpected scratch")):
                    expected = self.cli("--review-main", "report", rc=1)
                    self.assertEqual(self.cli("--review-main", "report", "--review-jobs", "4", rc=1), expected)
                path.unlink()
                self.seed()


    def test_cutoff_and_job_count(self):
        for size in (CUTOFF - 1, CUTOFF, CUTOFF + 1):
            (self.sp / "p0.o").write_bytes(b"m" * size)
            for mode in ("report", "hints"):
                expected = self.cli("--review-main", mode, calls=1)
                for count in (2, 3, 4):
                    with self.subTest(size=size, mode=mode, count=count):
                        serial = size < CUTOFF
                        actual = self.cli("--review-main", mode, "--review-jobs", str(count),
                                          calls=int(serial), indexed=0 if serial else count)
                        self.assertEqual(actual, expected)

    def test_empty_indexed_result_and_legacy_warning(self):
        (self.sp / "p0.o").write_bytes(b"m" * CUTOFF)
        for i in (1, 2):
            (self.sp / f"p{i}.gl").write_text("#functions 1\n")
        self.data = SASS.replace(b"c[0x3]", b"c[0x2]").replace(b"c[0x4]", b"c[0x2]")
        self.direct.clear()
        for mode in ("report", "hints"):
            expected = self.cli("--review-main", mode, calls=1)
            self.assertIn("Legacy scans", expected[1])
            self.assertEqual(self.cli("--review-main", mode, "--review-jobs=4", indexed=4), expected)

    def test_indexed_failure_retries_original(self):
        (self.sp / "p0.o").write_bytes(b"m" * CUTOFF)
        for mode in ("report", "hints"):
            expected = self.cli("--review-main", mode, calls=1)
            for error in (OSError("read"), ValueError("unsupported"), subprocess.SubprocessError("worker"),
                          subprocess.CalledProcessError(2, "mock"), subprocess.TimeoutExpired("mock", 5), None):
                with self.subTest(error=str(error), mode=mode):
                    self.missing_index = error is None
                    self.index_error = error
                    self.assertEqual(self.cli("--review-main", mode, "--review-jobs", "3",
                                              calls=1, indexed=3), expected)

    def test_invalid_worker_result_uses_full_scan(self):
        (self.sp / "p0.o").write_bytes(b"m" * CUTOFF)
        for mode in ("report", "hints"):
            expected = self.cli("--review-main", mode, calls=1)
            for self.direct in (["_ZA"], {"_ZA", "_ZSide1"}, {"_ZOld"}):
                self.assertEqual(self.cli("--review-main", mode, "--review-jobs", "4",
                                          calls=1, indexed=4), expected)

    def test_bad_full_scan_never_returns_partial_output(self):
        (self.sp / "p0.o").write_bytes(b"m" * CUTOFF)
        self.index_error = ValueError("unsupported")
        for self.data, self.code in ((SASS, 7), (SASS + b"\nFunction :", 0),
                                     (SASS.replace(b"_ZD", b"_ZA"), 0), (b" c[0x4]\n" + SASS, 0)):
            for mode in ("report", "hints"):
                expected = self.cli("--review-main", mode, rc=1, calls=1)
                self.assertEqual(self.cli("--review-main", mode, "--review-jobs", "2",
                                          rc=1, calls=1, indexed=2), expected)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BUILD = Path(sys.argv.pop(1)).resolve()
    unittest.main()
