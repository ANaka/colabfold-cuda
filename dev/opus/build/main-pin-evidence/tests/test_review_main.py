"""Run with python3 -IBS test_review_main.py PATH_TO_TRUSTED_BUILD_DIRECTORY."""
import ast
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BUILD = HERE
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

    @contextmanager
    def disassembler(self, command, stdout, stderr):
        raw = Path(command[-1])
        scratch = raw.parent
        self.launches.append(scratch)
        self.assertEqual(command, ["cuobjdump", "-sass", str(scratch / "p0.raw.o")])
        self.assertEqual(stdout, subprocess.PIPE)
        self.assertEqual(Path(stderr.name), scratch / "p0.sasserr")
        self.assertEqual(scratch.parent, self.work)
        self.assertNotEqual(scratch, self.root)
        self.assertFalse(raw.is_symlink() or raw.samefile(self.sp / "p0.o"))
        self.assertEqual(raw.read_bytes(), (self.sp / "p0.o").read_bytes())
        self.assertEqual((scratch / "part0.syms").read_text().split(), MAIN)
        if self.missing_tool:
            raise FileNotFoundError("missing fake tool")
        stderr.write(b"simulated log\n")
        yield SimpleNamespace(stdout=io.BytesIO(self.data), wait=lambda: self.code)

    def scanner(self, path):
        self.assertEqual(Path(path), self.split)
        env = dict(pins=self.pins, ensure=self.pins["ensure"],
                   sp=SimpleNamespace(PIPE=subprocess.PIPE, Popen=self.disassembler))
        exec(self.scan, env)
        return env

    def cli(self, *args, rc=0, calls=0):
        before = snapshot(self.root)
        self.launches = []
        out, err = io.StringIO(), io.StringIO()
        with (patch.object(sys, "argv", ["warp-pins.py", str(self.root), *args]),
              patch.object(tempfile, "tempdir", str(self.work)),
              patch.object(runpy, "run_path", self.scanner),
              patch.object(subprocess, "Popen", side_effect=AssertionError("external process")),
              redirect_stdout(out), redirect_stderr(err)):
            try:
                actual = self.pins["main"]()
            except SystemExit as exc:
                actual = exc.code
        self.assertEqual(snapshot(self.root), before)
        self.assertEqual(list(self.work.iterdir()), [self.root])
        self.assertEqual(actual, rc, err.getvalue())
        self.assertEqual(len(self.launches), calls)
        if rc:
            self.assertEqual(out.getvalue(), "")
            self.assertNotIn("Hints only", err.getvalue())
            self.assertIn("Split check failed." if rc == 1 else "error:", err.getvalue())
        return out.getvalue(), err.getvalue()

    def reject(self, message, calls=0):
        for mode in ("report", "hints"):
            _, err = self.cli("--review-main", mode, rc=1, calls=calls)
            self.assertIn(message, err)

    def test_repeated_and_unmatched(self):
        out, err = self.cli("--review-main", "report", calls=1)
        self.assertEqual(json.loads(out), dict(active=4, direct=2, unmatched=2,
                                               no_direct_marker=["_ZC", "_ZD"]))
        self.assertIn("SHA256", err)
        self.assertIn("final checked", err)
        out, err = self.cli("--review-main", "hints", calls=1)
        self.assertEqual(out, "_ZA\n_ZAux\n_ZB\n_ZOld\n")
        self.assertIn("re-pin retry", err)

    def test_all_or_no_direct_markers(self):
        for marker, expected in [(b"", ["_ZAux", "_ZOld"]), (b" c[0x3]", PINS)]:
            self.data = b"".join(b"Function : " + n.encode() + b"\n" + marker + b"\n" for n in MAIN)
            out, _ = self.cli("--review-main", "hints", calls=1)
            self.assertEqual(out.splitlines(), expected)

    def test_no_retained_hints(self):
        (self.root / ".sp-pin").write_text(" ".join(MAIN))
        self.data = SASS.replace(b"c[0x3]", b"c[0x2]").replace(b"c[0x4]", b"c[0x2]")
        out, err = self.cli("--review-main", "hints", calls=1)
        self.assertEqual(out, "")
        self.assertIn("4 main pins without a direct marker", err)

    def test_copy_failure(self):
        with patch.object(shutil, "copyfile", side_effect=OSError("copy failed")):
            self.reject("copy failed")

    def test_no_active(self):
        (self.sp / "part0.syms").write_text("")
        for pins in ("_ZOld\n", ""):
            (self.root / ".sp-pin").write_text(pins)
            self.assertEqual(self.cli("--review-main", "hints")[0], pins)
            out, _ = self.cli("--review-main", "report")
            self.assertEqual(json.loads(out), dict(active=0, direct=0, unmatched=int(bool(pins)),
                                                   no_direct_marker=[]))

    def test_disassembly_failures(self):
        for data, code, msg in [
            (SASS, 5, "Failed disassembly"),
            (b"", 0, "Failed disassembly"),
            (b" c[0x3]\n" + SASS, 0, "Unattributed"),
            (SASS + b"\nFunction :", 0, "Malformed main"),
            (SASS + b"\nFunction : \xff", 0, "decode"),
            (SASS.replace(b"_ZD", b"_ZA"), 0, "Missing assigned name _ZD"),
        ]:
            with self.subTest(msg=msg, code=code):
                self.data, self.code = data, code
                self.reject(msg, calls=1)
        self.missing_tool = True
        self.reject("missing fake tool", calls=1)

    def test_audit_precedes_scan(self):
        for path, text, msg in [
            (".sp/newpin", "_ZA", "Unresolved pins"),
            (".sp/p1.glfail", "", "scan failed"),
            (".sp/p1.gl", "#functions 1\n", "Mixed legacy"),
            (".sp/p1.gl", "#functions 1\n#owners-sha256 wrong", "assignment mismatch"),
            (".sp/p1.gl", "#functions 1\n_ZSide1\n", "Live reference"),
            (".sp/part2.syms", "_ZSide1", "multiple parts"),
            (".sp-pin", "_ZA", "active pins"),
            (".sp/p0.o", "", "Missing object 0"),
            ("cf-af3-sp", "", "Missing executable"),
        ]:
            with self.subTest(path=path, msg=msg):
                target = self.root / path
                target.write_text(text)
                self.reject(msg)
                target.unlink()
                self.seed()

    def test_legacy(self):
        for part in (1, 2):
            (self.sp / f"p{part}.gl").write_text("#functions 1\n")
        out, err = self.cli("--review-main", "hints", calls=1)
        self.assertIn("Legacy scans", err)
        self.assertEqual(out, "_ZA\n_ZAux\n_ZB\n_ZOld\n")

    def test_symlinks(self):
        for target in [self.sp / "p0.o", self.sp]:
            original = target.with_name("actual")
            target.rename(original)
            target.symlink_to(original, target_is_directory=original.is_dir())
            self.reject("Symlinked main")
            target.unlink()
            original.rename(target)

    def test_modes(self):
        stub = str(self.sp / "stub.c")
        for args in [(), ("--review-main", "unknown"), ("--review-main", "report", "--stage", "final"),
                     ("--review-main", "hints", "--stub", stub), ("--review-main", "hints", "--include-existing")]:
            self.cli(*args, rc=2)
        for stage in ("front", "final"):
            self.assertIn(stage + " checked", self.cli("--stage", stage)[0])
        self.assertEqual(self.cli("--stub", stub)[0], "")
        self.assertEqual(self.cli("--stub", stub, "--include-existing")[0].splitlines(), PINS)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BUILD = Path(sys.argv.pop(1)).resolve()
    unittest.main()
