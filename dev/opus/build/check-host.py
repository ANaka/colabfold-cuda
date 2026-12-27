"""Check split startup with a real thread pool and no compiler or GPU."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import runpy
import shutil
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

split = runpy.run_path(str(Path(__file__).with_name("warp-split.py")))
build = split["split_build"]
stage = split["stage"]


class Assigned(AssertionError):
    """Stop before any partition work."""


class HostSchedule(unittest.TestCase):
    def exercise(self, jobs, previous=False, fail=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        src, slot = (Path(tmp.name).resolve() / name for name in ("src", "slot"))
        files = (*stage["NEEDED"], "plm/a.h", "af2/src/a.h", "ef2/src/a.h")
        for name in files:
            (src / name).parent.mkdir(parents=True, exist_ok=True)
            (src / name).write_text("// fixture\n")
        obj = b"\x7fELF" + bytes(1024)
        host = slot / stage["HOST"]
        prior = None
        if previous:
            prior = shutil.copytree(src, src.parent / "prior")
            (prior / stage["HOST"]).write_bytes(obj)

        # Timeout bounds a broken schedule. Only simultaneous arrival passes.
        barrier = threading.Barrier(3, timeout=5)
        owner = threading.current_thread()
        pool = Mock(wraps=ThreadPoolExecutor)
        messages, tasks = [], []

        def task(name):
            tasks.append(name)
            if not previous and (jobs is None or jobs >= 3):
                self.assertIsNot(threading.current_thread(), owner)
                barrier.wait()
            elif name == "host":
                self.assertIs(threading.current_thread(), owner)
            else:
                self.assertTrue(host.is_file())
            if name == fail:
                raise RuntimeError(name)

        def compile_host(cmd, check):
            self.assertFalse(previous)
            self.assertTrue(check)
            self.assertEqual(cmd, [
                "g++", "-std=c++17", "-O2", "-ffp-contract=off", "-pthread",
                "-c", str(host.with_suffix(".cpp")), "-o", str(host),
            ])
            self.assertEqual(stage["snapshot"](slot), stage["snapshot"](src))
            task("host")
            host.write_bytes(obj)

        def which(name):
            if previous:
                self.assertNotEqual(name, "g++")
            return "/fake/" + name

        def report(*args, **kwargs):
            self.assertIs(threading.current_thread(), owner)
            messages.append(" ".join(map(str, args)))

        def assign(*args):
            self.assertTrue(host.is_file())
            self.assertEqual(host.read_bytes(), obj)
            raise Assigned

        commands = SimpleNamespace(run=compile_host, check_output=lambda *a, **kw: "")
        expected = self.assertRaisesRegex(RuntimeError, "^" + fail + "$") if fail else self.assertRaises(Assigned)
        with (
            patch.dict(os.environ, NVCC_PREPEND_FLAGS="", NVCC_APPEND_FLAGS=""),
            patch.dict(split["pins"], audit=lambda *a: None, preflight=lambda *a: set()),
            patch.dict(stage["stage"].__globals__, print=report),
            patch.dict(build.__globals__, sp=commands, shutil=SimpleNamespace(which=which),
                       ThreadPoolExecutor=pool, print=report,
                       frontend=lambda *a: task("front"), run=lambda *a: task("pair"), assign=assign),
            expected,
        ):
            build(src, slot, prior, 1, jobs=jobs)
        # One side part caps startup at four workers, including the default.
        pool.assert_called_once_with(max_workers=min(jobs or 4, 4))
        self.assertCountEqual(tasks, ["front", "pair"] if previous else ["front", "pair", "host"])
        if not previous and not fail:
            digest = hashlib.sha256(obj).hexdigest()
            self.assertEqual(messages.count(f"{len(files)} source files, host SHA256 {digest}"), 1)

    def test_missing_compiler(self):
        tools = SimpleNamespace(which=lambda name: None if name == "g++" else "/fake/" + name)
        with patch.dict(build.__globals__, sp=None, shutil=tools), self.assertRaisesRegex(ValueError, r"g\+\+"):
            build(None, None, None, 1)

    def test_cold(self):
        for jobs in (1, 2, 3, 8, None):
            with self.subTest(jobs=jobs):
                self.exercise(jobs)

    def test_previous(self):
        self.exercise(3, previous=True)

    def test_failure_before_assignment(self):
        for fail in ("host", "front", "pair"):
            with self.subTest(fail=fail):
                self.exercise(3, fail=fail)


if __name__ == "__main__":
    unittest.main()
