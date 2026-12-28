"""Run python3 -IBS test_workers.py /path/to/trusted/build -v. Synthetic text only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stderr
import io
import os
from pathlib import Path
import runpy
import subprocess as sp
import sys
import tempfile
from threading import Barrier, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BUILD = HERE
NAMES = ["_ZA", "_ZB", "_ZC", "_ZD", "_ZForeign"]
ACTIVE = set(NAMES[:-1])
SIZE = 512 * 1024
SIZES = [SIZE] * 4 + [16]
FALLBACK = {"_ZD"}
FIRST = b"/*%04x*/ %s; /* 0x0000000000000000 */\n/* 0x0000000000000000 */\n"
BODY = b"".join(FIRST % (i, b"NOP") for i in range(16, SIZE, 16))
OPS = [b"MOV R1,c[0x3]", b"MOV R0,c[0x4]", b"NOP", b"MOV R0,c[0x2]", b"MOV R1,c[0x3]"]


def make_elf():
    sec = ["There are 7 section headers,", "[ 0] ", "[ 1] .symtab SYMTAB 0 0 0 0 0 0 1"]
    sym = ["Symbol table '.symtab' contains 6 entries:", "0: 0 0 NOTYPE LOCAL DEFAULT UND"]
    offset = 256
    for i, (name, size) in enumerate(zip(NAMES, SIZES), 1):
        sec.append(f"[ {i+1}] .text.{name} PROGBITS 0 {offset:x} {size:x} 0 AX 1 {i} 16")
        sym.append(f"{i}: 0 {size} FUNC GLOBAL DEFAULT {i+1} {name}")
        offset += size
    return "\n".join(sec + sym).encode(), offset


def listing(indices):
    text = [b".target sm_90a\n\n// synthetic fixture\n"]
    for i in reversed(indices):
        text.append(f'.section .text.{NAMES[i-1]},"ax",@progbits\n'.encode())
        text.append(f".global {NAMES[i-1]}\n{NAMES[i-1]}:\n".encode())
        text.append(FIRST % (0, OPS[i-1]))
        if SIZES[i-1] > 16:
            text.append(BODY)
    return b"".join(text)


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = runpy.run_path(str(BUILD / "warp-indexed.py"))
        cls.pins = runpy.run_path(str(BUILD / "warp-pins.py"))

    def run_tool(self, cmd, *, env, capture_output, check, timeout, cwd=None):
        self.assertEqual(env["LC_ALL"], "C")
        self.assertTrue(capture_output and check and timeout > 0)
        self.tools.append(cmd[0])
        if cmd[0] == "cuobjdump":
            self.assertEqual(cmd[1:], ["-xelf", "all", self.raw.resolve()])
            place = Path(cwd)
            self.assertEqual(place.parent, self.work)
            self.image = place / "mock.1.sm_90a.cubin"
            self.image.write_bytes(b"." * self.nbytes)
            out = f"Extracting ELF file 1: {self.image.name}\n".encode()
            if self.fault == "many":
                (place / "mock.2.sm_90a.cubin").write_text("extra")
            if self.fault == "many_message":
                out += b"Extracting ELF file 2: mock.2.sm_90a.cubin\n"
        else:
            self.assertEqual(cmd, ["readelf", "-sSW", self.image])
            out = self.elf
        if self.fault == cmd[0] + "_exit":
            raise sp.CalledProcessError(3, cmd, output=out)
        diagnostic = b"unexpected diagnostic\n" if self.fault == cmd[0] + "_warning" else b""
        return sp.CompletedProcess(cmd, 0, out, diagnostic)

    @contextmanager
    def open_tool(self, cmd, *, env, stdin, stdout, stderr):
        self.assertEqual(cmd[:4], ["nvdisasm", "-c", "-hex", "-fun"])
        self.assertEqual(cmd[-1], self.image)
        self.assertEqual((env["LC_ALL"], stdin, stdout), ("C", sp.DEVNULL, sp.PIPE))
        ids = tuple(int(x) for x in cmd[4].split(","))
        self.assertEqual(list(ids), sorted(set(ids)))
        first = 1 in ids
        with self.lock:
            self.calls.append(ids)
            self.live += 1
            self.peak = max(self.peak, self.live)
        try:
            self.gate.wait(timeout=8)
            if first and self.fault == "missing_tool":
                raise FileNotFoundError("simulated worker tool missing")
            output = listing(ids)
            if first:
                if self.fault == "missing":
                    output = listing(ids[1:])
                elif self.fault == "dup":
                    output = listing(ids + (1,))
                elif self.fault == "other":
                    output = listing((2,) + ids[1:])
                elif self.fault == "truncated":
                    output = output.rsplit(b"\n", 2)[0]
                elif self.fault == "bad_target":
                    output = output.replace(b"sm_90a", b"sm_90")
                elif self.fault == "stdout_diagnostic":
                    output += b"nvdisasm warning : Incomplete output\n"

            killed = Event()

            def wait():
                self.waited.append(ids)
                if first and self.fault == "stall":
                    if not killed.wait(3):
                        self.failures.append("child not stopped")
                    return -9
                if first and self.fault == "warning":
                    os.write(stderr.fileno(), b"late warning\n")
                if not first and self.fault in ("exit", "missing"):
                    # Keep the peer alive until the real executor enters shutdown.
                    if not self.closing.wait(8):
                        self.failures.append("shutdown never entered")
                    if not self.image.exists() or self.fallbacks:
                        self.failures.append("cleanup or fallback overtook a live worker")
                    self.delayed.set()
                fail = self.fault == ("exit" if first else "last_exit")
                return 5 if fail else 0

            yield SimpleNamespace(stdout=io.BytesIO(output), wait=wait, kill=killed.set)
        finally:
            with self.lock:
                self.live -= 1
                self.closed.append(ids)

    def lookup(self, path):
        if Path(path) == BUILD / "warp-indexed.py":
            return self.reader
        self.assertEqual(Path(path), BUILD / "warp-split.py")
        return {"scan": self.fallback}

    def fallback(self, scratch, part):
        self.assertEqual((scratch, part), (self.raw.parent, 0))
        self.assertEqual(self.live, 0)
        self.assertCountEqual(self.calls, self.closed)
        self.assertFalse(self.image.parent.exists())
        self.fallbacks.append(part)
        return FALLBACK.copy()

    def invoke(self, fault=None, jobs=2):
        self.elf, self.nbytes = make_elf()
        self.tools, self.calls, self.closed, self.waited, self.fallbacks, self.failures = ([] for _ in range(6))
        self.lock, self.gate, self.closing, self.delayed = Lock(), Barrier(jobs), Event(), Event()
        self.fault, self.live, self.peak = fault, 0, 0
        closing = self.closing

        class ObservedPool(ThreadPoolExecutor):
            def shutdown(pool, *args, **kwargs):
                closing.set()
                return super().shutdown(*args, **kwargs)

        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            self.work = Path(folder)
            split = self.work / "review"
            split.mkdir()
            self.raw = split / "p0.raw.o"
            self.raw.write_bytes(b"." * (4 * SIZE))
            err = io.StringIO()
            with (patch.object(tempfile, "tempdir", str(self.work)),
                  patch.object(runpy, "run_path", self.lookup),
                  patch.object(sp, "Popen", self.open_tool),
                  patch.object(sp, "run", self.run_tool),
                  patch.dict(self.reader["scan_main"].__globals__, ThreadPoolExecutor=ObservedPool),
                  redirect_stderr(err)):
                active = ACTIVE.copy()
                if fault == "absent_owner":
                    active.add("_ZAbsent")
                result = self.pins["review_references"](split, active, jobs)
            self.assertEqual(self.live, 0)
            self.assertEqual(self.failures, [])
            self.assertCountEqual(self.closed, self.calls)
            self.assertEqual(list(self.work.iterdir()), [split])
            self.assertEqual(self.raw.read_bytes(), b"." * (4 * SIZE))
            if self.calls:
                self.assertEqual(self.peak, jobs)
                self.assertEqual(len(self.calls), jobs)
                self.assertCountEqual([i for group in self.calls for i in group], range(1,6))
            return result, err.getvalue()

    def test_valid_groups(self):
        for jobs in (2, 3, 4):
            with self.subTest(jobs=jobs):
                result, _ = self.invoke(jobs=jobs)
                self.assertEqual(result, {"_ZA", "_ZB"})
                self.assertEqual(self.tools, ["cuobjdump", "readelf"])
                self.assertCountEqual(self.calls, self.waited)
                self.assertFalse(self.fallbacks)

    def test_timeout_retries_after_cleanup(self):
        group = self.reader["read_group"]
        def deadline(cmd, env, part):
            return group(cmd, env, part, timeout=.3)
        with patch.dict(self.reader["scan_main"].__globals__, read_group=deadline):
            answer, message = self.invoke("stall")
        self.assertIn("nvdisasm timed out", message)
        self.assertEqual((answer, self.fallbacks), (FALLBACK, [0]))
        self.assertEqual(len(self.closed), 2)

    def test_extraction_and_inventory_rejection(self):
        for reason in ("many", "many_message", "cuobjdump_exit", "cuobjdump_warning",
                       "readelf_exit", "readelf_warning", "absent_owner"):
            with self.subTest(reason=reason):
                result, _ = self.invoke(reason)
                self.assertEqual((result, self.fallbacks, self.calls), (FALLBACK, [0], []))
                inspected = reason.startswith("readelf") or reason == "absent_owner"
                self.assertEqual(self.tools, ["cuobjdump", "readelf"] if inspected else ["cuobjdump"])

    def test_late_stdout_warning_discards_all_groups(self):
        result, err = self.invoke("stdout_diagnostic")
        self.assertEqual((result, self.fallbacks), (FALLBACK, [0]))
        self.assertEqual(len(self.calls), 2)
        self.assertIn("unexpected disassembly", err)
        self.assertNotIn("Indexed main review with", err)

    def test_rejected_worker_discards_all_groups(self):
        for reason in ("warning", "exit", "last_exit", "missing", "dup", "other", "truncated",
                       "bad_target", "missing_tool"):
            with self.subTest(reason=reason):
                result, _ = self.invoke(reason)
                self.assertEqual((result, self.fallbacks), (FALLBACK, [0]))
                self.assertEqual(len(self.calls), 2)
                if reason in ("exit", "last_exit", "warning"):
                    self.assertCountEqual(self.calls, self.waited)
                if reason in ("exit", "missing"):
                    self.assertTrue(self.delayed.is_set())


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        BUILD = Path(sys.argv.pop(1)).resolve()
    unittest.main()
