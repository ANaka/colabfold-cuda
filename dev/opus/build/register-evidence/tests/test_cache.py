"""python3 -IBS test_cache.py path/to/parent.py path/to/candidate.py -v"""
import ast
from contextlib import redirect_stderr
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import io
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
NAMES = ["_ZA", "_ZB", "_ZC", "_ZD", "_ZE"]


def load(path):
    wanted = {"entries", "_parse_entries", "registered", "names", "text",
              "ensure", "inventory", "preflight"}
    nodes = [f for f in ast.parse(path.read_text()).body
             if isinstance(f, ast.FunctionDef) and f.name in wanted]
    env = dict(re=re, sys=sys, lru_cache=lru_cache)
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), "exec"), env)
    return env


def reg(k):
    return f"__cudaRegisterEntry(handle, ((void ( *)(int))fn{k}), {k}, 1);\n"


def text(names=NAMES, tail=0):
    ready = len(names) - tail
    return ("".join(f"void __device_stub_{k}(int);\n" for k in names)
            + "".join(f"void __device_stub_{k}(int){{__cudaLaunch(((char *)((void ( *)(int))fn{k})));}}\n"
                      for k in reversed(names))
            + "".join(map(reg, names[:ready]))
            + ("__cudaRegisterEntry(handle, " if tail else ""))


def observe(fn, *args):
    err = io.StringIO()
    with redirect_stderr(err):
        try:
            value = fn(*args)
        except (OSError, ValueError) as exc:
            return type(exc), exc.args, err.getvalue()
    return "ok", value, err.getvalue()


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = load(OLD), load(NEW)
        cls.cache = staticmethod(cls.b["_parse_entries"])

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.p = self.root / "stub.c"
        self.cache.cache_clear()

    def compare(self, path, error=None):
        expected = observe(self.a["entries"], path)
        actual = observe(self.b["entries"], path)
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0], error or "ok")
        return actual[1]

    def test_large_and_nonascii_inputs(self):
        base = text()
        limit = 8 * 1024**2
        self.p.write_text(base.ljust(limit))
        self.compare(self.p)
        self.compare(self.p)
        before = self.cache.cache_info()
        self.assertEqual((before.hits, before.misses, before.currsize), (1, 1, 1))
        for value in [base.ljust(limit+1), base + "π"]:
            self.p.write_text(value)
            self.compare(self.p)
            self.compare(self.p)
            self.assertEqual(self.cache.cache_info(), before)
        self.p.write_text(base.ljust(limit))
        self.compare(self.p)
        self.assertEqual(self.cache.cache_info().hits, 2)

    def test_rewrite_same_size_inode_and_mtime(self):
        original = text()
        self.p.write_text(original)
        stamp = self.p.stat()
        old = self.compare(self.p)
        for edit in (original.replace("_ZB", "_ZQ"), original.replace("int", "abc")):
            self.p.write_text(edit)
            os.utime(self.p, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            now = self.p.stat()
            self.assertEqual((now.st_ino, now.st_size, now.st_mtime_ns),
                             (stamp.st_ino, stamp.st_size, stamp.st_mtime_ns))
            self.assertNotEqual(self.compare(self.p), old)
        self.assertEqual(self.cache.cache_info().misses, 3)

    def test_invalid_after_hit_does_not_poison_or_evict(self):
        good = text(tail=2)
        self.p.write_text(good)
        self.compare(self.p)
        self.compare(self.p)
        for bad in ("", "invalid", text()+reg("_ZA"), good+";", good.replace("fn_ZA", "fn_ZB", 1),
                    good.replace("void __device_stub__ZE(int);", ""),
                    good.replace("void __device_stub__ZD(int);", "void __device_stub__ZD(long);")):
            with self.subTest(suffix=bad[-40:]):
                self.p.write_text(bad)
                before = self.cache.cache_info()
                self.compare(self.p, ValueError)
                self.compare(self.p, ValueError)
                self.assertEqual(self.cache.cache_info().misses, before.misses+2)
                self.assertEqual(self.cache.cache_info().currsize, 1)
        self.p.write_text(good)
        self.compare(self.p)
        self.assertEqual(self.cache.cache_info().hits, 2)

    def test_deleted_or_symlinked_or_unreadable_after_hit(self):
        self.p.write_text(text())
        self.compare(self.p)
        self.compare(self.p)
        before = self.cache.cache_info()
        other = self.root / "moved"
        self.p.rename(other)
        self.compare(self.p, ValueError)
        self.p.symlink_to(other)
        self.compare(self.p, ValueError)
        self.p.unlink()
        other.rename(self.p)
        with patch.object(Path, "read_text", side_effect=PermissionError("read denied")):
            self.compare(self.p, PermissionError)
        self.assertEqual(self.cache.cache_info(), before)

    def test_returned_lists_are_independent(self):
        for tail in (0, 2):
            self.p.write_text(text(tail=tail))
            ready, recovered = self.compare(self.p)
            self.assertIsInstance(ready, list)
            self.assertIsInstance(recovered, list)
            for record in ready + recovered:
                self.assertIsInstance(record, tuple)
                self.assertTrue(all(isinstance(v, str) for v in record))
            ready[:] = [("mutated", "", "")]
            recovered.clear()
            recovered.append(("mutated", "", ""))
            newer = self.compare(self.p)
            self.assertIsNot(ready, newer[0])
            self.assertIsNot(recovered, newer[1])
            self.assertEqual(tuple(map(len, newer)), (len(NAMES)-tail, tail))
            self.assertEqual(self.b["registered"](self.p), set(NAMES))

    def test_every_cut_through_three_trailing_registrations(self):
        full = text()
        suffix = "".join(map(reg, NAMES[-3:]))
        head = full[:-len(suffix)]
        for cut in list(range(len(suffix)+1)) + [0, len(suffix), 0]:
            self.p.write_text(head+suffix[:cut])
            ready, tail = self.compare(self.p)
            self.assertEqual([k for _,_,k in ready+tail], NAMES)
            self.assertEqual(len(ready), 2+suffix[:cut].count(";"))
            self.assertEqual(self.compare(self.p), (ready, tail))

    def test_aliases_and_normalized_text(self):
        self.p.write_text(text())
        hard = self.root / "hard"
        copy = self.root / "copy"
        os.link(self.p, hard)
        copy.write_bytes(text().replace("\n", "\r\n").encode())
        for path in (self.p, hard, copy):
            self.compare(path)
        self.assertEqual(self.cache.cache_info().hits, 2)
        self.p.write_text(text(tail=1))
        self.assertEqual(len(self.compare(hard)[1]), 1)
        self.assertEqual(len(self.compare(copy)[1]), 0)
        self.assertEqual(self.cache.cache_info().misses, 2)

    def test_cross_thread_hit_and_rewrite(self):
        self.p.write_text(text(tail=2))
        first = self.compare(self.p)
        with ThreadPoolExecutor(max_workers=1) as pool:
            ready, recovered = pool.submit(self.b["entries"], self.p).result()
            self.assertEqual((ready, recovered), first)
            ready.clear()
            recovered.clear()
            self.assertEqual(self.compare(self.p), first)
            self.p.write_text(text(tail=1))
            next_read = pool.submit(self.b["entries"], self.p).result()
            self.assertEqual(next_read, self.a["entries"](self.p))
            self.assertNotEqual(next_read, first)
        self.assertEqual(tuple(self.cache.cache_info()), (2, 2, 2, 2))

    def test_lru_eviction(self):
        for letter in "ABACAB":
            self.p.write_text("// "+letter+"\n"+text())
            self.compare(self.p)
        self.assertEqual(tuple(self.cache.cache_info()), (2, 4, 2, 2))

    def test_preflight_rereads_all_paths(self):
        folder = self.root / ".sp"
        folder.mkdir()
        old = folder / "stub.c"
        old.write_text(text(NAMES[:4], 2))
        self.p.write_text(text())
        (folder/"part0.syms").write_text("_ZA")
        (folder/"part1.syms").write_text("_ZB")
        (folder/"newpin").write_text("")
        (self.root/".sp-pin").write_text("_ZA _ZOld")
        (self.root/"cf-af3-sp").write_text("placeholder")
        original = Path.read_text

        def tracked(path, *args, **kwargs):
            if path in (old, self.p):
                log.append(path)
            return original(path, *args, **kwargs)
        for current in (self.p, old):
            for include in (False, True):
                self.cache.cache_clear()
                expected = observe(self.a["preflight"], self.root, current, include)
                log = []
                with patch.object(Path, "read_text", tracked):
                    actual = observe(self.b["preflight"], self.root, current, include)
                self.assertEqual(actual, expected)
                new = {"_ZC","_ZD"} | ({"_ZE"} if current != old else set())
                self.assertEqual(actual[1], new | ({"_ZA", "_ZOld"} if include else set()))
                self.assertEqual(log, [old, current, old])
                self.assertEqual(self.cache.cache_info().hits, 2 if current == old else 1)


if __name__ == "__main__":
    OLD, NEW = (Path(sys.argv.pop(1)).resolve() for _ in range(2))
    unittest.main()
