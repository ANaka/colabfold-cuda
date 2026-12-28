"""Offline regression tests. Run python3 test_linked.py [path/to/warp-quick.py]."""
import ast
import sys
import threading
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCE = Path(__file__).with_name("warp-quick.py")


class Table(dict):
    pass


class LinkedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load only the function being tested. Supply its dependencies below.
        tree = ast.parse(SOURCE.read_text(), filename=str(SOURCE))
        fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "inspect_linked"]
        cls.code = compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE), "exec")

    def check(self, read, paths, jobs):
        def require(ok, message):
            if not ok:
                raise ValueError(message)

        def symbols(cmd):
            self.assertEqual(cmd, ["cuobjdump", "-symbols", "demo"])
            tags = ("qb_ptr", "LF_FL_PVOVF", "TOK_S192_OVF_MASK", "TOK_S192_OVF_MAX")
            return "\n".join("STT_OBJECT " + tag for tag in tags)

        logs = []
        ns = dict(resource_table=read, require=require, capture=symbols, log=logs.append,
                  ThreadPoolExecutor=ThreadPoolExecutor)
        exec(self.code, ns)
        ns["inspect_linked"]("demo", paths, {"Unit": 8}, 1, jobs=jobs)
        self.assertEqual(len(logs), 1)

    def test_later_failure_cannot_mask_first_mismatch(self):
        started = []
        later = threading.Event()

        def read(path):
            if path == "demo":
                return {"_ZUnit": (1,)}
            started.append(path)
            if path == "a":
                self.assertTrue(later.wait(5))
                return {"_ZUnit": (2,)}
            later.set()
            raise RuntimeError("later object failed")

        with self.assertRaisesRegex(ValueError, "^Linked kernel missing or changed: _ZUnit$"):
            self.check(read, ["a", "b", "c", "d"], jobs=2)
        self.assertCountEqual(started, ["a", "b"])

    def test_duplicate_before_mismatch(self):
        def read(path):
            return {"_ZUnit": (2 if path == "b" else 1,)}

        with self.assertRaisesRegex(ValueError, "^Duplicate active kernel _ZUnit$"):
            self.check(read, ("a", "b"), jobs=2)

    def test_iterator_keeps_serial_order(self):
        def paths():
            yield "a"
            self.fail("advanced past a bad object")

        with self.assertRaisesRegex(ValueError, "^Linked kernel missing or changed: _ZUnit$"):
            self.check(lambda p: {} if p == "demo" else {"_ZUnit": (1,)}, paths(), jobs=4)

    @unittest.skipUnless(sys.implementation.name == "cpython", "requires immediate reference release")
    def test_at_most_four_live_tables(self):
        paths = [str(i) for i in range(8)]
        ready = threading.Barrier(4, timeout=5)
        refs, live = [], []

        def read(path):
            if path == "demo":
                return {"_ZUnit" + p: (1,) for p in paths}
            row = Table({"_ZUnit" + path: (1,)})
            refs.append(weakref.ref(row))
            live.append(sum(ref() is not None for ref in refs))
            ready.wait()  # Materialize every table before the first can be consumed.
            return row

        self.check(read, paths, jobs=8)
        self.assertEqual(max(live), 4)
        self.assertFalse(any(ref() is not None for ref in refs))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        SOURCE = Path(sys.argv.pop(1))
    unittest.main()
