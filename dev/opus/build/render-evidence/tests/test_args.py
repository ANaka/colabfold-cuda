"""Compare assign() excerpts from two trusted warp-split.py files offline.

python3 -IBS test_args.py PARENT/warp-split.py CANDIDATE/warp-split.py
The sibling warp-pins.py supplies the actual synthetic registration parser.
"""
import ast
from contextlib import redirect_stdout
from functools import lru_cache
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
import zlib


def load(path, names, **env):
    raw = path.read_bytes()
    print(path, sha256(raw).hexdigest(), flush=True)
    module = ast.parse(raw)
    module.body = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in module.body} == set(names)
    exec(compile(module, str(path), "exec"), env)
    return env


def stub(rows, cut=None):
    decl, body, registrations = [], [], []
    for i, (sig, _) in enumerate(rows):
        name = f"_Zslot{i}"
        head = f"void __device_stub_{name}({sig})"
        cast = f"((void ( *)({sig}))slot{i})"
        decl.append(head+";")
        body.append(head+"{ __cudaLaunch(((char *)"+cast+"), 1U); }")
        registrations.append(f"__cudaRegisterEntry(s, {cast}, {name}, (-1));")
    if cut is not None:
        registrations = registrations[:cut]+[registrations[cut][:28]]
    return "\n".join(decl+body[::-1]+registrations)+"\n"


class Formatter:
    def __init__(self, path):
        reader = path.with_name("warp-pins.py")
        functions = ["text","ensure","entries"]
        if b"def _parse_entries(" in reader.read_bytes():
            functions.append("_parse_entries")
        pins = load(reader, functions, re=re, lru_cache=lru_cache)
        env = load(path, ["split_args","assign"] + (["template_rows"] if b"def template_rows(" in path.read_bytes() else []), re=re, zlib=zlib, pins=pins, ensure=pins["ensure"],
                   sp=NS(run=self.demangle), lru_cache=self.cache)
        self.assign = env["assign"]
        self.caches = []

    def cache(self, **kwargs):
        def wrap(fn):
            cached = lru_cache(**kwargs)(fn)
            self.caches.append(cached)
            return cached
        return wrap

    def demangle(self, cmd, **kwargs):
        self.requests.append((cmd,kwargs))
        if self.failure:
            raise self.failure
        return NS(stdout="\n".join(self.desc)+"\n")

    def run(self, root, desc, keep, families, failure):
        self.desc, self.failure, self.requests, self.caches = desc, failure, [], []
        log = StringIO()
        error = None
        with tempfile.TemporaryDirectory(dir=root) as directory:
            out = Path(directory)
            with redirect_stdout(log):
                try:
                    self.assign(root/"stub.c",out,3,keep,families)
                except (ValueError, OSError) as exc:
                    error = (type(exc),str(exc))
            files = {f.name:f.read_bytes() for f in out.iterdir()}
        return files, log.getvalue(), error, self.requests


class Cases(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def compare(self, rows, cut=None, keep=(), families=None, raw=None, desc=None, failure=None, error=None):
        (self.root/"stub.c").write_text(stub(rows,cut) if raw is None else raw)
        if desc is None:
            desc = [r[1] for r in rows]
        results = [fmt.run(self.root, desc, keep, families, failure) for fmt in (parent, candidate)]
        self.assertEqual(*results)
        files, log, actual, requests = results[1]
        self.assertEqual(actual,error)
        if requests:
            self.assertEqual(requests, [(["c++filt","--no-strip-underscore"], dict(
                input="".join(f"_Zslot{i}\n" for i in range(len(rows))), check=True, capture_output=True, text=True))])
        if error:
            self.assertFalse(files)
            return
        self.assertEqual(len(files),8)
        if cut is not None:
            self.assertIn(f"Recovered {len(rows)-cut} buffered registrations", log)
        return b"".join(v for k,v in files.items() if k.endswith(".inc")).decode(), files

    def stats(self, hits, misses):
        self.assertEqual(len(candidate.caches),1)
        self.assertEqual(tuple(candidate.caches[0].cache_info()),(hits,misses,256,min(misses,256)))

    def test_both_keys_and_pin_hints(self):
        rows = [("const Arg", "void foo<0>(T)"),("Arg","void foo<1>(T)"),
                ("const Arg","void bar<0>(U)"),("const Arg","void ns::foo<3>(T)"),
                ("const Arg","void foo<0>(V)"),("const Arg","void foo<2>(T)")]
        text, files = self.compare(rows, keep={"_Zslot0"}, families=({"bar","foo"},{"_Zslot3"}))
        self.assertIn("foo<0>(const __grid_constant__ T);",text)
        self.assertIn("foo<0>(const __grid_constant__ V);",text)
        self.assertIn("foo<1>(T);",text)
        self.assertIn("bar<0>(const __grid_constant__ U);",text)
        self.assertIn("ns::foo<3>(const __grid_constant__ T);",text)
        self.assertEqual(files["part0.syms"], b"_Zslot0\n")
        self.stats(2,4)

    def test_qualifiers_nesting_and_empty(self):
        sig = "const X, const X *, const X&, const X&&, void (*)(int, long), volatile Y, const P<Q<R, S>, U>"
        types = "X, X const*, X const&, X const&&, void (*)(int, long), Y, P<Q<R, S>, U>"
        rows = [(sig, f"void ns::f<P<int, long>, {i}>({types})") for i in range(3)]
        rows += [("","void nil<0>()"), ("","void nil<1>()")]
        text,_ = self.compare(rows)
        self.assertIn("nil<0>();",text)
        self.assertIn("const __grid_constant__ X, X const*, X const&, X const&&, void (*)(int, long), Y, "
                      "const __grid_constant__ P<Q<R, S>, U>", text)
        self.stats(3,2)

    def test_buffered_recovery(self):
        rows = [("const X",f"void f<{i}>(X)") for i in range(6)]
        full = self.compare(rows)
        for cut in range(1,len(rows)):
            self.assertEqual(full,self.compare(rows,cut=cut))
            self.stats(5,1)

    def test_bad_count_and_skip(self):
        bad = [("X, Y","void f<1>(X)"), ("X, Y","void f<2>(X)"),
               ("X","void ordinary(X)"),("X","int f<1>(X)"),("X","??")]
        self.compare(bad,error=(ValueError,"No template declarations"))
        self.stats(1,1)
        text,_ = self.compare(bad + [("X","void f<3>(X)"),("X, Y","void f<4>(X, Y)")])
        self.stats(1,3)
        self.assertNotIn("f<1>",text)
        self.assertIn("f<3>(X);",text)
        self.assertIn("f<4>(X, Y);",text)

    def test_malformed_and_failed_demangle(self):
        rows = [("const Arg","void bar<1>(X)"),("Arg","void bar<2>(X)")]
        self.compare(rows,raw=stub(rows)+"__cudaRegisterEntry(bad);",error=(ValueError,"Malformed registration"))
        self.compare(rows,desc=["one only"],error=(ValueError,"Demangler count differs"))
        self.compare(rows,failure=OSError("mock error"),error=(OSError,"mock error"))
        self.assertFalse(candidate.caches)
        self.compare(rows)
        self.stats(0,2)

    def test_edits_same_symbols_and_same_file(self):
        for sig, ty in [("const X","X"),("X","X"),("X","Y"),("const X","X")]:
            rows=[(sig,f"void f<{i}>({ty})") for i in range(2)]
            text,_ = self.compare(rows)
            self.stats(1,1)
            self.assertEqual("const __grid_constant__" in text, sig.startswith("const "))
            self.assertIn(ty+");",text)

    def test_every_key_unique(self):
        rows = [("Arg", f"void f<{i}>(Item<{i}>)") for i in range(260)]
        self.compare(rows)
        self.stats(0,260)

    def test_failed_parse_and_retry(self):
        rows = [("X", "void f<0>(X)"), ("X", "void f<1>(X)"), ("X", "void f<2>(Throw)")]
        defaults = [fmt.assign.__globals__["split_args"] for fmt in (parent,candidate)]
        def failing_split(s):
            if s == "Throw":
                raise ValueError("synthetic parser failure")
            return defaults[0](s)
        try:
            for fmt in (parent,candidate):
                fmt.assign.__globals__["split_args"] = failing_split
            self.compare(rows,error=(ValueError,"synthetic parser failure"))
            self.assertEqual(tuple(candidate.caches[0].cache_info()),(1,2,256,1))
        finally:
            for fmt,fn in zip((parent,candidate),defaults):
                fmt.assign.__globals__["split_args"] = fn
        text,_ = self.compare(rows)
        self.assertIn("f<2>(Throw);",text)
        self.stats(1,2)

    def test_eviction(self):
        seq = list(range(256)) + [0,256,0,1]
        rows = [(f"const Item<{j}>",f"void f<{i}>(Item<{j}>)") for i,j in enumerate(seq)]
        text,_ = self.compare(rows)
        self.assertIn("f<259>(const __grid_constant__ Item<1>);",text)
        self.stats(2,258)


if __name__ == "__main__":
    parent,candidate = (Formatter(Path(f)) for f in sys.argv[1:3])
    unittest.main(argv=[sys.argv[0]],verbosity=2)
