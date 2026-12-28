"""Compare trusted warp-split.py assignment excerpts. No subprocesses or external data."""
import ast
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zlib


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    data = Path(path).read_bytes()
    print(path, sha256(data).hexdigest(), flush=True)
    tree = ast.parse(data)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("split_args","assign","template_rows")]
    return compile(tree,path,"exec")


def run(code, n, rows, keep=(), families=None, fail=None, short=False, disk=False):
    entries = [(sig,"mock",name) for sig,name,_ in rows]
    plain = "\n".join(t for _,_,t in rows[:len(rows)-int(short)])+"\n"
    writes, logs, error = [], [], None

    class Output:
        def __truediv__(self, name):
            def write_text(text):
                if name == fail:
                    raise OSError(name)
                writes.append((name,text.encode()))
            return SimpleNamespace(write_text=write_text)

    env = dict(re=re, lru_cache=lru_cache, zlib=zlib, ensure=ensure,
               pins={"entries":lambda p:(entries[:2],entries[2:])},
               sp=SimpleNamespace(run=lambda *a,**k:SimpleNamespace(stdout=plain)),
               print=lambda *a,**k:logs.append((a,k)))
    exec(code, env)
    if disk:
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            out = Path(directory)
            env["assign"](None,out,n,keep,families)
            writes = sorted((p.name,p.read_bytes()) for p in out.iterdir())
    else:
        try:
            env["assign"](None,Output(),n,keep,families)
        except (OSError,ValueError) as exc:
            error = (type(exc),str(exc))
    return writes, logs, error


def fixture(n):
    # All side owners fall into {1,n}, even with many empty parts.
    names = []
    for owner in [n,1,n,1,1,n]:
        for index in range(10000):
            name = f"_Zmock{index}"
            if 1+zlib.crc32(name.encode())%n == owner and name not in names:
                names.append(name)
                break
    assert len(names) == 6
    return [("const X",names[0],"void z::nested<Pair<X, R>, 2>(Pair<int, long>)"),
            ("",names[1],"void a<0>()"),
            ("",names[2],"void a<0>()"),  # separate owners, equal sorted declaration
            ("void (*)(int, int), const X &",names[3],"void call<3>(void (*)(int, int), X const&)"),
            ("const X *",names[4],"void ptr<1>(X const*)"),
            ("double",names[5],"void ns::value<10>(double)")]


class Groups(unittest.TestCase):
    def compare(self,*args,**kwargs):
        before = run(codes[0],*args,**kwargs)
        for code in codes[1:]:
            self.assertEqual(before,run(code,*args,**kwargs))
        return before

    def test_all_part_counts(self):
        for n in range(1,65):
            rows = fixture(n)
            names = [name for _,name,_ in rows]
            for keep in [set(),set(names),{names[0],names[1],names[3]}]:
                with self.subTest(n=n, pins=len(keep)):
                    writes,_,error = self.compare(n,rows,keep)
                    self.assertIsNone(error)
                    self.assertEqual([f for f,_ in writes],
                                     [f"part{i}.{ext}" for i in range(n+1) for ext in ("inc","syms")])
                    files = dict(writes)
                    for i in range(n+1):
                        owners = {s for s in names if (0 if s in keep else 1+zlib.crc32(s.encode())%n)==i}
                        syms = files[f"part{i}.syms"].decode().splitlines()
                        self.assertEqual(Counter(syms),Counter(owners))
                        inc = files[f"part{i}.inc"].splitlines()
                        self.assertEqual(len(inc),len(names)-len(owners))
                        self.assertEqual(inc,sorted(inc))
                        if not owners:
                            self.assertEqual(files[f"part{i}.syms"],b"")
                        if len(owners)==len(names):
                            self.assertEqual(files[f"part{i}.inc"],b"")

    def test_all_parts_populated(self):
        for n in (1,2,7,17,64):
            by_owner = {}
            for i in range(10000):
                name = f"_Zdense{i}"
                by_owner.setdefault(1+zlib.crc32(name.encode())%n,name)
                if len(by_owner)==n:
                    break
            rows = [("X",name,f"void f<{idx}>(X)") for idx,name in by_owner.items()]
            rows.append(("Y","_Zmain","void f<0>(Y)"))
            writes,_,error = self.compare(n,rows,{"_Zmain"})
            self.assertIsNone(error)
            files = dict(writes)
            for i,name in [(0,"_Zmain"),*by_owner.items()]:
                self.assertEqual(files[f"part{i}.syms"],(name+"\n").encode())
                self.assertEqual(len(files[f"part{i}.inc"].splitlines()),n)
            self.assertEqual(len(by_owner),n)

    def test_filtered_and_duplicate(self):
        for n in (1,2,11,64):
            rows = fixture(n)
            rows.extend([rows[1],("X","_Zbad","int f<0>(X)"),("X,Y","_Zskip","void drop<1>(X)")])
            writes,_,error = self.compare(n,rows,families=({"call","ptr"},{rows[1][1]}))
            self.assertIsNone(error)
            self.assertEqual(sum(len(v.splitlines()) for k,v in writes if k.endswith(".syms")),6)

    def test_partial_output_and_errors(self):
        for n in (1,2,11,64):
            rows = fixture(n)
            full,_,_ = self.compare(n,rows)
            for pos in (0,1,len(full)//2,len(full)-2,len(full)-1):
                key = full[pos][0]
                prefix,_,err = self.compare(n,rows,fail=key)
                self.assertEqual(prefix,full[:pos])
                self.assertEqual(err,(OSError,key))
            for rs,short,why in [(rows,True,"Demangler count differs"),
                                 ([("X","_Zbad","void ordinary(X)")],False,"No template declarations")]:
                written,_,err = self.compare(n,rs,short=short)
                self.assertEqual((written,err),([],(ValueError,why)))

    def test_actual_files(self):
        for n in (1,2,64):
            rows = fixture(n)
            actual,_,_ = self.compare(n,rows,disk=True)
            self.assertEqual(actual,sorted(run(codes[0],n,rows)[0]))


if __name__=="__main__":
    codes = [load(p) for p in sys.argv[1:]]
    assert len(codes) >= 2
    unittest.main(argv=sys.argv[:1],verbosity=2)
