"""Compare recovered lists from two trusted warp-pins.py excerpts, offline.

python3 -IBS test_casts.py BASE/warp-pins.py NEW/warp-pins.py
"""
import ast
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import sys
import unittest


def load(path):
    data = Path(path).read_bytes()
    print(path, hashlib.sha256(data).hexdigest(), flush=True)
    tree = ast.parse(data)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
                 n.name in ("ensure", "_parse_entries", "entries")]
    env = dict(re=re, lru_cache=lru_cache, text=lambda s:s)
    exec(compile(tree, path, "exec"), env)
    return env


def fixture(pairs, count=1, partial=True):
    protos, wrappers, regs, values = [], [], [], []
    for i, (signature, prototype) in enumerate(pairs):
        name, symbol = f"_Ztoy{i}", f"toy{i}"
        head = f"void __device_stub_{name}({prototype})"
        cast = f"((void ( *)({signature})){symbol})"
        extra = "" if i%2 else ", 1U"
        protos.append(head+";")
        wrappers.append(head+"{ __cudaLaunch(((char *)"+cast+")"+extra+"); }")
        regs.append(f"__cudaRegisterEntry(s, {cast}, {name}, (-1));")
        values.append((signature,symbol,name))
    suffix = [regs[count][:29]] if partial and count<len(regs) else []
    text = "\n".join(protos+wrappers[::-1]+regs[:count]+suffix)+"\n"
    return text, (tuple(values[:count]),tuple(values[count:]))


PAIRS = [
    ("int","int"), ("",""), ("const Arg","const Arg &"),
    ("const __grid_constant__ T<X, Y>","const __grid_constant__ T<X, Y>&"),
    ("double*, const long &","double *,const long&&"),
    ("const α<U, β>,\tX","const\u2003α<U,\u00a0β> &,\u3000X"),
    ("void (*)(int, double), int","void (*)(int,double), int&"),
    ("const Arg","const Arg &"), ("const Arg","const Arg")
]


class Casts(unittest.TestCase):
    def check(self, data, expected):
        for module in modules:
            # Bypass the two-item full-text cache for every differential case.
            parse = module["_parse_entries"].__wrapped__
            if isinstance(expected,str):
                with self.assertRaises(ValueError) as caught:
                    parse(data)
                self.assertEqual(str(caught.exception),expected)
            else:
                self.assertEqual(parse(data),expected)

    def test_mixed_and_partial(self):
        for i in range(1,len(PAIRS)+1):
            for partial in (False,True):
                with self.subTest(count=i, partial=partial):
                    self.check(*fixture(PAIRS,i,partial))

    def test_normalized_equality_does_not_replace_raw_prefix(self):
        text,_ = fixture([("const X","const X &"),("int","int")])
        self.check(text.replace("((void ( *)(const X))toy0),","((void ( *)(const X&))toy0),"),
                   "Registration prefix disagrees with launch wrappers")

    def test_distinct_and_eviction(self):
        seq = [0,0,*range(1,320),0,319,1,1]
        pairs = [(f"const Grid<{i}>",f"const Grid<{i}> &") for i in seq]
        self.check(*fixture(pairs))
        # Wrappers are walked in reverse, so slot 0 is checked after cache churn.
        pairs[0] = (pairs[0][0], "const Grid<1> &")
        self.check(fixture(pairs)[0],"Launch and prototype disagree for _Ztoy0")

    def test_independent_mismatch_after_warmup(self):
        for pair in [("const Arg","const Other &"), ("const Other","const Arg &")]:
            pairs = [pair]+[("const Arg","const Arg &")]*32+[("const Other","const Other &")]
            self.check(fixture(pairs)[0],"Launch and prototype disagree for _Ztoy0")

    def test_changed_cast(self):
        for proto in ("int *","Int", "int\u200b","int,long","unsigned int"):
            self.check(fixture([("int","int"),("int",proto)])[0],
                       "Launch and prototype disagree for _Ztoy1")

    def test_malformed(self):
        text,_ = fixture([("int","int"),("int","int &")])
        lines = text.splitlines()
        launch = lines[2].split("{ ")[1].split(" }")[0]
        invalid = "Unsupported kernel launch cast in _Ztoy1"
        cases = [
            ("", "Unsupported registration list"),
            (text+";", "Malformed registration"),
            (text.replace(", _Ztoy0,",", _Zmissing,"), "Registration missing its device stub"),
            (text.replace(lines[1],"",1), "Incomplete kernel prototype list"),
            (text.replace(launch,""), invalid),
            (text.replace(launch,launch+launch), invalid),
            (text.replace(launch,launch[:-2]+", 1);"), invalid),
            (text.replace(lines[2],""), "Incomplete kernel wrapper list"),
            (text.replace(lines[-1],lines[-2]), "Duplicate kernel registration"),
            (text.replace("))toy0), _Ztoy0", "))other), _Ztoy0"), "Registration prefix disagrees with launch wrappers"),
        ]
        for i,(bad,why) in enumerate(cases):
            with self.subTest(case=i):
                self.check(bad, why)

    def test_repeated_reads_and_changes(self):
        ascii_text, expected = fixture(PAIRS[:4])
        unicode_text, other = fixture(PAIRS)
        bad = ascii_text.replace("const Arg &","const Different &")
        for module in modules:
            read = module["entries"]
            for data,values in [(ascii_text,expected),(unicode_text,other)]:
                ready,recovered = read(data)
                ready.clear()
                recovered.clear()
                self.assertEqual(read(data),tuple(map(list,values)))
            with self.assertRaisesRegex(ValueError,"^Launch and prototype disagree for _Ztoy2$"):
                read(bad)
            self.assertEqual(read(ascii_text),tuple(map(list,expected)))


if __name__ == "__main__":
    modules = [load(p) for p in sys.argv[1:]]
    assert len(modules) >= 2
    unittest.main(argv=sys.argv[:1], verbosity=2)
