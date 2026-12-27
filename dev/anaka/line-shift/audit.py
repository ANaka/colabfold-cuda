"""Descriptive CUDA text diagnostics. Never use this report for cache reuse.

Only the existing directive and module-ID rules affect the SHA-256. The
token report compares normalized lines by index and retains both sides of
every difference (JSON text is a reversible Latin-1 view of the bytes).
It does not infer binding, semantics, or equivalence of compiled code.
"""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
import argparse
import json
import re

MODULE = re.compile(rb"_INTERNAL_[0-9a-fA-F]{8}_(\d+_[A-Za-z0-9_]+_)[0-9a-fA-F]{8}")
TOKEN = re.compile(r"""
    (?P<space>\s+)
  | (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<string>(?:u8|[LuU])?"(?:\\.|[^"\\\n])*"[a-zA-Z_0-9$]*)
  | (?P<char>(?:u8|[LuU])?'(?:\\.|[^'\\\n])*'[a-zA-Z_0-9$]*)
  | (?P<unsupported>(?:u8|[LuU])?R"|/\*|\*/|["'\\]|[^\x20-\x7e])
  | (?P<number>\.?[0-9](?:[eEpP][+-]|[a-zA-Z_0-9.$]|'[a-zA-Z_0-9])*)
  | (?P<identifier>[a-zA-Z_$][a-zA-Z_0-9$]*)
  | (?P<punctuation>.)
""", re.X | re.ASCII)
DIGITS = re.compile(r"[0-9]+")


def _lines(data):
    return [MODULE.sub(rb"_INTERNAL_<MOD>_\1<MOD>", line).decode("latin1")
            for line in data.splitlines(keepends=True)
            if not line.startswith((b"# ", b"#line "))]


def _tokens(line):
    return [(m.lastgroup, m.group()) for m in TOKEN.finditer(line or "")]


def _pairs(a, b):
    # Use exact positions on matching shapes. Realign only to describe other
    # edits. Such a line cannot contribute to a rename-only diagnosis.
    if [k for k, _ in a] == [k for k, _ in b]:
        yield from zip(a, b)
    else:
        for _, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            yield from zip_longest(a[i:j], b[k:l], fillvalue=(None, None))


def compare(left: bytes, right: bytes) -> dict:
    """Compare two raw .gpu contents. All line numbers refer to normalized IR."""
    sides = [_lines(data) for data in (left, right)]
    hashes = [sha256("".join(lines).encode("latin1")).hexdigest() for lines in sides]
    changes, unsupported = [], []
    occurrences, classes = Counter(), Counter()
    forward, reverse = defaultdict(set), defaultdict(set)
    for n, (x, y) in enumerate(zip_longest(*sides), 1):
        a, b = _tokens(x), _tokens(y)
        if any(k == "unsupported" for k, _ in a + b):
            unsupported.append(n)
        tags = set()
        if [k for k, _ in a] != [k for k, _ in b]:
            tags.add("shape")
        if x != y and any((s or "").lstrip().startswith("#") for s in (x, y)):
            tags.add("directive")
        for (kx, u), (ky, v) in _pairs(a, b):
            if kx == "identifier":
                forward[u].add(v if ky == kx else None)
            if ky == "identifier":
                reverse[v].add(u if kx == ky else None)
            if (kx, u) == (ky, v):
                continue
            if kx == ky == "identifier":
                # Digit runs must already exist in matching positions.
                digit_edit = DIGITS.split(u) == DIGITS.split(v)
                occurrences[u, v] += 1
                kinds = {"identifier_digits" if digit_edit else "identifier_other"}
            else:
                kinds = {kx, ky} - {None}
            tags.update(kinds)
            classes.update(kinds)
        if x != y:
            changes.append(dict(line=n, classes=sorted(tags), left=x, right=y))
    # Both directions include unchanged identifiers, even on unchanged lines.
    mapping = [dict(left=u, right=v, count=count,
                    consistent=len(forward[u]) == len(reverse[v]) == 1)
               for (u, v), count in sorted(occurrences.items())]
    consistent = sum(pair["consistent"] for pair in mapping)
    if not changes:
        diagnosis = "same_normalized_text"
    elif unsupported:
        diagnosis = "unsupported_syntax"
    elif any(row["classes"] != ["identifier_digits"] for row in changes):
        diagnosis = "other_changes"
    elif consistent != len(mapping):
        diagnosis = "nonbijective_identifier_digits"
    else:
        diagnosis = "bijective_identifier_digits"
    return dict(sha256=hashes, lines=list(map(len, sides)), diagnosis=diagnosis,
                changed_lines=len(changes), token_changes=dict(classes),
                literal_changes=sum(classes[k] for k in ("number", "string", "char")),
                consistent_renames=consistent, renames=mapping,
                unsupported_lines=unsupported, discrepancies=changes)


def self_test():
    if not __debug__:
        raise SystemExit("Run the self-test with assertions enabled")
    a = b"unsigned __cuda_local_var_12_x = 17U;\nreturn __cuda_local_var_12_x;\n"
    b = a.replace(b"12_x", b"20_x")
    audit = compare(a, b)
    assert audit["diagnosis"] == "bijective_identifier_digits"
    assert audit["consistent_renames"] == 1 and audit["renames"][0]["count"] == 2
    assert [r["line"] for r in audit["discrepancies"]] == [1, 2]
    assert compare(b'# 2 "a"\n'+a, b'#line 11 "b"\n'+a)["diagnosis"] == "same_normalized_text"
    mod = b"_INTERNAL_fedcba98_2_ab_abcdef01"
    assert compare(mod, mod.replace(b"fedcba98", b"12345678"))["diagnosis"] == "same_normalized_text"
    for x, y in [(b"x1 x1", b"x2 x3"), (b"x1 x2", b"x3 x3"),
                 (b"x1\nx1", b"x2\nx1"), (b"x1\nx2", b"x2\nx2")]:
        r = compare(x, y)
        assert r["diagnosis"] == "nonbijective_identifier_digits" and not r["consistent_renames"]
    for x, y in [(a, b.replace(b"17U", b"19U")), (b"0x1fU", b"0x2fU"),
                 (b"1.0e-5f", b"1.0e-6f"), (b'"x1"', b'"x2"'), (b"'1'", b"'2'")]:
        r = compare(x, y)
        assert r["diagnosis"] == "other_changes" and r["literal_changes"] == 1
    for x, y in [(a, b+b";"), (a, b+b"\n"), (b"a1", b"b1"), (b"x1", b"x"),
                 (b"// x1", b"// x2"), (b"/*\nx1\n*/", b"/*\nx2\n*/"),
                 (b"1+2", b"1-2"), (b"#include <x1>", b"#include <x2>")]:
        assert compare(x, y)["diagnosis"] in ("other_changes", "unsupported_syntax")
    print("synthetic diagnostics passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    if args.self_test and not args.files:
        self_test()
    elif len(args.files) == 2 and not args.self_test:
        print(json.dumps(compare(*(p.read_bytes() for p in args.files)), indent=2))
    else:
        parser.error("supply two .gpu files or --self-test")
