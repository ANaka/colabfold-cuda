"""Usage: python3 -IBS compare_parse.py OLD_READER.py NEW_READER.py (trusted files only)."""
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
import runpy
import sys

TARGET = b'\t.target\tsm_90a\n\t.elftype\t@"ET_EXEC"\n'
OPS = {"r": "R4", "0": "c[0x0][0x28]", "3": "c[0x3][0x10]", "4": "c[0x4][0x20]", "x": "c[0x34]"}
SECOND = b"                 /* 0x000fe20000000800 */\n"


def section(name, tags):
    data = bytearray(f'\t.section\t.text.{name},"ax",@progbits\n{name}:\n'.encode())
    for i, tag in enumerate(tags):
        data += (f"    /*{i*16:04x}*/ FFMA R1, R2, R3, {OPS[tag]} ; "
                 f"/* 0x{i+17:016X} */\n").encode() + SECOND
    return bytes(data)


def outcome(parse, data, expected):
    stream = BytesIO(data)
    try:
        value = parse(stream, expected.copy())
    except ValueError as error:
        return type(error), str(error), stream.tell()
    return type(value), value, stream.tell()


def compare(old, new):
    passed = rejected = 0

    def check(label, data, expected, wanted=None):
        nonlocal passed, rejected
        a, b = (outcome(fn, data, expected) for fn in (old, new))
        if a != b:
            raise AssertionError((label, a, b))
        if wanted is None:
            if a[0] is not ValueError or not a[1]:
                raise AssertionError((label, "expected diagnostic", a))
            rejected += 1
        else:
            if a != (set, wanted, len(data)):
                raise AssertionError((label, wanted, a))
            passed += 1

    # Every four-instruction mix, including repeated hits, misses and either bank.
    for chars in product(OPS, repeat=4):
        tags = "".join(chars)
        hits = {"add"} if {"3", "4"}.intersection(tags) else set()
        check(tags, TARGET+section("add", tags), {"add": (9, 64)}, hits)
    multi = section("mul", "r0x")+section("$add.1", "r"*4096+"4")+section("sub", "343")
    check("late hit and section reset", TARGET+multi,
          {"sub": (3, 48), "mul": (5, 48), "$add.1": (7, 4097*16)}, {"sub", "$add.1"})

    data = TARGET+section("add", "3r4r")
    expected = {"add": (9, 64)}
    # Every incomplete prefix after a confirmed hit, including a missing whole pair.
    for end in range(data.index(SECOND)+len(SECOND), len(data)-1):
        check(f"post-hit truncation at {end}", data[:end], expected)
    for label, broken in [
        ("wrong offset", data.replace(b"/*0010*/", b"/*0020*/", 1)),
        ("bad first word", data.replace(b"0x0000000000000012", b"0x12", 1)),
        ("bad last word", data[:-len(SECOND)]+b"/* 0x123 */\n"),
        ("excess pair", data.replace(b"/*0010*/", SECOND+b"/*0010*/", 1)),
        ("unknown section", data+section("extra", "r")),
        ("duplicate section", data+section("add", "4")),
        ("invalid section", data+section("bad+name", "r")),
        ("tail marker", data+b"// c[0x3]\n"),
        ("tail text", data+b"unrecognized data\n"),
        ("second target", data+TARGET),
    ]:
        if broken == data:
            raise AssertionError((label, "no mutation"))
        check(label, broken+b"// unread tail\n", expected)
    check("missing declared section", data, {**expected, "sub": (5, 16)})
    print(f"PASS {passed} expected returns and {rejected} expected refusals")
    print(f"Matched result type and value or exception type and text, and byte position in all {passed+rejected} cases.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    readers = []
    for tag, path in zip(("old", "new"), sys.argv[1:]):
        print(tag, sha256(Path(path).read_bytes()).hexdigest())
        readers.append(runpy.run_path(path)["parse"])
    compare(*readers)
