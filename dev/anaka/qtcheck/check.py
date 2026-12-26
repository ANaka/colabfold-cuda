"""CPU-only checks for the supplemental fixture construction and exact result."""
from pathlib import Path
import re
import runpy
import struct

here = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O")
source = runpy.run_path(str(here / "gen.py"))["sources"]()["plane.cu"]
assert source.count(b"int main(") == 1
host = (here / "main.inc").read_text()


def table(name):
    data = re.search(r"int " + name + r"\[\] = \{([^}]*)\}", host)[1]
    return [int(x) for x in data.split(",")]


pos, key = table("position"), table("key")
for k in range(1024):
    offset = (k & ~15) + 2*(k & 6) + ((k & 8) >> 2) + (k & 1)
    assert offset == (k & ~15) + pos[k & 15]
    assert (offset & ~15) + key[offset & 15] == k
assert all({(37*q + 71*h + 19) % 1000 for q in range(1000)} == set(range(1000)) for h in range(16))


def fraction(g, k, d):
    return (k + 13*g + (2*g+1)*d) % 1024


assert len({(fraction(g, k, 0), fraction(g, k, 1)) for g in range(80) for k in range(1000)}) == 80000
assert all(len({fraction(g, 0, d) for d in range(48)}) == 48 for g in range(80))


def val(bits):
    return struct.unpack("e", struct.pack("H", bits))[0]


def bits(x):
    return struct.unpack("H", struct.pack("e", x))[0]


def fold(score, anchor):
    b = val(bits(anchor * val(0x8040)))
    return val(bits(max(0, score * val(0x0040) + b)) << 4)


hi, lo = val(0x9400), val(0x9400 + 255*64)
assert (hi, lo) == (-2**-10, -62)
assert fold(hi, -10) == fold(lo, -72) == 1/32 and fold(lo, -10) == 0
assert val(0x0640) + val(0x0040)*(-72 + 10) < 0  # rescale of older partial sums
for sign in (0, 0x8000):
    for frac in range(1024):
        v = sign | 0x2c00 | frac
        p = fold(hi, -10)
        assert bits(val(bits(val(v)*p)) / val(bits(p/256)) * 0.5) == v + (7 << 10)
print("PASS source prefix, padding, 16 permutations, 80000 row signatures, 2048 exact half tags")
