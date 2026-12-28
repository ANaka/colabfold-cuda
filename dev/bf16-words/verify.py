"""Verify the 520 packed BF16 observations. Usage: python3 -IBS verify.py FILE.jsonl"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

OPS = ("mul", "tanh", "fma", "direct_tanh", "direct_fma",
       "literal_mul", "literal_tanh", "literal_fma")
FIRST = (0x7fff7fff, 0x7ffe7ffe, 0xfffefffe, 0xffffffff, 0x7fff7ffe,
         0xfffeffff, 0x7fc07fc0, 0x7f807f80, 0x3f803f80, 0x00000000,
         0x80008000, 0xff80ff80)
NANS = [*range(0x7f81, 0x8000), *range(0xff81, 0x10000)]
WORDS = [*FIRST, *(w for n in NANS for w in (0x3f800000 | n, (n << 16) | 0x3f80))]
HEX = re.compile("[0-9a-f]{8}")
LANES = ("low", "high")
ONE = 0x3f80


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def decode(raw):
    lines = raw.decode("utf-8").splitlines()
    if len(lines) != len(WORDS):
        raise ValueError(f"expected {len(WORDS)} rows, found {len(lines)}")
    rows = []
    for i, (line, expected) in enumerate(zip(lines, WORDS)):
        record = json.loads(line, object_pairs_hook=unique)
        if not isinstance(record, dict) or set(record) != {"i", "x", *OPS}:
            raise ValueError(f"row {i} fields")
        if type(record["i"]) is not int or record["i"] != i:
            raise ValueError(f"row {i} index")
        if record["x"] != f"{expected:08x}":
            raise ValueError(f"row {i} expected x={expected:08x}")
        if any(not isinstance(record[k], str) or not HEX.fullmatch(record[k]) for k in OPS):
            raise ValueError(f"row {i} expected lowercase eight-digit hexadecimal words")
        rows.append({k: int(record[k], 16) for k in ("x", *OPS)})
    return rows


def lane(word, p):
    return (word >> (16 * p)) & 0xffff


def nan_class(x):
    return ("negative" if x & 0x8000 else "positive") + ("_quiet" if x & 64 else "_signaling")


def fma_one(t):
    # For a positive tanh below 1, (1+t)/2 is in [0.5, 1], 1/256 per step.
    # Round 128*t exactly, including a tie across the boundary to 1.
    e, m = divmod(t, 128)
    steps = Fraction(m + (128 if e else 0), 1 << (127 - max(1, e)))
    return 0x3f00 + round(steps)


def control_expected(x, op, row, p):
    if op.endswith("mul"):
        return (0, 0x8000) if x == 0x8000 else (x,)
    if op.endswith("tanh"):
        if x == ONE:
            return range(1, ONE)  # approximate, record the actual bits separately
        if x == 0x8000:
            return (0, 0x8000)
        return ({0: 0, 0x7f80: ONE, 0xff80: 0xbf80}[x],)
    if x in (0, 0x8000):
        return (0x3f00,)
    if op == "direct_fma":
        return (x,)  # +1 or either infinity
    if x != ONE:
        return (ONE if x == 0x7f80 else 0,)
    t = lane(row["literal_tanh" if op == "literal_fma" else "tanh"], p)
    return (fma_one(t),) if 0 < t < ONE else ()


def verify(raw):
    rows = decode(raw)
    problems = []
    result = {}
    for op in OPS:
        hist = {name: {} for name in LANES}
        sweep = {}
        pair_changes = []
        partner_changes = 0
        nan_count = 0
        for i, row in enumerate(rows):
            for p, pos in enumerate(LANES):
                x, y = lane(row["x"], p), lane(row[op], p)
                if (x & 0x7fff) > 0x7f80:
                    nan_count += 1
                    if (y & 0x7fff) <= 0x7f80:
                        problems.append(f"{op} row {i} {pos} lost NaN {x:04x} -> {y:04x}")
                    if i >= len(FIRST):
                        sweep[x, p] = y
                        hist[pos].setdefault(nan_class(x), Counter())[f"{y:04x}"] += 1
                    continue
                if y not in control_expected(x, op, row, p):
                    problems.append(f"{op} row {i} {pos} control {x:04x} -> {y:04x}")
                if i >= len(FIRST) and y != lane(rows[8][op], p):
                    partner_changes += 1
                    problems.append(f"{op} row {i} {pos} +1 differs from row 8")
        # Compare the same NaN in the same lane, changing its partner from +1.
        for i, row in enumerate(rows[:7]):
            for p, pos in enumerate(LANES):
                x, y = lane(row["x"], p), lane(row[op], p)
                ref = sweep[x, p]
                if y != ref:
                    pair_changes.append(dict(i=i, lane=pos, x=f"{x:04x}", with_one=f"{ref:04x}",
                                             with_nan=f"{y:04x}"))
        unequal = sum(sweep[x, 0] != sweep[x, 1] for x in NANS)
        result[op] = dict(nan_lanes=nan_count, sweep_outputs_by_input=hist,
                          nan_lane_changes_of_254=unequal, nan_partner_changes_of_14=pair_changes,
                          one_partner_changes_of_508=partner_changes)
    controls = [{k: f"{v:08x}" for k, v in row.items()} for row in rows[:len(FIRST)]]
    # tanh(1) lies in [0.5, 1). Report distances in BF16 codes, not an error tolerance.
    nearest = 0x3f00 + round((math.tanh(1) - 0.5) * 256)
    offsets = {op: {pos: lane(rows[8][op], p) - nearest for p, pos in enumerate(LANES)}
               for op in OPS if op.endswith("tanh")}
    return dict(ok=not problems, rows=len(rows), sha256=sha256(raw).hexdigest(),
                error_count=len(problems), first_errors=problems[:10], controls=controls,
                tanh_one_nearest=f"{nearest:04x}", tanh_one_code_offsets=offsets,
                operations=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSON lines file or - for stdin")
    args = parser.parse_args()
    try:
        report = verify(sys.stdin.buffer.read() if args.input == "-" else Path(args.input).read_bytes())
    except (OSError, ValueError) as exc:
        report = dict(ok=False, error=str(exc))
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
