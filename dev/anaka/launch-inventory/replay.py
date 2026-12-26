"""Replay only the two sanitized tables with the Python standard library."""
from collections import Counter
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "launch_inventory_u32(unsigned int *, unsigned int, unsigned int)"
CASES = {"A": (65535, 1), "B": (65536, 1), "C": (131072, 1), "D": (131072, 2)}
GROUPS = ("ABCD", "ABBD", "AACD", "ABCC")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(filename, header):
    with (HERE / filename).open(encoding="ascii", newline="") as f:
        heading, *rows = csv.reader(f, strict=True)
    require(heading == header.split() and len(rows) == 16, filename)
    for i, row in enumerate(rows):
        require(len(row) == len(heading) and row[0] == str(i), f"{filename} ordinal {i}")
    return rows


def replay():
    launches = table("launches.csv", "id kernel gx gy gz bx by bz duration_ok dram_read_ok "
                     "dram_write_ok l2_ok instructions_ok hmma_ok")
    outputs = table("checks.csv", "id bare_n bare_step bare_checked bare_sum profiled_n "
                    "profiled_step profiled_checked profiled_sum")
    names, shapes, decoded = [], [], []
    for i, (launch, output) in enumerate(zip(launches, outputs)):
        require(launch[8:] == ["1"] * 6, f"incomplete metrics at {i}")
        require(output[1:5] == output[5:], f"bare and profiled results differ at {i}")
        n, step, checked, total = map(int, output[1:5])
        require(0 < n <= checked == 131072 and step in (1, 2), f"unexpected output at {i}")
        expected_sum = n*(n-1)//2 + n*step + (checked-n)*0xffffffff
        require(total == expected_sum, f"sum mismatch at {i}")
        names.append(launch[1])
        shapes.append(tuple(map(int, launch[2:8])))
        decoded.append((n, step))

    pairs = Counter(CASES.values())
    geometry = Counter({(256,1,1,256,1,1): 2, (512,1,1,256,1,1): 2})
    results = []
    for i, group in enumerate(GROUPS):
        part = slice(i*4, i*4+4)
        results.append((group, Counter(names[part]) == {NAME: 4},
                        Counter(shapes[part]) == geometry, Counter(decoded[part]) == pairs))
    require(decoded == [CASES[key] for key in "".join(GROUPS)], "unexpected injected sequence")
    for i, (shape, (n, _)) in enumerate(zip(shapes, decoded)):
        require(shape == ((n+255)//256, 1, 1, 256, 1, 1), f"geometry mismatch at {i}")
    require(all(name == NAME for name in names), "wrong kernel")
    return results


if __name__ == "__main__":
    rows = replay()
    print("group  name/count  geometry  decoded pairs")
    for group, *checks in rows:
        print(group, *(("pass" if value else "fail").rjust(10) for value in checks))
