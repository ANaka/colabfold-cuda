"""KITE's fixed-destination control, issue #5 comment 8106593049. CPU permutations only."""
from collections import Counter
import csv
from itertools import islice, permutations
from pathlib import Path
import sys

EXPECTED = ((65535, 1), (65536, 1), (131072, 1), (131072, 2))
SLOTS = Counter(enumerate(EXPECTED))


def first_four(path):
    with path.open(encoding="ascii", newline="") as f:
        rows = list(islice(csv.DictReader(f, strict=True), 4))
    if [r["id"] for r in rows] != ["0", "1", "2", "3"]:
        raise ValueError(f"Expected control rows 0 through 3 in {path.name}")
    return rows


def inventory(events):
    # Name, geometry and decoded pair each counted separately.
    return tuple(Counter(column) for column in zip(*(row for _, row in events)))


def placed(events):
    # Keep multiplicity. Converting events to a dict could erase a repeated write.
    return Counter((slot, row[2]) for slot, row in events) == SLOTS


def replay(folder):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    launches = first_four(folder / "launches.csv")
    checks = first_four(folder / "checks.csv")
    rows = []
    for i, (launch, check) in enumerate(zip(launches, checks)):
        shape = tuple(int(launch[k]) for k in "gx gy gz bx by bz".split())
        pair = int(check["bare_n"]), int(check["bare_step"])
        assert pair == EXPECTED[i] == (int(check["profiled_n"]), int(check["profiled_step"]))
        assert shape == ((pair[0] + 255) // 256, 1, 1, 256, 1, 1)
        rows.append((launch["kernel"], shape, pair))

    fixed = list(enumerate(rows))
    baseline = inventory(fixed)
    assert len(baseline[0]) == 1 and len(baseline[1]) == 2 and len(baseline[2]) == 4
    ordered = Counter()
    for assignment in permutations(range(4)):
        correct = assignment == (0, 1, 2, 3)
        for order in permutations(range(4)):
            events = [(slot, rows[assignment[slot]]) for slot in order]
            assert inventory(events) == baseline
            assert placed(events) == correct
            sequence = tuple(row[2] for _, row in events)
            ordered[correct, sequence == EXPECTED] += 1
    assert ordered == {(True, True): 1, (True, False): 23, (False, True): 23, (False, False): 529}

    for i in range(4):
        assert not placed(fixed[:i] + fixed[i + 1:])  # Missing slot.
        assert not placed(fixed + [fixed[i]])         # Extra copy.
        for j in range(4):
            if j != i:
                redirected = fixed.copy()
                redirected[i] = (j, rows[i])
                assert inventory(redirected) == baseline and not placed(redirected)
    print("576 CPU permutations. All three group counts unchanged.")
    print("Payload sequence falsely accepts", ordered[False, True], "and falsely rejects", ordered[True, False])
    print("Slot check accepts all 24 correct orders, rejects 552 misrouted schedules and 20 malformed controls.")


if __name__ == "__main__":
    replay(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
