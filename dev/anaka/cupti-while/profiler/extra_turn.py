"""Replay the extra-turn attribution test on CPU with Python 3."""

from collections import Counter
from pathlib import Path
from hashlib import sha256

from exhibit import reference
import read


def known(r):
    return (
        {"H1": 2068, "L1": 35156},
        {"H2": 2068, "L2": 35156},
        {"H2": 2147, "H3": 209, "L2": 88, "L3": 34780},
        {"H1": 2147, "H4": 209, "L1": 88, "L4": 34780},
        {"H2": 8836, "H3": 282, "L2": 2068, "L3": 26038},
        {"H1": 8836, "H4": 282, "L1": 2068, "L4": 26038},
    )[r - 1]


def predict(r):
    return (
        {"H1": 188},
        {"H2": 188},
        {"H2": 161, "H3": 19, "L2": 8},
        {"H1": 161, "H4": 19, "L1": 8},
        {"L2": 188},
        {"L1": 188},
    )[r - 1]


def infer(a, b):
    keys = sorted(a.keys() | b.keys())
    h = {k: b.get(k, 0) - a.get(k, 0) for k in keys}
    x = {k: a.get(k, 0) - 11 * h[k] for k in keys}
    feasible = (
        sum(h.values()) == 188
        and min(h.values()) >= 0
        and sum(x.values()) == 748 * 47
        and all(v >= 0 and not v % 47 for v in x.values())
    )
    return {k: v for k, v in h.items() if v}, (
        {k: v // 47 for k, v in x.items() if v} if feasible else None
    )


def evaluate(rows):
    assert len(rows) == 16 and all(row["process"] == i for i, row in enumerate(rows))
    assert [row["turns"] for row in rows if row["case"] == "primary"] == [
        11,
        12,
        12,
        11,
        12,
        11,
        11,
        12,
    ]
    assert Counter(row["case"] for row in rows) == {
        "primary": 8,
        "linear": 4,
        "retain": 4,
    }
    result = []
    for i in range(0, 16, 2):
        a, b = sorted(rows[i : i + 2], key=lambda p: p["turns"])
        key = a["case"]
        assert key == b["case"] and [a["turns"], b["turns"]] == [11, 12]
        for t in (a, b):
            assert t["status"] in ("match", "mismatch") and not t["diagnostics"]
            assert len(t["windows"]) == 6
        for r, (wa, wb) in enumerate(zip(a["windows"], b["windows"]), 1):
            h, l, f = "H" + str(r), "L" + str(r), "F" + str(r)
            pa, pb = wa["reported"].copy(), wb["reported"].copy()
            assert wa["same_total"] and wb["same_total"]
            assert pa.pop(f) == pb.pop(f) == 932
            assert sum(pa.values()) == 37224 and sum(pb.values()) == 37412
            base = known(r) if key == "primary" else {h: 2068, l: 35156}
            pred = predict(r) if key == "primary" else {h: 188}
            delta, other = infer(pa, pb)
            result.append(
                dict(
                    case=key,
                    a=a["process"],
                    b=b["process"],
                    window=r,
                    baseline=pa == base,
                    predicted=pred,
                    observed=delta,
                    prediction_passed=delta == pred,
                    compatible=other is not None,
                    implied_L=other,
                )
            )
    return result


def replay():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    trace = {n: reference(932, n) for n in (11, 12)}
    prefix, *parts = (
        Path(__file__).with_name("extra-turn.txt").read_bytes().split(b"=== ")
    )
    assert not prefix and len(parts) == 16
    rows = []
    for section in parts:
        header, stdout = section.split(b"\n", 1)
        index, mode, nt, outsha, devsha, errsha = header.decode("ascii").split()
        turns = int(nt)
        assert int(index) == len(rows) and mode in ("primary", "retain", "linear")
        data = {"stdout": stdout, "device.tsv": trace[turns], "stderr": b""}
        assert [sha256(v).hexdigest() for v in data.values()] == [
            outsha,
            devsha,
            errsha,
        ]
        row = dict(case=mode, process=int(index), turns=turns)
        read.parse(mode, data, row, turns)
        rows.append(row)
    results = evaluate(rows)
    for pair in results:
        print(
            pair["case"],
            pair["a"],
            pair["b"],
            "window",
            pair["window"],
            "delta",
            pair["observed"],
            "implied L",
            pair["implied_L"],
        )
    assert all(
        p["baseline"] and p["prediction_passed"] and p["compatible"] for p in results
    )
    print("All", len(results), "paired window predictions reproduced")


if __name__ == "__main__":
    replay()
