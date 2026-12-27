"""Replay recorded compiler IR digest timings. Python 3 standard library only."""
from hashlib import sha256
import json
from pathlib import Path
import sys


FILE_SHA = "a4f8318c8dc75f0383bf25cd5135ef421d0efd040123bced7a91bb2fedf6d4eb"
DRIVER = {
    "A": "01dd3e0c5e2e28b65c0e43a3e43dfef3a3ce1ed2ddd4209920a2ba6d3a5c4fb5",
    "B": "b7da1d6b55d59faea81e5fa5f4eaa5c558bbf8b28a2f1e051091660b1f9b91b4",
}
RAW = "6875d2a2e82409747836c0cdf933ca1621cf91f94c788fe0ad94d200509c0c0d"
NORMALIZED = "024056d08304c280ab01e84be485ab8e2c4b508402a0384feaac003681aa206b"
ORDER = "AB" + "ABBABAAB"
COLUMNS = ("ordinal arm warmup start_ns end_ns wall_ns initial_ru_kib initial_hwm_kib "
           "ru_maxrss_kib vmhwm_kib driver_sha256 normalized_sha256").split()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def check(trial, isolated):
    require((trial["bytes"], trial["lf_count"], trial["records"]) ==
            (771010560, 12887969, 12887970), "unexpected file size or record counts")
    require(trial["raw_sha256"] == [RAW] * 3 and trial["reference_sha256"] == NORMALIZED,
            "input or reference digest mismatch")
    rows = trial["rows"]
    require(len(rows) == len(ORDER), "expected ten reads")
    prev = 0
    for i, (row, arm) in enumerate(zip(rows, ORDER)):
        require(len(row) == len(COLUMNS), "wrong row width")
        index, tag, warm, start, end, wall, ru0, hwm0, rss, hwm, driver, digest = row
        require(all(type(v) is int for v in (index, start, end, wall, rss)), "invalid counters")
        require(index == i and tag == arm and warm is (i < 2), "wrong order or warmups")
        require(driver == DRIVER[arm] and digest == NORMALIZED, "driver or output digest mismatch")
        require((i or start == 0) and prev <= start < end and end - start == wall, "timing mismatch")
        prev = end
        require(rss > 0, "missing peak")
        if isolated:
            require(all(type(v) is int for v in (ru0, hwm0, hwm)) and
                    0 < min(ru0, hwm0) <= max(ru0, hwm0) < min(128 * 1024, rss) and rss == hwm,
                    "initial footprint or post-read peak mismatch")
        else:
            require(ru0 is hwm0 is hwm is None, "unexpected memory fields")
    if not isolated:
        require({r[8] for r in rows if r[1] == "B"} == {2137792}, "unexpected inline RSS")
    return rows[2:]


def score(label, rows):
    times = [[r[5] for r in rows if r[1] == arm] for arm in "AB"]
    limit = max(max(t) - min(t) for t in times)
    print(f"{label}  largest within-arm range {limit / 1e9:.6f} s")
    gains = []
    passed = True
    for i in range(0, 8, 2):
        pair = rows[i:i+2]
        a, b = sorted(pair, key=lambda r: r[1])
        delta = a[5] - b[5]
        gains.append(100 * delta / a[5])
        ok = 100 * delta >= a[5] and delta > limit
        memory = "RSS excluded"
        if label == "isolated":
            ok = ok and b[8] < a[8]
            memory = f"peak A/B {a[8]}/{b[8]} KiB"
        passed = passed and ok
        order = "".join(r[1] for r in pair)
        print(f"  {order}  A {a[5]/1e9:.6f} s  B {b[5]/1e9:.6f} s  {gains[-1]:.4f}% saved  {memory}")
    print(f"{label}  {min(gains):.2f}–{max(gains):.2f}% saved")
    return passed


def main():
    try:
        data = Path(__file__).with_name("evidence.json").read_bytes().replace(b"\r\n", b"\n")
        require(sha256(data).hexdigest() == FILE_SHA, "unexpected evidence checksum")
        record = json.loads(data)
        require(record["columns"] == COLUMNS, "wrong schema")
        trials = {k: check(record[k], k == "isolated") for k in ("inline", "isolated")}
        passed = all([score(k, rows) for k, rows in trials.items()])
    except OSError:
        print("FAIL  Cannot read evidence.json", file=sys.stderr)
        return 2
    except (ValueError, TypeError, KeyError) as exc:
        print("FAIL  Invalid evidence", exc, file=sys.stderr)
        return 2
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
