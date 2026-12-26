"""Check the published C297 records and reproduce the cold cross-build comparison."""
import hashlib
import json
import math
from pathlib import Path
import re

DATA = Path(__file__).with_name("records.json")
EXPECTED = "faf2e9e7f3bc796fc00f11b31d92c62e1866d4f3f76f61d8709527da40b5b498"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def evaluate(doc):
    setup, rows = doc["setup"], doc["runs"]
    check(doc["schema"] == 1 and [r["run"] for r in rows] == ["F1", "E1", "E2", "F2"], "trial order")
    check([setup[k] for k in ("parts", "jobs", "nvcc_threads", "split_compile")] == [4, 5, 1, 1],
          "worker or partition settings")
    check([setup[k] for k in ("prior_positive", "active", "registrations", "templates")]
          == [537, 472, 4043, 3753], "assignment inputs")
    times, proof, out = {}, {}, []
    for r in rows:
        key = r["run"]
        family = key.startswith("F")
        check(r["mode"] == ("--family-hints" if family else "--pin-hints"), "wrong hint policy")
        check(r["exit"] == 0 and r["launcher_checks"] == 23, "incomplete build")
        ns = r["elapsed_ns"]
        check(type(ns) is int and ns / 1e9 > r["driver_s"] > r["front_s"] > 0, "timer")
        check(r["samples"] > 0 and r["low_kib"] > 0, "monitor")
        check(r["main"] == ([560] if family else [472, 552]), "main assignments")
        parts = r["compiled_parts"]
        check(len(parts) == len(r["main"]) and all(sorted(p) == list(range(5)) for p in parts),
              "incomplete pass")
        entries = r["module_entries"]
        check(len(entries) == 6 and entries[0] == r["main"][-1] + 290 and sum(entries) == 5221,
              "function entries")
        check(r["unique_names"] == 4061 and r["instructions"] == 10911888, "instruction coverage")
        h = r["sha256"]
        check(len(h["modules"]) == 6, "module count")
        digests = [v for k, v in h.items() if k != "modules"] + h["modules"]
        check(all(re.fullmatch("[0-9a-f]{64}", d) for d in digests), "digest format")
        check(proof.setdefault(key[0], (h, entries)) == (h, entries), "repeat differed")
        times[key] = ns
        out.append(f"{key}  {ns/1e9:.3f} s   {len(parts)-1} retries   {sum(map(len, parts))} part builds"
                   f"   {r['low_kib']/2**20:.3f} GiB minimum sampled available")
    (f, nf), (e, ne) = proof["F"], proof["E"]
    for field in ("sorted_words", "sorted_resources"):
        check(f[field] == e[field], "function multisets differed")
    for field in ("ordered_words", "ordered_resources", "owners", "device_image"):
        check(f[field] != e[field], "expected distinct layouts")
    check([x-y for x, y in zip(nf, ne)] == [8, -3, -1, -3, -1, 0], "module size changes")
    check([x == y for x, y in zip(f["modules"], e["modules"])] == [False]*5 + [True],
          "unexpected module equality")
    out.append("Sorted instruction and resource digests agree. Five split module digests differ.")
    ratios = []
    for i, order in (("1", "F then E"), ("2", "E then F")):
        a, b = times["F" + i], times["E" + i]
        ratios.append(b/a)
        out.append(f"{order}   saved {(b-a)/1e9:.3f} s   {100*(1-a/b):.2f}% less time   E/F {b/a:.3f}×")
    for arm in "FE":
        x, y = times[arm+"1"], times[arm+"2"]
        out.append(f"{arm} repeat range {abs(x-y)/1e9:.3f} s   {200*abs(x-y)/(x+y):.2f}% of its mean")
    family = times["F1"] + times["F2"]
    exact = times["E1"] + times["E2"]
    out.append(f"Totals   F {family/1e9:.3f} s   E {exact/1e9:.3f} s   {(exact-family)/1e9:.3f} s saved")
    out.append(f"Reduction in total wall time {100*(1-family/exact):.2f}%")
    out.append(f"Geometric mean of paired E/F wall ratios {math.sqrt(ratios[0]*ratios[1]):.3f}×")
    return "\n".join(out)


if __name__ == "__main__":
    data = DATA.read_bytes()
    check(hashlib.sha256(data).hexdigest() == EXPECTED, "record file changed")
    print(evaluate(json.loads(data)))
