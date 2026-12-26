"""Check grouped B8 attention covers and count K/V + bias payload. Python 3.9+.

Source of the baseline job assignments (the 132-SM paths where available):
https://github.com/sokrypton/colabfold-cuda/blob/11f4dd28c4acd47340196c8af613dce50aeb6bca/af3/src/tok90.cuh
A specification is one CTA. AB:6-8 means samples A and B at queries 6, 7, 8.
"""
from collections import Counter, defaultdict
from itertools import chain, product

SAMPLES = "ABCDE"
HEADS = 16
# QT=13 decodes the eight cfg468 words at lines 8714-8721.
# QT=16 uses adjacent pairs. QT=19 adds a third tile to each pair.
# QT=22 uses six triples followed by two pairs.
BASE = {
    13: (
        "ABCDE:0 ABC:1", "DE:1 ABCDE:2 A:3", "BCDE:3 ABCD:4", "E:4 ABCDE:5 AB:6",
        "CDE:6 ABCDE:7", "ABCDE:8 ABC:9", "DE:9 ABCDE:10 A:11", "BCDE:11 ABCD:12",
    ),
    16: tuple(f"ABCDE:{q}-{q+1}" for q in range(0, 16, 2)),
    19: (
        "ABCDE:0-1 AB:16", "ABCDE:2-3 CD:16", "ABCDE:4-5 AB:17", "ABCDE:6-7 CD:17",
        "ABCDE:8-9 AB:18", "ABCDE:10-11 CD:18", "ABCDE:12-13 E:16", "ABCDE:14-15 E:17",
    ),
    22: tuple(f"ABCDE:{q}-{q+2}" for q in range(0, 18, 3)) + ("ABCDE:18-19", "ABCDE:20-21"),
}
PLAN = {
    13: (
        "ABC:0-1 AB:10", "ABC:2-3 AB:11", "ABC:4-5 AB:12", "CDE:6-7 DE:4",
        "CDE:8-9 DE:5", "CDE:10-11 CD:12", "DE:0-3", "AB:6-9",
    ),
    16: tuple(spec for q in range(0, 16, 4) for spec in (
        f"ABC:{q}-{q+1} AB:{q+2}-{q+3}", f"DE:{q}-{q+1} CDE:{q+2}-{q+3}",
    )),
    19: (
        "AB:0-5", "AB:6-10 C:9-10", "ABC:11-14", "ABC:15-18",
        "CDE:0-3", "DE:4-6 C:4-8", "DE:7-12", "DE:13-18",
    ),
    22: (
        "AB:0-6", "AB:7-13", "ABC:14-17", "ABC:18-21",
        "CDE:0-4", "CDE:5-9", "DE:10-14 C:10-13", "DE:15-21",
    ),
}
# One E job per head, grouped into four cross-head CTAs.
SPILL = {13: (12, 12), 16: (None, None), 19: (18, None), 22: (None, None)}


def expand(spec):
    jobs = []
    for part in spec.split():
        samples, bounds = part.split(":")
        ends = list(map(int, bounds.split("-")))
        assert 1 <= len(ends) <= 2 and ends[0] <= ends[-1]
        jobs.extend(product(samples, range(ends[0], ends[-1] + 1)))
    return jobs


def contiguous(values):
    return len(values) == max(values) - min(values) + 1


def check_consumers(qt, jobs):
    """Construct one possible assignment of jobs to consumer warpgroups."""
    samples = {s for s, _ in jobs}
    columns = defaultdict(list)
    for s, q in sorted(jobs):
        columns[q].append((s, q))
    assert len(samples) in (2, 3) and contiguous({ord(s) for s in samples})
    assert len(columns) <= {13: 4, 16: 4, 19: 6, 22: 7}[qt]
    if qt != 13:
        assert contiguous(columns)
    cols = [columns[q] for q in sorted(columns)]
    if qt == 13:
        # Three same-query doubles and two singles. Split the final pair
        # on a four-query CTA, keeping the first three pairs intact.
        pairs = [col[:2] for col in cols[:3]]
        singles = [j for col in cols[:3] for j in col[2:]] + sum(cols[3:], [])
        assert len(singles) == 2 and all(len(p) == 2 for p in pairs)
        units = pairs + [[j] for j in singles]
    elif qt in (16, 19):
        # Non-C pairs share a query. C's remaining jobs pair across queries.
        pairs = [[j for j in col if j[0] != "C"] for col in cols]
        pairs = [p for p in pairs if p]
        extra = sorted(j for j in jobs if j[0] == "C")
        assert all(len(p) == 2 for p in pairs)
        units = pairs + [extra[i:i+2] for i in range(0, len(extra), 2)]
        if qt == 16:
            assert len(pairs) == 4 and len(extra) == 2
    else:
        if len(cols) == 4:
            # Two triples, then three pairs spanning the last two columns.
            units = cols[:2] + list(zip(*cols[2:]))
        else:
            units = [col.copy() for col in cols[:5]]
            for w, job in enumerate(chain.from_iterable(cols[5:])):
                units[w].append(job)
    assert len(units) == (6 if qt == 19 else 5)
    assert all(1 <= len(w) <= (3 if qt == 22 else 2) for w in units)
    assert Counter(chain.from_iterable(units)) == Counter(jobs)


def grid(qt, plan):
    specs = (PLAN if plan else BASE)[qt]
    assert len(specs) == 8
    blocks = []
    for spec in specs:
        jobs = expand(spec)
        if plan:
            check_consumers(qt, jobs)
        for h in range(HEADS):
            blocks.append([(h, s, q) for s, q in jobs])
    spill = SPILL[qt][int(plan)]
    if spill is not None:
        for h in range(0, HEADS, 4):
            blocks.append([(i, "E", spill) for i in range(h, h + 4)])
    expected = Counter(product(range(HEADS), SAMPLES, range(qt)))
    assert Counter(chain.from_iterable(blocks)) == expected
    return blocks


def counts(blocks):
    """Sample and bias readers per head. Keep cross-head jobs distinct."""
    kv, peak = 0, 0
    bias = Counter()
    for block in blocks:
        samples = {(h, s) for h, s, _ in block}
        panels = {(h, q) for h, _, q in block}
        kv += len(samples)
        bias.update(q for h, q in panels)
        peak = max(peak, 4096 * (3 * len(samples) + len(panels)))
    assert kv % HEADS == 0 and all(v % HEADS == 0 for v in bias.values())
    return kv // HEADS, {q: v // HEADS for q, v in bias.items()}, peak


def payload(n, summary):
    kv, reads, _ = summary
    qt = (n + 63) // 64
    panels = sum(reads.values())
    expected = qt * 4096 * (3 * kv + panels)
    # Bias key pitch includes padding. Its query dimension and K/V clip at n.
    live = sum(min(64, n - 64*q) * r for q, r in reads.items())
    assert live == 64 * panels - (64*qt - n) * reads[qt-1]
    return expected, 192 * kv * n + live * 64 * qt


def main():
    if not __debug__:
        raise SystemExit("Run without -O so assertions are active.")
    print("n arm CTAs KV B last_readers peak_B_per_CTA_round expected_B_per_head in_map_B_per_head")
    for n in (800, 1000, 1200, 1400):
        qt = (n + 63) // 64
        stats = []
        for plan, arm in enumerate(("base", "plan")):
            blocks = grid(qt, plan)
            kv, reads, peak = summary = counts(blocks)
            stats.append(summary)
            print(n, arm, len(blocks), kv, sum(reads.values()), reads[qt-1], peak, *payload(n, summary))
        for size in range(64*qt - 63, 64*qt + 1):
            old, new = [payload(size, s) for s in stats]
            assert new[0] < old[0] and new[1] < old[1]
    print("PASS: all jobs exactly once, consumer capacities, 256 lengths. No GPU timings.")


if __name__ == "__main__":
    main()
