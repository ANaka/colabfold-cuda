#!/usr/bin/env python3
"""Inspect kernel intervals from an nsys trace.

  nsys profile -o /tmp/p --force-overwrite true --trace=cuda --cuda-graph-trace=node <cmd>
  nsys export --type sqlite -o /tmp/p.sqlite --force-overwrite true /tmp/p.nsys-rep
  dev/opus/prof.py /tmp/p.sqlite [N]             # top N kernels of the estimated last fold
  dev/opus/prof.py /tmp/p.sqlite --seq tok90K 30 # start, end and newly covered time (+us)
  dev/opus/prof.py /tmp/p.sqlite --joint A B     # coverage of two exact short names
  dev/opus/prof.py /tmp/p.sqlite --window-ns START END  # use known trace timestamps instead

The last fold is estimated from the largest gap in recorded kernel coverage (latest
on ties, whole trace if none). An internal pause or unequal gaps can fool this heuristic.
Summed durations count overlap. --seq reports only time uncovered by earlier rows,
even those before the displayed sequence. --seq selects the middle match in the
trace or the specified window. Use one GPU and process. The reader checks
deviceId and globalPid when present, across the whole trace or the explicit
window before estimating gaps. Every selected kernel must have a name in
StringIds. All streams are pooled in start order (longest
first on ties). This excludes idle gaps and cannot establish a critical path
or predict the savings from removing a kernel.

--joint uses the same fold or window as the top table. Verify the reported
launch counts or pass --window-ns when comparing calls. Span runs from the
first clipped start to the last clipped end, including any gaps between them.
Each value counts a nanosecond at most once, even with simultaneous launches
of the same name. All shapes and template variants sharing a short name are pooled.
Overlap in a trace does not imply simultaneous residency on one SM.
"""
import argparse
import collections
import sqlite3
import sys
from pathlib import Path


def coverage(rows):
    # A shorter, nested kernel can end before an earlier one.
    end = rows[0][0]
    for i, r in enumerate(rows):
        start, stop = r[0], r[1]
        yield i, max(0, start - end), max(0, stop - max(start, end))
        end = max(end, stop)


def read_intervals(cursor, sources, estimate, *, top_window):
    # A new largest gap supersedes every earlier candidate. Validate even discarded rows.
    rows = []
    first = None
    if top_window:
        agg, cnt = collections.Counter(), collections.Counter()
    gap = 0
    missing = False
    deferred = None
    bad_source = len(sources)
    for row in cursor:
        start, stop = row[0], row[1]
        if first is None:
            first = row[6:]
            first_start = start
            end = stop if top_window else start
        if row[6:] != first:
            for i in range(bad_source):
                if row[6 + i] != first[i]:
                    bad_source = i
                    break
        missing = missing or row[2] is None
        if estimate:
            # Only discard intervals already known to have valid durations.
            # On malformed times, retain the suffix and finish decoding first.
            try:
                if stop < start:
                    estimate = False
                else:
                    distance = start - end
                    if distance > 0 and distance >= gap:
                        gap = distance
                        rows.clear()
                    if stop > end:
                        end = stop
            except TypeError as exc:
                deferred = exc
                estimate = False
        elif top_window:
            # No gap can discard a window prefix. Keep the suffix on malformed
            # times so decoding and source/name checks still take precedence.
            if not isinstance(start, (int, float)) or not isinstance(stop, (int, float)) or stop < start:
                top_window = False
            else:
                nm = row[2]
                agg[nm] += stop - start
                cnt[nm] += 1
                if stop > end:
                    end = stop
                continue
        rows.append(row)
    if first is None:
        sys.exit("no kernel intervals found")
    # A different source can bridge a gap, even if the last group has only one.
    for i, key in enumerate(sources):
        if first[i] is None or i == bad_source:
            sys.exit(f"expected one non-null {key} in selected kernel intervals")
    if missing:
        sys.exit("kernel shortName missing from StringIds in selected intervals")
    if not estimate and any(r[1] < r[0] for r in rows):
        sys.exit("kernel end precedes start")
    if deferred is not None:
        raise deferred
    return rows, gap, (first_start, end, agg, cnt) if top_window else None


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("trace", type=Path)
parser.add_argument("top", type=int, nargs="?", default=30)
view = parser.add_mutually_exclusive_group()
view.add_argument("--seq", nargs="+", metavar="NAME", help="show a sequence around NAME (optional count after NAME)")
view.add_argument("--joint", nargs=2, metavar=("A", "B"), help="report overlap and union of A and B in ns")
parser.add_argument("--window-ns", type=int, nargs=2, metavar=("START", "END"),
                    help="clip intervals to [START, END) in trace nanoseconds and skip gap selection")
args = parser.parse_args()
if args.top < 1:
    parser.error("expected a positive kernel count")
query = " from CUPTI_ACTIVITY_KIND_KERNEL k left join StringIds s on k.shortName=s.id "
limits = ()
times = "k.start, k.end"
if args.window_ns:
    lo, hi = args.window_ns
    if not 0 <= lo < hi < 2**63:
        parser.error("expected 0 <= START < END in trace nanoseconds")
    times = "max(k.start, ?), min(k.end, ?)"
    query += "where k.end > ? and k.start < ? "
    limits = (lo, hi, lo, hi)
db = sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)
columns = {r[1].lower() for r in db.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
sources = [key for key in ("deviceId", "globalPid") if key.lower() in columns]
ids = "".join(",k." + key for key in sources)
cursor = db.execute("select " + times + ", s.value,k.gridX,k.gridY,k.gridZ" + ids + query +
                    "order by 1, 2 desc,k.shortName,k.gridX,k.gridY,k.gridZ", limits)
try:
    rows, gap, totals = read_intervals(cursor, sources, not args.seq and not args.window_ns,
                                      top_window=bool(args.window_ns) and not (args.seq or args.joint))
finally:
    db.close()
if args.seq:
    if len(args.seq) > 2 or (len(args.seq) == 2 and (not args.seq[1].isdecimal() or int(args.seq[1]) < 1)):
        parser.error("expected --seq NAME [COUNT]")
    name, n = args.seq[0], int(args.seq[1]) if len(args.seq) == 2 else 30
    idx = [i for i, r in enumerate(rows) if r[2] == name]
    if not idx:
        sys.exit("no kernel named " + name)
    i = idx[len(idx) // 2]
    first = max(0, i - 2)
    t0 = rows[first][0]
    for j, _, added in coverage(rows):
        if j < first:
            continue
        if j >= i + n:
            break
        r = rows[j]
        print("%9.1f %9.1f +%6.1f  %-34s %s" % (
            (r[0] - t0) / 1e3, (r[1] - t0) / 1e3, added / 1e3, r[2], r[3:6]))
    sys.exit()
fold = rows
if args.window_ns:
    label, reason = "window", "clipped to %d..%d ns" % (lo, hi)
else:
    label, reason = "last fold", "estimated after largest gap" if gap else "no gap, whole trace"
if totals is None:
    agg = collections.Counter(); cnt = collections.Counter()
    # Sum and rank in integer ns so reversing equal work cannot change rounding or ties.
    for row in fold:
        nm = row[2]
        agg[nm] += row[1] - row[0]
        cnt[nm] += 1
    start, end = fold[0][0], max(r[1] for r in fold)
else:
    start, end, agg, cnt = totals
if args.joint:
    a, b = args.joint
    if a == b:
        parser.error("expected two distinct kernel names")
    for name in (a, b):
        if name not in cnt:
            sys.exit("no kernel named " + name + " in " + label)
    reason += f", kernel range [{start}, {end}) ns, A={a!r} x {cnt[a]}, B={b!r} x {cnt[b]}"

print("%s: span %.1f ms, kernel sum %.1f ms (%s)" % (label, (end - start) / 1e6, sum(agg.values()) / 1e6, reason))
if args.joint:
    def integer_coverage():
        groups = {a: (0, 2), b: (1, 2)}
        totals, ends = [0] * 3, [None] * 3
        for row in fold:
            slots = groups.get(row[2])
            if slots is None:
                continue
            lo, hi = row[0], row[1]
            for i in slots:
                edge = ends[i]
                if edge is None or hi > edge:
                    totals[i] += hi - (edge if edge is not None and edge > lo else lo)
                    ends[i] = hi
        return totals

    # A REAL endpoint puts a float in its name's aggregate. Retain sum()
    # in that case to preserve Python's floating-point summation behavior.
    if isinstance(agg[a], int) and isinstance(agg[b], int):
        left, right, both = integer_coverage()
    else:
        def covered(*names):
            selected = [r for r in fold if r[2] in names]
            return sum(added for _, _, added in coverage(selected))

        left, right, both = covered(a), covered(b), covered(a, b)
    print(f"joint ns: A={left} B={right} overlap={left + right - both} union={both}")
    sys.exit()
for nm, v in agg.most_common(args.top):
    print("%8.1f ms %7d  %8.2f us  %s" % (v / 1e6, cnt[nm], v / (1000 * cnt[nm]), nm))
