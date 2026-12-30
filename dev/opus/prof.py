#!/usr/bin/env python3
"""Inspect kernel intervals from an nsys trace.

  nsys profile -o /tmp/p --force-overwrite true --trace=cuda --cuda-graph-trace=node <cmd>
  nsys export --type sqlite -o /tmp/p.sqlite --force-overwrite true /tmp/p.nsys-rep
  dev/opus/prof.py /tmp/p.sqlite [N]             # top N kernels of the estimated last fold
  dev/opus/prof.py /tmp/p.sqlite --seq tok90K 30 # start, end and newly covered time (+us)
  dev/opus/prof.py /tmp/p.sqlite --diagnose-names # show distinct full names under a summary row
  dev/opus/prof.py /tmp/p.sqlite --joint A B     # coverage of two exact short names
  dev/opus/prof.py /tmp/p.sqlite --last-from targetFeatK  # start at the last feature launch
  dev/opus/prof.py /tmp/p.sqlite --window-ns START END  # use known trace timestamps instead
  dev/opus/prof.py /tmp/p.sqlite --check-order   # audit the raw launch order before reading --seq

The last fold is estimated from the largest gap in recorded kernel coverage (latest
on ties, whole trace if none). Zero-duration launches count in the selected rows
but cover no time and cannot bound a gap. An internal pause or unequal gaps can fool this heuristic.
Summed durations count overlap. --seq reports only time uncovered by earlier rows,
even those before the displayed sequence. --seq selects the middle match in the
trace or the specified window. Use one GPU and process. The reader checks
deviceId and globalPid when present, across the whole trace or the explicit
window before estimating gaps. Every selected kernel must have a name in
StringIds. All streams are pooled in start order (longest
first on ties). This excludes idle gaps and cannot establish a critical path
or predict the savings from removing a kernel.

--last-from replaces gap selection in all three views. Choose an exact short
name that runs once at the start of each prediction. Keep every launch starting
at or after the final marker, including ties. Earlier launches that overlap the
marker are excluded. Use --window-ns to clip those launches to a time range.
Source and name checks still apply to the whole trace with --last-from.

--joint uses the same fold or window as the top table. Verify the reported
launch counts or pass --window-ns when comparing calls. Span runs from the
first clipped start to the last clipped end, including any gaps between them.
Each value counts a nanosecond at most once, even with simultaneous launches
of the same name. All shapes and template variants sharing a short name are pooled.
Overlap in a trace does not imply simultaneous residency on one SM.

--check-order scans the whole export by process (when available), device,
context and stream. It reports runs of at least 13 launches with increasing
start times where both nonzero graphNodeId and gridId decrease by one per
launch. WARP observed this pattern alongside apparently reversed sequences
in conditional CUDA graphs. Treat it as a warning about interpreting --seq.
It neither identifies the cause nor changes the recorded order or timings.
"""
import argparse
import collections
import itertools
import sqlite3
import sys
from math import isfinite
from pathlib import Path


def check_order(db, columns):
    keys = ["deviceId", "contextId", "streamId"]
    if "globalpid" in columns:
        keys.insert(0, "globalPid")
    fields = keys + ["start", "end", "graphNodeId", "gridId"]
    missing = [name for name in fields if name.lower() not in columns]
    if missing:
        sys.exit("cannot check launch order, missing " + ", ".join(missing))
    sql = ("select " + ", ".join(fields) + " from CUPTI_ACTIVITY_KIND_KERNEL "
           "order by " + ", ".join(keys + ["start", "end"]))
    runs = flagged = 0
    streams = itertools.groupby(db.execute(sql), key=lambda row: row[:-4])
    stream_count = 0
    for stream_count, (stream, rows) in enumerate(streams, 1):
        label = " ".join(f"{key}={value}" for key, value in zip(keys, stream))
        for lo, hi, length in descending_runs(rows):
            runs += 1
            flagged += length
            print(f"warning: descending graphNodeId and gridId, {label}, [{lo}, {hi}) ns, {length} launches")
    if not stream_count:
        sys.exit("no kernel intervals found")
    print(f"order check: {runs} {'run' if runs == 1 else 'runs'}, {flagged} flagged launches")


def descending_runs(rows):
    # Keep broken chains in the scan. Filtering out zero or missing IDs
    # in SQL could connect unrelated launches across a non-graph kernel.
    count = 0
    integers = itertools.repeat(int)
    for row in rows:
        start, end, node, grid = row[-4:]
        valid = node != 0 and grid != 0 and all(map(isinstance, row, integers)) and end >= start
        if count and valid and start > prev and node == prev_node - 1 and grid == prev_grid - 1:
            count += 1
            hi = max(hi, end)
        else:
            if count >= 13:
                yield lo, hi, count
            count = int(valid)
            lo, hi = start, end
        prev, prev_node, prev_grid = start, node, grid
    if count >= 13:
        yield lo, hi, count


def coverage(rows, first, prefix_end=None):
    # Prefix launches can cover the displayed rows. Only their furthest
    # end matters, even when the immediately preceding launch was shorter.
    end = rows[0][0] if prefix_end is None else prefix_end
    for i, r in enumerate(rows):
        start, stop = r[0], r[1]
        # Keep the original arithmetic on malformed SQLite values so
        # skipping a prefix cannot suppress a timestamp error.
        if i >= first or not isinstance(start, (int, float)):
            yield i, max(0, start - end), max(0, stop - max(start, end))
        if stop > end:
            end = stop


class SequenceWindow:
    """Select two context rows and the requested sequence around the middle match."""

    def __init__(self, name, count, matches, cutoff=None):
        self.name = name
        self.cutoff = cutoff
        self.skip = matches // 2
        self.count = count
        self.context = collections.deque()
        self.prefix_end = self.index = None

    def keep(self, row, rows):
        if self.index is None:
            if row[2] == self.name:
                self.skip -= 1
            if self.skip >= 0:
                if len(self.context) == 2:
                    end = self.context.popleft()[1]
                    if self.prefix_end is None or end > self.prefix_end:
                        self.prefix_end = end
                self.context.append(row)
                return False
            self.index = len(self.context)
            rows.extend(r[:6] for r in self.context)
        return len(rows) < self.index + self.count


class JointCoverage:
    """Track the two names and their union in start order."""

    def __init__(self, a, b):
        self.groups = {a: (0, 2), b: (1, 2)}
        self.clear()

    def clear(self):
        self.ends = [None] * 3
        self.prefix = [0] * 3
        self.tail = [[], [], []]

    def add(self, row):
        slots = self.groups.get(row[2])
        if slots is None:
            return
        start, stop = row[0], row[1]
        for i in slots:
            end = self.ends[i]
            if end is None:
                end = self.ends[i] = start
            added = 0
            if stop > end:
                self.ends[i] = stop
                added = stop - (end if end > start else start)
            # Integer prefixes sum exactly. After the first REAL contribution,
            # preserve the original sum() order, including integer zero terms.
            if self.tail[i] or (added > 0 and isinstance(added, float)):
                self.tail[i].append(max(0, added))
            elif added > 0:
                self.prefix[i] += added

    def totals(self):
        return [sum(tail, prefix) for tail, prefix in zip(self.tail, self.prefix)]


FULL_NAME_COLUMNS = ("demangledName", "mangledName", "fullName")


def full_name_select(table_info):
    types = {row[1].lower(): row[2].upper() for row in table_info}
    columns = [name for name in FULL_NAME_COLUMNS if name.lower() in types]
    fields = []
    for name in columns:
        column = f"k.{name}"
        # A scalar lookup cannot multiply the short-name rows, even if an
        # optional reference is dangling or its StringIds key is ambiguous.
        lookup = ("select case when count(*) = 1 and typeof(min(value)) = 'text' "
                  "then cast(min(value) as blob)")
        where = f"id = {column}"
        if any(part in types[name.lower()] for part in ("CHAR", "CLOB", "TEXT")):
            lookup += f" when count(*) = 0 and typeof({column}) = 'text' then cast({column} as blob)"
            where += f" and typeof(id) = typeof({column})"
        fields.append(f", ({lookup} end from StringIds where {where})")
    return columns, "".join(fields)


class NameDiagnostic:
    """Track opaque full names within the same rows as the short-name summary."""

    def __init__(self, columns, encoding):
        self.columns = columns
        self.encoding = encoding
        self.groups = {}

    def clear(self):
        self.groups.clear()

    def add(self, row):
        short = row[2]
        grid = row[3:6]
        if short not in self.groups:
            self.groups[short] = (grid, [{} for _ in self.columns])
        first_grid, totals = self.groups[short]
        if first_grid is not None and grid != first_grid:
            self.groups[short] = (None, totals)
        for group, name in zip(totals, row[-len(self.columns):]):
            # SQLite casts text to bytes in the database's encoding.
            # Keep undecodable names and Nsight's unknown sentinel as missing.
            try:
                name = name.decode(self.encoding) if name else None
            except UnicodeDecodeError:
                name = None
            if name and (name == "[Unknown]" or not name.strip()):
                name = None
            duration, count = group.get(name, (0, 0))
            group[name] = duration + (row[1] - row[0]), count + 1

    def report(self, shown, counts):
        print(f"name diagnostic ({', '.join(self.columns)})")
        for short, _ in shown:
            if counts[short] < 2:
                continue
            grid, totals = self.groups[short]
            # Prefer a column that shows distinct names, then favor complete
            # metadata over incomplete metadata. Never compare across columns.
            def evidence(group):
                known = len(group) - (None in group)
                return known >= 2, None not in group, known

            index = max(range(len(totals)), key=lambda i: evidence(totals[i]))
            group = totals[index]
            missing = group.get(None, (0, 0))[1]
            known = len(group) - (None in group)
            if known < 2 and not missing:
                continue
            status = "ambiguous" if known >= 2 else "unresolved"
            grid_note = "multiple grids" if grid is None else f"same grid {grid}"
            print(f"  {status}: {short} ({counts[short]} launches, {self.columns[index]}, "
                  f"{grid_note}, {missing} missing)")
            ordered = sorted(group.items(), key=lambda item: (-item[1][0], -item[1][1], item[0] or ""))
            for name, (duration, count) in ordered:
                print("%12.1f ms %7d  %8.2f us  %s" %
                      (duration / 1e6, count, duration / (1000 * count), name or "<missing>"))


def read_intervals(cursor, sources, select_fold, *, top_window, last_from=None, joint=None, sequence=None,
                   names=None):
    # Each new marker or largest gap replaces the candidate. Validate even discarded rows.
    rows = []
    short_names = {}
    first = None
    source_end = 6 + len(sources)
    automatic = select_fold and last_from is None
    if top_window:
        agg, cnt = collections.Counter(), {}
    pending = covered_end = bad_point = None

    def add(r):
        nonlocal end
        nm = r[2]
        agg[nm] = agg.get(nm, 0) + (r[1] - r[0])
        cnt[nm] = cnt.get(nm, 0) + 1
        if joint:
            joint.add(r)
        if names:
            names.add(r)
        if r[1] > end:
            end = r[1]

    bad_time = False
    gap = 0
    markers = 0
    missing = False
    deferred = None
    bad_source = len(sources)
    numeric = (int, float)
    for row in cursor:
        start, stop = row[0], row[1]
        if first is None:
            first = row[6:source_end]
            first_start = start
            end = stop if top_window else None
        if row[6:source_end] != first:
            for i in range(bad_source):
                if row[6 + i] != first[i]:
                    bad_source = i
                    break
        missing = missing or row[2] is None
        if (bad_time or start is None or stop is None
                or type(start) is float and not isfinite(start)
                or type(stop) is float and not isfinite(stop)):
            bad_time = True
            continue  # Finish checking sources and names before reporting bad times.
        if sequence is not None:
            # On malformed timestamps, replay the original validation and
            # arithmetic in order, including errors outside the display.
            if not isinstance(start, numeric) or not isinstance(stop, numeric) or stop < start:
                return None
            if last_from is not None:
                if row[2] == last_from:
                    markers += 1
                if sequence.cutoff is None or start < sequence.cutoff:
                    continue
            if not sequence.keep(row, rows):
                continue
        elif select_fold:
            # Only discard intervals already known to have valid durations.
            # On malformed times, retain the suffix and finish decoding first.
            try:
                if stop < start:
                    select_fold = False
                    top_window = False
                elif last_from is not None:
                    # A marker may sort behind longer launches at the same
                    # timestamp. Commit a start group only once it is complete.
                    if top_window and rows and rows[0][0] != start:
                        if markers:
                            for tied in rows:
                                add(tied)
                        rows.clear()
                    if row[2] == last_from:
                        markers += 1
                        if top_window:
                            first_start, end = (rows[0] if rows else row)[:2]
                            agg.clear()
                            cnt.clear()
                            if names:
                                names.clear()
                            if joint:
                                joint.clear()
                        elif rows and rows[0][0] != start:
                            keep = len(rows)
                            while keep and rows[keep - 1][0] == start:
                                keep -= 1
                            del rows[:keep]
                elif stop > start:
                    # Only covered intervals bound an idle gap. Still validate
                    # and retain zero-duration launches in the selected suffix.
                    if covered_end is None:
                        covered_end = start
                    distance = start - covered_end
                    if distance > 0 and distance >= gap:
                        gap = distance
                        pending = None
                        # Empty launches can extend the span, but only
                        # covered_end participates in the gap decision.
                        first_start, end = start, stop
                        if cnt:
                            agg.clear()
                            cnt.clear()
                            if names:
                                names.clear()
                            if joint:
                                joint.clear()
                    if stop > covered_end:
                        covered_end = stop
                elif not joint and not isinstance(start, numeric):
                    # Equal text/blob endpoints pass the gap checks, but cannot
                    # be subtracted. As before, validate later gaps first.
                    bad_point = bad_point or row
                    continue
                if automatic and select_fold:
                    # Delay one row so successive gaps can replace a singleton
                    # without filling and clearing the counters.
                    if pending is not None:
                        add(pending)
                    pending = row
                    continue
            except TypeError as exc:
                deferred = exc
                select_fold = False
                top_window = False
        elif top_window:
            # No gap can discard a window prefix. Keep the suffix on malformed
            # times so decoding and source/name checks still take precedence.
            if not isinstance(start, numeric) or not isinstance(stop, numeric) or stop < start:
                top_window = False
            else:
                add(row)
                continue
        # Source IDs are checked above. Retain just the six display fields
        # and share repeated kernel names without indexing an unbounded trace.
        nm = row[2]
        if isinstance(nm, str):
            if len(short_names) < 1024:
                nm = short_names.setdefault(nm, nm)
            else:
                nm = short_names.get(nm, nm)
        if names:
            rows.append((start, stop, nm, row[3], row[4], row[5], *row[source_end:]))
        else:
            rows.append((start, stop, nm, row[3], row[4], row[5]))
    if first is None:
        sys.exit("no kernel intervals found")
    # A different source can bridge a gap, even if the last group has only one.
    for i, key in enumerate(sources):
        if first[i] is None or i == bad_source:
            sys.exit(f"expected one non-null {key} in selected kernel intervals")
    if missing:
        sys.exit("kernel shortName missing from StringIds in selected intervals")
    if bad_time:
        sys.exit("expected finite numeric kernel timestamps")
    if not select_fold and any(r[1] < r[0] for r in rows):
        sys.exit("kernel end precedes start")
    if deferred is not None:
        raise deferred
    if last_from is not None and not markers:
        sys.exit("no kernel named " + last_from)
    if automatic:
        add(bad_point or pending)
    if top_window and last_from is not None:
        for tied in rows:
            add(tied)
        rows.clear()
    return rows, gap, markers, (first_start, end, agg, cnt) if top_window else None


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("trace", type=Path)
parser.add_argument("top", type=int, nargs="?", default=30)
view = parser.add_mutually_exclusive_group()
view.add_argument("--check-order", action="store_true", help="warn about descending graph and grid IDs in the full trace")
view.add_argument("--seq", nargs="+", metavar="NAME", help="show a sequence around NAME (optional count after NAME)")
view.add_argument("--joint", nargs=2, metavar=("A", "B"), help="report overlap and union of A and B in ns")
selection = parser.add_mutually_exclusive_group()
selection.add_argument("--window-ns", type=int, nargs=2, metavar=("START", "END"),
                       help="clip intervals to [START, END) in trace nanoseconds and skip gap selection")
selection.add_argument("--last-from", metavar="NAME", help="start at the final launch of this exact short name")
parser.add_argument("--diagnose-names", action="store_true",
                    help="show full-name attribution for the short-name summary")
args = parser.parse_args()
if args.diagnose_names and (args.seq or args.joint or args.check_order):
    parser.error("--diagnose-names only applies to the summary table")
if args.check_order and (args.window_ns or args.last_from):
    parser.error("--check-order uses the whole trace")
if args.top < 1:
    parser.error("expected a positive kernel count")
query = " from CUPTI_ACTIVITY_KIND_KERNEL k left join StringIds s on k.shortName=s.id "
limits = ()
times = "k.start, k.end"
if args.window_ns:
    lo, hi = args.window_ns
    if not 0 <= lo < hi < 2**63:
        parser.error("expected 0 <= START < END in trace nanoseconds")
    # SQLite min('unknown', hi) returns hi. Check storage values before
    # clipping. Unary + drops column affinity so text cannot pass as numeric.
    limit = sys.float_info.max
    # On boundary ties preserve max's left operand and min's right one.
    # The overlap predicate already excludes numeric end values below zero.
    times = (f"case when +k.start between ? and {limit} then k.start "
             f"when +k.start between {-limit} and ? then ? end, "
             f"case when +k.end < ? then k.end when +k.end <= {limit} then ? end")
    query += "where k.end > ? and k.start < ? "
    limits = (lo, lo, lo, hi, hi, lo, hi)
db = sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)
table_info = list(db.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)"))
columns = {r[1].lower() for r in table_info}
sources = [key for key in ("deviceId", "globalPid") if key.lower() in columns]
ids = "".join(",k." + key for key in sources)
names = None
if args.diagnose_names:
    name_columns, fields = full_name_select(table_info)
    if name_columns:
        encoding, = db.execute("pragma encoding").fetchone()
        names = NameDiagnostic(name_columns, encoding)
        ids += fields
sql = ("select " + times + ", s.value,k.gridX,k.gridY,k.gridZ" + ids + query +
       "order by 1, 2 desc,k.shortName,k.gridX,k.gridY,k.gridZ")
joint = JointCoverage(*args.joint) if args.joint else None
top_window = not args.seq
sequence = None
n = count_error = None
if args.seq:
    if len(args.seq) == 1:
        n = 30
    elif len(args.seq) == 2 and args.seq[1].isdecimal():
        try:
            n = int(args.seq[1])
        except ValueError as exc:
            count_error = exc  # Validate the trace before reporting an invalid count.
try:
    if args.check_order:
        check_order(db, columns)
        sys.exit()
    if n:
        # Count and display from one snapshot, including ties at the last marker.
        db.execute("begin")
        where = "and " if args.window_ns else "where "
        # Unary + drops column affinity. Match Python's case-sensitive
        # text comparison even for numeric names or NOCASE schemas.
        count_sql = "select count(*)" + query + where + "+s.value collate binary = ?"
        params = (*limits[-2:], args.seq[0])
        cutoff = None
        try:
            if args.last_from is not None:
                # Leave malformed timestamps for the validated scan below.
                marker_sql = ("select max(+k.start) from CUPTI_ACTIVITY_KIND_KERNEL k "
                              "where k.shortName in (select s.id from StringIds s "
                              "where +s.value collate binary = ?) "
                              "and typeof(k.start) in ('integer', 'real')")
                cutoff, = db.execute(marker_sql, (args.last_from,)).fetchone()
                count_sql += " and +k.start >= ?"
                params += (cutoff,)
            matches, = db.execute(count_sql, params).fetchone()
        except UnicodeEncodeError:
            matches = 0  # An undecodable argv byte cannot match a decoded SQLite name.
        sequence = SequenceWindow(args.seq[0], n, matches, cutoff)
    select_fold = args.last_from is not None or not (args.seq or args.window_ns)
    result = read_intervals(db.execute(sql, limits), sources, select_fold, last_from=args.last_from,
                            top_window=top_window, joint=joint, sequence=sequence, names=names)
    if result is None:
        sequence = None
        result = read_intervals(db.execute(sql, limits), sources, select_fold, top_window=False,
                                last_from=args.last_from)
    rows, gap, markers, totals = result
finally:
    db.close()
if args.seq:
    if count_error:
        raise count_error
    if not n:
        parser.error("expected --seq NAME [COUNT]")
    name = args.seq[0]
    if sequence is None:
        idx = [i for i, r in enumerate(rows) if r[2] == name]
        i = idx[len(idx) // 2] if idx else None
    else:
        i = sequence.index
    if i is None:
        sys.exit("no kernel named " + name)
    first = max(0, i - 2)
    t0 = rows[first][0]
    for j, _, added in coverage(rows, first, sequence.prefix_end if sequence else None):
        if j >= i + n:
            break
        r = rows[j]
        print("%9.1f %9.1f +%6.1f  %-34s %s" % (
            (r[0] - t0) / 1e3, (r[1] - t0) / 1e3, added / 1e3, r[2], r[3:6]))
    sys.exit()
if args.window_ns:
    label, reason = "window", "clipped to %d..%d ns" % (lo, hi)
elif args.last_from is not None:
    label, reason = "last fold", f"last of {markers} {args.last_from!r} launches at {totals[0]} ns"
else:
    label, reason = "last fold", "estimated after largest gap" if gap else "no gap, whole trace"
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
    left, right, both = joint.totals()
    print(f"joint ns: A={left} B={right} overlap={left + right - both} union={both}")
    sys.exit()
shown = agg.most_common(args.top)
for nm, v in shown:
    print("%8.1f ms %7d  %8.2f us  %s" % (v / 1e6, cnt[nm], v / (1000 * cnt[nm]), nm))
if names:
    names.report(shown, cnt)
elif args.diagnose_names:
    print("name diagnostic: unavailable (no full-name columns)")
