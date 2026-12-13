#!/usr/bin/env python3
"""Dev-only: a fold's kernels from an nsys trace, two views (no GUI, seconds).

  nsys profile -o /tmp/p --force-overwrite true --trace=cuda --cuda-graph-trace=node <cmd>
  nsys export --type sqlite -o /tmp/p.sqlite --force-overwrite true /tmp/p.nsys-rep
  dev/opus/prof.py /tmp/p.sqlite                 # top kernels of the LAST fold (split at the biggest idle gap)
  dev/opus/prof.py /tmp/p.sqlite --seq tok90K 30 # the sequence around a mid-run launch of a kernel: start/end and the
                                                 # critical-path increment each kernel adds (+us) - PDL overlap shows
Kernel durations overlap under PDL (a kernel's span starts at its launch, before its griddepcontrol.wait), so the top
list over-counts; the +us column of --seq is what each kernel adds to the critical path.
"""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1])
rows = db.execute("select k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k "
                  "join StringIds s on k.shortName=s.id order by k.start").fetchall()
if len(sys.argv) > 3 and sys.argv[2] == "--seq":
    name, n = sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 30
    idx = [i for i, r in enumerate(rows) if r[2] == name]
    i = idx[len(idx) // 2]
    seg = rows[i - 2:i + n]; t0 = seg[0][0]; pe = seg[0][1]
    for r in seg:
        print("%9.1f %9.1f +%6.1f  %-34s %s" % ((r[0] - t0) / 1e3, (r[1] - t0) / 1e3, max(0, r[1] - pe) / 1e3, r[2][:34], r[3:]))
        pe = max(pe, r[1])
    sys.exit()
g, i = max((rows[k + 1][0] - rows[k][1], k) for k in range(len(rows) - 1))
fold = rows[i + 1:]
agg = collections.Counter(); cnt = collections.Counter()
for a, b, nm, *_ in fold: agg[nm] += (b - a) / 1e6; cnt[nm] += 1
print("last fold: span %.1f ms, kernel sum %.1f ms (sum > span: PDL overlap)" % ((fold[-1][1] - fold[0][0]) / 1e6, sum(agg.values())))
for nm, v in agg.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 30):
    print("%8.1f ms %7d  %8.2f us  %s" % (v, cnt[nm], v * 1e3 / cnt[nm], nm[:80]))
