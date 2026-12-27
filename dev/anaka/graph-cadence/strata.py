"""Post-hoc kernel-only metadata accounting. Does not replace the frozen timing gate."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json

import nodes


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stratify(raw, stdout, card, rc):
    try:
        nodes.summarize(raw, stdout, card, rc)
        gate = "passed"
    except ValueError as e:
        # Report the original outcome unchanged. Repeat all other input checks below.
        if str(e) != "mixed device, context or stream":
            raise
        gate = str(e)
    nodes.validate_log(stdout, card)
    lines = nodes.framed(raw, 34817)
    rows = []
    for line in lines[1:]:
        fields = line.split(" ")
        require(len(fields)==16 and fields[0]=="K" and fields[9:-1]==["1"]*6, "kernel shape")
        start, end, node = map(nodes.uint, fields[1:4])
        gid, corr, dev, ctx, stream = (nodes.uint(t,32) for t in fields[4:9])
        require(0 < start < end, "invalid interval")
        rows.append((start,end,node,gid,corr,dev,ctx,stream,fields[-1]))
    zero = sum(r[4]==0 for r in rows)
    graph = sum(r[3]!=0 for r in rows)
    both = sum(r[3]!=0 and r[4]==0 for r in rows)
    require(lines[0] == f"T 1 34816 34816 {zero} {graph} {both} 0 0 0", "header/counts")
    contexts = {r[5:7] for r in rows}
    require(len(contexts)==1, "mixed device/context")
    inversions = sum(a[0]>b[0] for a,b in zip(rows,rows[1:]))
    rows.sort()
    for i,r in enumerate(rows):
        require(not i or rows[i-1][1] <= r[0], "overlap")
        require(r[-1]==("cadence_first","cadence_last")[i%2], "wrong kernel sequence")

    # Segment by known launch width only. Recover the arm independently using
    # repeated node positions, then check it against the ordered stdout schedule.
    launches = {"F": [], "W": []}
    templates = {}
    for i in range(68):
        chunk = rows[i*512:(i+1)*512]
        ids = tuple(r[2] for r in chunk)
        n = len(set(ids))
        require(n == 512 or (n == 8 and ids == ids[:8]*64), "node repetition")
        arm = "W" if n == 8 else "F"
        require(arm == nodes.ARMS[i], "arm disagreement")
        view = {(r[3],r[7]) for r in chunk}
        require(len(view)==1, "mixed graph or stream within launch")
        template = (*view.pop(), ids[:n])
        require(templates.setdefault(arm,template) == template, "unstable arm metadata")
        launches[arm].append((i,chunk))

    strata = {}
    for arm,batches in launches.items():
        gid, stream, ids = templates[arm]
        corr = Counter(r[4] for _,chunk in batches for r in chunk)
        by_kernel = {name:sum(r[4]==0 and r[-1]==name for _,chunk in batches for r in chunk)
                     for name in ("cadence_first","cadence_last")}
        strata[arm] = dict(graph_id=gid, stream_id=stream, node_ids=len(ids), launches=len(batches),
                           records=sum(corr.values()), zero_corr=corr[0], zero_by_kernel=by_kernel,
                           zero_measured=sum(r[4]==0 for i,chunk in batches if i>=4 for r in chunk),
                           zero_per_launch=dict(Counter(sum(r[4]==0 for r in c) for _,c in batches)),
                           nonzero_ids_by_multiplicity=dict(Counter(v for k,v in corr.items() if k)))
    return dict(frozen_gate=gate, nodes_sha256=sha256(raw).hexdigest(),
                traced_stdout_sha256=sha256(stdout).hexdigest(), device_context=contexts.pop(),
                callback_start_inversions=inversions, arms=strata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("activity", type=Path)
    parser.add_argument("stdout", type=Path)
    parser.add_argument("--card", choices=nodes.CARDS, required=True)
    parser.add_argument("--rc", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(stratify(args.activity.read_bytes(),args.stdout.read_bytes(),args.card,args.rc), indent=2))
