"""Offline unsigned cadence replay. See PLAN.md. Python standard library only."""
import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import re

CARDS = {"t4": (75, 40, "Tesla T4"), "h100": (90, 132, "NVIDIA H100 80GB HBM3")}
UINT = re.compile(r"0|[1-9][0-9]{0,19}")
ORDERS = ["FWWF"] + ["FWWF", "WFFW"] * 8
BOUNDARIES = range(4, 256, 4)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def number(token):
    require(UINT.fullmatch(token) and int(token) < 2**64-1, "invalid unsigned field")
    return int(token)


def med(xs):
    v = sorted(xs)
    return Q(v[(len(v)-1)//2] + v[len(v)//2], 2)


def mean(xs):
    return Q(sum(xs), len(xs))


def observation(arm, event, stamps):
    after = [0] + [right[0]-left[2] for left,right in zip(stamps,stamps[1:])]
    before = [0] + [right[0]-left[1] for left,right in zip(stamps,stamps[1:])]

    def local(g):
        return med([Q(2*g[k]-g[k-1]-g[k+1], 2) for k in BOUNDARIES])

    return dict(arm=arm, event=event, post=local(after), inclusive=local(before),
                bracket=med([before[k]-after[k] for k in BOUNDARIES]),
                boundary=mean([after[k] for k in BOUNDARIES]),
                interior=mean([after[k] for k in range(1,256) if k%4]))


def parse(raw, card):
    lines = raw.decode("ascii").split("\n")
    require(len(lines)==68*257+3 and not lines[-1], "missing, extra or unterminated lines")
    cc, sms, model = CARDS[card]
    header = re.fullmatch(r"CADENCE v=1 runtime=([1-9][0-9]{4}) driver=([1-9][0-9]{4}) "
                          + f"cc={cc} sms={sms} groups=16 warm=4 iters=64 unroll=4 steps=256 gpu="
                          + re.escape(model), lines[0])
    require(header, "invalid metadata or device class")
    require(lines[-2]=="PASS launches=68 steps=17408 kernels=34816", "bad terminal validation")
    rows = []
    for idx in range(68):
        q, pos = divmod(idx, 4)
        arm = ORDERS[q][pos]
        line = 1 + 257*idx
        prefix = f"RUN id={idx} group={q-1} pos={pos} arm={arm} event_ns="
        require(lines[line].startswith(prefix), f"bad schedule at run {idx}")
        event = number(lines[line][len(prefix):])
        require(event > 0, f"nonpositive event time at run {idx}")
        stamps, prev, x = [], 0, 1
        for i in range(256):
            tag, index, *fields = lines[line+1+i].split(" ")
            where = f"run {idx} step {i}"
            require(tag=="D" and index==str(i) and len(fields)==5, "bad record at "+where)
            start, pre, end, a, b = map(number,fields)
            require(prev <= start <= pre <= end and (i or start==0), "bad timestamps at "+where)
            require(i%4==3 or pre==end, "unexpected bracket at "+where)
            for value in (a,b):
                x = (1664525*x + 1013904223) % 2**32
                require(value==x, "wrong integer witness at "+where)
            stamps.append((start,pre,end))
            prev = end
        require(prev > 0, f"no device clock progress at run {idx}")
        if q:
            rows.append(observation(arm,event,stamps))
    return header.groups(), rows


def select(rows, arm, key):
    return [r[key] for r in rows if r["arm"]==arm]


def contrast(rows, key):
    d = []
    for i in range(0,64,4):
        quartet = rows[i:i+4]
        d.append(mean(select(quartet,"W",key))-mean(select(quartet,"F",key)))
    mirrors = list(zip(d[::2],d[1::2]))
    centers = [mean(pair) for pair in mirrors]
    pos = sum(min(pair)>0 for pair in mirrors)
    neg = sum(max(pair)<0 for pair in mirrors)
    v = sorted(centers)
    return dict(quartets_ns=d, by_order_median_ns=dict(FWWF=med(d[::2]),WFFW=med(d[1::2])),
                mirrored_ns=centers, estimate_ns=med(v), middle_half_ns=[med(v[:4]),med(v[4:])],
                both_positive=pos, both_negative=neg, mixed_or_tied=8-pos-neg,
                direction="positive" if pos>=7 else "negative" if neg>=7 else "inconclusive")


def summarize(raw, card, rc=None):
    require(rc is None or (type(rc) is int and rc==0), "unsuccessful process")
    versions, rows = parse(raw,card)
    arms = {}
    for arm in "FW":
        scores = sorted(select(rows,arm,"post"))
        arms[arm] = dict(n=len(scores), post_median_ns=med(scores), post_p10_ns=scores[3],
                         boundary_mean_ns=mean(select(rows,arm,"boundary")),
                         interior_mean_ns=mean(select(rows,arm,"interior")),
                         event_mean_ns=mean(select(rows,arm,"event")),
                         bracket_median_ns=med(select(rows,arm,"bracket")))
    order = {"all":rows, "FWWF":[r for i,r in enumerate(rows) if i%8 < 4],
             "WFFW":[r for i,r in enumerate(rows) if i%8 >= 4]}
    ratios = {k:Q(sum(select(v,"W","event")),sum(select(v,"F","event"))) for k,v in order.items()}
    return dict(sha256=sha256(raw).hexdigest(), card=card, versions=versions,
                process_rc=rc, warmups=4, measured=64, arms=arms, event_W_over_F=ratios,
                primary=contrast(rows,"post"), inclusive=contrast(rows,"inclusive"),
                bracket=contrast(rows,"bracket"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", choices=CARDS, required=True)
    for mode in ("plain","traced"):
        parser.add_argument("--"+mode, type=Path)
        parser.add_argument("--"+mode+"-rc", type=int)
    args = parser.parse_args()
    try:
        reports = {}
        for mode in ("plain","traced"):
            path, rc = getattr(args,mode), getattr(args,mode+"_rc")
            require(path or rc is None, "status without trace")
            if path:
                reports[mode] = summarize(path.read_bytes(),args.card,rc)
        require(reports,"provide --plain and/or --traced")
        if len(reports)==2:
            a, b = reports["plain"], reports["traced"]
            require(a["versions"]==b["versions"],"different runtime or driver")
            require(a["sha256"]!=b["sha256"],"identical captures cannot establish tracing state")
            reports["descriptive_traced_minus_plain_ns"] = b["primary"]["estimate_ns"]-a["primary"]["estimate_ns"]
        print(json.dumps(reports, default=float, indent=2))
    except (ValueError,OSError) as exc:
        parser.exit(2,f"invalid cadence input. {exc}\n")
