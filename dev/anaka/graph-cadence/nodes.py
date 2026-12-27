"""Replay one trace.cuh file with the same process's cadence stdout. No CUDA imports."""
import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import re

ARMS = "FWWF" + "FWWFWFFW" * 8
CARDS = {"t4": (75, 40, "Tesla T4"), "h100": (90, 132, "NVIDIA H100 80GB HBM3")}
KERNELS = 68 * 512
DECIMAL = re.compile(r"0|[1-9][0-9]{0,19}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def uint(text, width=64):
    require(DECIMAL.fullmatch(text) and int(text) < 1 << width, "malformed unsigned field")
    return int(text)


def framed(raw, n):
    lines = raw.decode("ascii").split("\n")
    require(len(lines) == n+1 and lines[-1] == "", "missing, extra or unterminated rows")
    return lines[:-1]


def validate_log(raw, card):
    require(card in CARDS, "unknown card")
    cc, sms, name = CARDS[card]
    lines = framed(raw, 68*257 + 2)
    meta = re.fullmatch(r"CADENCE v=1 runtime=([1-9][0-9]{4}) driver=([1-9][0-9]{4}) "
                        f"cc={cc} sms={sms} groups=16 warm=4 iters=64 unroll=4 steps=256 gpu="
                        + re.escape(name), lines[0])
    require(meta and lines[-1] == "PASS launches=68 steps=17408 kernels=34816", "bad cadence metadata")
    for run, arm in enumerate(ARMS):
        base = 1 + 257*run
        prefix = f"RUN id={run} group={run//4-1} pos={run%4} arm={arm} event_ns="
        require(lines[base].startswith(prefix) and uint(lines[base][len(prefix):]) > 0, "launch schedule")
        last, x = 0, 1
        for i in range(256):
            row = lines[base+1+i].split(" ")
            require(len(row) == 7 and row[:2] == ["D", str(i)], "device row schedule")
            start, pre, end, a, b = map(uint, row[2:])
            require(last <= start <= pre <= end and (i or not start) and
                    (i%4 == 3 or pre == end), "device clock order")
            for value in (a,b):
                x = (1664525*x + 1013904223) & 0xffffffff
                require(x == value, "wrong unsigned witness")
            last = end
        require(last > 0, "no device clock progress")
    return meta.groups()


def timeline(raw):
    lines = framed(raw, KERNELS+1)
    header = lines[0].split(" ")
    require(len(header) == 10 and header[:2] == ["T","1"], "bad trace header")
    expected, seen, zero, graph, both, untimed, drops, invalid = map(uint, header[2:])
    require(expected == seen == KERNELS and not (untimed or drops or invalid), "incomplete activity")
    z = g = b = 0
    streams, rows = set(), []
    for line in lines[1:]:
        fields = line.split(" ")
        require(len(fields) == 16 and fields[0] == "K" and fields[9:15] == ["1"]*6, "geometry")
        start, end, _node = map(uint, fields[1:4])
        gid, corr, device, context, stream = (uint(v,32) for v in fields[4:9])
        require(0 < start < end, "invalid kernel interval")
        streams.add((device, context, stream))
        rows.append((start,end,fields[15]))
        # Count all records regardless of graph, node or correlation identifiers.
        z += corr == 0
        g += gid != 0
        b += gid != 0 and corr == 0
    require(len(streams) == 1, "mixed device, context or stream")
    require((zero,graph,both) == (z,g,b), "wrong activity counters")
    rows.sort()
    for i, (start, _, name) in enumerate(rows):
        require(name == ("cadence_last" if i%2 else "cadence_first"), "unexpected node order")
        require(i == 0 or start >= rows[i-1][1], "overlap or duplicate activity")
    return rows, dict(records=seen, zero_correlation=z, nonzero_graph=g,
                      nonzero_graph_zero_correlation=b, device_context_stream=streams.pop())


def mean(values):
    return Q(sum(values),len(values))


def median(values):
    values = sorted(values)
    return mean([values[(len(values)-1)//2],values[len(values)//2]])


def score(nodes):
    # g(k) is the gap from cadence_last(k-1)'s end to cadence_first(k)'s start.
    gaps = [None] + [nodes[i][0]-nodes[i-1][1] for i in range(2,512,2)]
    boundary = range(4,256,4)
    local = [Q(2*gaps[k]-gaps[k-1]-gaps[k+1], 2) for k in boundary]
    return dict(local=median(local), boundary=mean([gaps[k] for k in boundary]),
                interior=mean([gaps[k] for k in range(1,256) if k%4]),
                within=mean([nodes[i][0]-nodes[i-1][1] for i in range(1,512,2)]),
                span=nodes[-1][1]-nodes[0][0])


def contrast(scores):
    d = []
    for i in range(0,64,4):
        quartet = scores[i:i+4]
        inside = mean(quartet[1:3])
        outside = mean(quartet[::3])
        d.append(inside-outside if i%8 == 0 else outside-inside)
    pairs = list(zip(d[0::2],d[1::2]))
    centers = [mean(pair) for pair in pairs]
    ranked = sorted(centers)
    pos = sum(a > 0 and b > 0 for a,b in pairs)
    neg = sum(a < 0 and b < 0 for a,b in pairs)
    return dict(quartets_ns=d, by_order_median_ns=dict(FWWF=median(d[::2]), WFFW=median(d[1::2])),
                mirrored_ns=centers, estimate_ns=median(centers),
                middle_half_ns=[median(ranked[:4]),median(ranked[4:])],
                both_positive=pos, both_negative=neg, mixed_or_tied=8-pos-neg,
                direction="positive" if pos>=7 else "negative" if neg>=7 else "inconclusive")


def summarize(nodes_bytes, traced_stdout_bytes, card, rc=0):
    require(type(rc) is int and rc == 0, "unsuccessful process")
    versions = validate_log(traced_stdout_bytes, card)
    nodes, counts = timeline(nodes_bytes)
    measured = [score(nodes[i:i+512]) for i in range(4*512, KERNELS, 512)]
    arms = {}
    for arm in "FW":
        selected = [s for a,s in zip(ARMS[4:],measured) if a==arm]
        values = sorted(s["local"] for s in selected)
        arms[arm] = dict(n=len(selected), median_ns=median(values), p10_ns=values[3],
                         **{key+"_mean_ns":mean([s[key] for s in selected])
                            for key in ("boundary","interior","within","span")})
    return dict(sha256=sha256(nodes_bytes).hexdigest(), stdout_sha256=sha256(traced_stdout_bytes).hexdigest(),
                process_rc=rc, card=card, versions=versions, counts=counts, warmups=4, measured=64,
                arms=arms, primary=contrast([s["local"] for s in measured]))


def replay(nodes_path, traced_stdout_path, card, rc=0):
    return summarize(Path(nodes_path).read_bytes(),Path(traced_stdout_path).read_bytes(),card,rc)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("nodes")
    cli.add_argument("traced_stdout")
    cli.add_argument("--card", choices=CARDS, required=True)
    cli.add_argument("--rc", type=int, required=True)
    args = cli.parse_args()
    try:
        print(json.dumps(replay(args.nodes,args.traced_stdout,args.card,args.rc), indent=2, default=float))
    except (ValueError,OSError) as exc:
        cli.exit(2, f"Invalid trace. {exc}\n")
