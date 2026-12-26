"""Reprice standalone transfer event times. No CUDA or data dependency."""
import math
import re
import statistics as stats
import struct
import sys
from pathlib import Path

CASES = ("direct128", "swap128", "flat128", "direct512", "swap512")
ORDER = ("RGJ", "JGR", "GJR", "RJG", "JRG", "GRJ")
# One complete launch per item. A 512-wide launch already contains THREE quarter stores.
ROLES = {
    "GT3": ("swap128 load R", "flat128 load G", "swap128 store R"),
    "GG": ("direct128 load G", "flat128 load G", "direct128 store G", "swap512 store R"),
    "TT": ("direct128 load R", "direct128 store R", "direct512 store R"),
}


def require(valid, why):
    if not valid:
        raise ValueError(why)


def cases():
    for n in (200,400):
        for c in CASES:
            for d in ("load","store"):
                if (c,d) != ("flat128","store"):
                    yield n,c,d


def counts(n, c, m):
    tiles = n*(n//64)+n//4
    groups = 3 if c.endswith("512") else 1
    cmds = tiles if m=="J" else 2*tiles + (6*n//4 if m=="R" else 0)
    return (cmds*groups, tiles*groups*16384, n*n*groups*256)


def take(it, prefix):
    line=next(it, "")
    require(line.startswith(prefix+" "), "missing "+prefix)
    return line[len(prefix)+1:]


def close(line, expected):
    parts=line.split()
    require(len(parts)==len(expected), "summary fields")
    for item,(key,value) in zip(parts,expected.items()):
        name,sep,raw=item.partition("=")
        require(name==key and sep and math.isclose(float(raw),value,rel_tol=1e-6,abs_tol=0.00051),
                "inconsistent "+key)


def read(text):
    require(text.endswith("\n") and "\r" not in text,"framing")
    it=iter(text.splitlines())
    m=re.fullmatch(r"TRANSFER sm=90 sms=([1-9][0-9]*) runtime=[0-9]+ driver=[0-9]+ timing=1 warm=2 reps=16( graph=16)? gpu=.+", next(it,""))
    require(m,"expected complete --graph or --time stdout")
    graph=bool(m.group(2))
    sms=int(m.group(1))
    for n,c,d in cases():
        title=f"n={n} case={c} dir={d}"
        grids=0 if d=="load" and c.endswith("512") else 2
        require(next(it,"")==f"VERIFY {title} tags=2 modes=3 edge_only={int(d=='store')} timed_grids={grids} PASS","preflight "+title)
    require(next(it,"")=="PREFLIGHT cases=18 PASS","preflight")
    data={}
    for n,c,d in cases():
        if d=="load" and c.endswith("512"):
            continue
        for grid in (sms,3*sms):
            title=f"n={n} case={c} dir={d} grid={grid}"
            if graph:
                require(next(it,"")==f"GRAPH {title} modes=3 nodes=16 preflight=3 PASS", "graph preflight "+title)
            values={m:[] for m in "RGJ"}
            for row,order in enumerate(ORDER):
                for pos,m in enumerate(order):
                    raw=take(it,f"S {title} row={row} pos={pos} mode={m}")
                    require(raw.startswith("ms="),"ms")
                    x=struct.unpack("=f",struct.pack("=f",float(raw[3:])))[0]*1000/16
                    require(math.isfinite(x) and x>0,"event")
                    values[m].append(x)
            for m,v in values.items():
                commands,b,valid=counts(n,c,m)
                tail=take(it,f"TIME {title} mode={m} commands={commands} requested_B={b} valid_B={valid}")
                close(tail,dict(min_us=min(v),median_us=stats.median(v),max_us=max(v),req_GB_s=b/1000/stats.median(v)))
            for m in "RG":
                pairs=list(zip(values[m],values["J"]))
                cuts=[a-b for a,b in pairs]
                wins=sum(x>0 for x in cuts)
                gm=stats.geometric_mean(a/b for a,b in pairs)
                tail=take(it,f"DELTA {title} old={m} new=J pairs=6 wins={wins}")
                close(tail,dict(gm=gm,min_us=min(cuts),median_us=stats.median(cuts),max_us=max(cuts)))
                data[n,grid,f"{c} {d} {m}"]=cuts
    require(next(it,"")=="PASS transfer cases=18 suites=28 samples=504" and next(it,None) is None,"termination")
    return sms,data


def report(sms,data):
    print("Standalone deltas in us per full grid run, positive when rank four wins.")
    print("Sum of role-wise minima, medians and maxima. Illustrative only.")
    for n in (200,400):
        clock=334 if n==200 else 860
        local,equal=(1000*clock*(1-1.01**(-p))/592 for p in (1,3.5))
        print(f"n={n} needed per triplet for local 1.01x {local:.3f} us, two of seven {equal:.3f} us")
        for grid in (sms,3*sms):
            total=(0,0,0)
            for name,roles in ROLES.items():
                deltas=[data[n,grid,role] for role in roles]
                costs=tuple(sum(f(a) for a in deltas) for f in (min,stats.median,max))
                total=tuple(a+b for a,b in zip(total,costs))
                print(f"  grid={grid} {name:<3} "+" ".join(f"{x:+.3f}" for x in costs))
            print(f"  grid={grid} sum "+" ".join(f"{x:+.3f}" for x in total))
    print("These sums assume additive, exposed transport. They do not measure whole-call speed.")


def fixture(graph=False):
    tail=" graph=16" if graph else ""
    lines=[f"TRANSFER sm=90 sms=132 runtime=13000 driver=13010 timing=1 warm=2 reps=16{tail} gpu=fixture"]
    for n,c,d in cases():
        nt=0 if d=="load" and c.endswith("512") else 2
        lines.append(f"VERIFY n={n} case={c} dir={d} tags=2 modes=3 edge_only={int(d=='store')} timed_grids={nt} PASS")
    lines.append("PREFLIGHT cases=18 PASS")
    for n,c,d in cases():
        if d=="load" and c.endswith("512"):
            continue
        for grid in (132,396):
            k=f"n={n} case={c} dir={d} grid={grid}"
            if graph:
                lines.append(f"GRAPH {k} modes=3 nodes=16 preflight=3 PASS")
            for row,order in enumerate(ORDER):
                for pos,m in enumerate(order):
                    lines.append(f"S {k} row={row} pos={pos} mode={m} ms={1 if m=='J' else 2}")
            for m in "RGJ":
                x=62.5 if m=="J" else 125
                cmds,b,live=counts(n,c,m)
                lines.append(f"TIME {k} mode={m} commands={cmds} requested_B={b} valid_B={live} min_us={x} median_us={x} max_us={x} req_GB_s={b/1000/x:.3f}")
            for m in "RG":
                lines.append(f"DELTA {k} old={m} new=J pairs=6 wins=6 gm=2 min_us=62.5 median_us=62.5 max_us=62.5")
    lines.append("PASS transfer cases=18 suites=28 samples=504")
    return "\n".join(lines)+"\n"


def self_test():
    text=fixture()
    sms,d=read(text)
    require(sms==132 and len(d)==56 and all(x==[62.5]*6 for x in d.values()),"fixture")
    for a,b in (("pos=1","pos=0"),("tags=2","tags=1"),("ms=2\n","ms=nan\n"),
                ("mode=J ms=1","mode=J ms=0"),("commands=1600","commands=2"),
                ("gm=2","gm=1"),("samples=504","samples=503"),("PREFLIGHT","BROKEN")):
        try:
            read(text.replace(a,b,1))
        except ValueError:
            continue
        raise ValueError("missed fault "+a)
    graphed=fixture(True)
    require(read(graphed)==(sms,d), "graph fixture")
    for a,b in ((" graph=16",""),("nodes=16","nodes=15"),("preflight=3","preflight=2"),
                ("GRAPH n=200","GRAPH n=400")):
        try:
            read(graphed.replace(a,b,1))
        except ValueError:
            continue
        raise ValueError("missed graph fault "+a)
    print("PASS simulated timing fixture eager=504 graph=504 corruptions=12")


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("price.py --self-test | path-to-timing-stdout")
    if sys.argv[1]=="--self-test":
        self_test()
    else:
        report(*read(Path(sys.argv[1]).read_bytes().decode("ascii")))
