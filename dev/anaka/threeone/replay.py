"""Recheck every synthetic transcript, order, outcome, and paired measurement."""
from collections import defaultdict
from pathlib import Path
import math
import re
import statistics
import sys

ORDERS = ((1,2,3),(3,2,1),(2,3,1),(1,3,2),(3,1,2),(2,1,3))
ROLES = (0,33,30,0)
med = statistics.median

def meta(name, **values):
    return name+' '+ ' '.join(f'{a}={b}' for a,b in values.items())

def pattern():
    yield r'THREE n=200 sms=132 runtime=\d+ driver=\d+ timing=1 rounds=12 reps=32 gpu=NVIDIA H100 80GB HBM3'
    for i,(r,b) in enumerate(((96,166000),(90,211200),(92,211200))):
        yield meta('SETUP', role=ROLES[i],regs=r,local=0,smem=b,occupancy=1)
    for k in range(9):
        for role in ROLES[:3]:
            yield meta('FLAG',case=k,role=role,stride={2:200,5:224}.get(k,208),
                qpre=int(k not in (0,2,5)),qbias=int(k in (2,5)),actual=int(k>=7),want=int(k>=7))
            yield meta('WORDS',case=k,role=role,fnv='([0-9a-f]{16})',invalid=0,oracle=0,main=0,tail=0,dmain=0,dtail=0)
    for count in (4,1):
        for role in ROLES:
            yield meta('GRAPH',role=role,count=count,nodes=32,verified=count)
        for r in range(12):
            for pos,pair in enumerate(ORDERS[r%6]):
                flip=(r%2)^(r//6)
                for slot in range(4):
                    use=pair if (1<=slot<=2)^flip else 0
                    yield meta('TIME',count=count,round=r,pos=pos,pair=pair,slot=slot,use=use,ms=r'(\d+\.\d{9})')
    yield 'PASS three cases=9 timings=288'

def decode(txt):
    tags={}
    times=defaultdict(list)
    for expect,line in zip(pattern(),txt.splitlines(),strict=True):
        match=re.fullmatch(expect,line)
        assert match, (line,expect)
        if line.startswith('WORDS'):
            index=int(line.split()[1].split('=')[1])
            assert tags.setdefault(index,match[1])==match[1]
        if line.startswith('TIME'):
            count,r,pos,pair,slot,use=[int(a.split('=')[1]) for a in line.split()[1:-1]]
            value=float(match[1])*1000/32
            assert 0<value<31250 and math.isfinite(value)
            times[count,pair,r].append((use,value))
    assert len(tags)==9 and len(times)==72
    out={}
    for key,q in times.items():
        assert len(q)==4
        x=[t for use,t in q if not use]
        y=[t for use,t in q if use]
        assert len(x)==len(y)==2
        a,b=med(x),med(y)
        out[key]=(a-b,a,b,bool(q[0][0]))
    return 132,out

def analyze(runs):
    assert len(runs)==4
    advance=[]
    for pair in [3,1,2]:
        ok=True
        for count in (4,1):
            quartets=[[run[count,pair,r] for r in range(12)] for run in runs]
            pooled=sum(quartets,[])
            by_run=[med(d for d,*_ in q) for q in quartets]
            by_order=[med(d for d,a,b,f in pooled if f==flip) for flip in (0,1)]
            noise=sorted(abs(run[count,3,r][0]) for run in runs for r in range(12))[45]
            m=med(by_run)
            if count==4:
                primary=m
                ok=sum(d>2.93 for d in by_run)>=3 and min(by_order)>0 and m>2*noise
            else:
                ok &= m>0
            print('role',ROLES[pair],'allocations',count,'µs parent, test, paired median, absolute noise p95',
                  '%.5f %.5f %+.5f %.5f'%(med(q[1] for q in pooled),med(q[2] for q in pooled),m,noise),
                  'replicas',*[round(v,5) for v in by_run],'orders',*[round(v,5) for v in by_order])
        if ok and pair!=3: advance.append((primary,ROLES[pair]))
    print('Synthetic decision',max(advance) if advance else 'CLOSE')
    return advance

if __name__ == '__main__':
    assert __debug__
    root=Path(__file__).resolve().parent / 'raw'
    logs=[Path(k) for k in sys.argv[1:]] or [root/f'{k}.txt' for k in range(4)]
    assert len(logs)==len(set(logs))==4
    analyze([decode(f.read_text())[1] for f in logs])
