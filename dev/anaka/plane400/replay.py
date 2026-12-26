"""Verify all synthetic timing records and compare cache controls."""
from collections import defaultdict
from pathlib import Path
import math, re, statistics, sys
med=statistics.median
def p95(vals):
    return sorted(abs(x) for x in vals)[math.ceil(.95*len(vals))-1]

def formats():
    yield r'PLANE n=400 sms=132 l2=[0-9]+ runtime=[0-9]+ driver=[0-9]+ timing=1 rounds=10 reps=16 gpu=NVIDIA H100 80GB HBM3'
    for k in range(5):
        reg,size=(128,230456) if k<3 else (168,226368)
        yield f'SETUP id={k} reg={reg} smem={size} local=0 resident=1'
    yield 'VMM handles=12 ordinary=8 compressed=4 checked=12'
    for k in [2,3,0,1]:
        for cross,arms in [(0,[0,1,2,4,5]),(1,[0,1,2])]:
            for arm in arms:
                yield f'DATA k={k} cross={cross} arm={arm}'+''.join(' '+c+'=([0-9a-f]{16})' for c in 'ABPU')
    for cross in [0,1]:
        pairs,nr=(3,12) if cross else (5,10)
        for arm in range(pairs+1):
            yield f'GRAPH cross={cross} arm={arm} nodes=32 verified=2'
        for r in range(nr):
            order=list(range(3)) if cross else [0,1,4,2,3]
            if (r//pairs)%2:order.reverse()
            for pos,t in enumerate(order):
                pair=1+(t+r)%pairs
                for slot in range(4):
                    test=(slot in [1,2])!=bool(r%2)
                    use=pair if test else 0
                    yield f'TIME cross={cross} round={r} pos={pos} pair={pair} slot={slot} use={use} ms='+r'(\d+\.\d{9})'
    yield 'PASS plane cases=4 timings=344'

def decode(txt):
    hashes={}
    times=defaultdict(list)
    for expect,line in zip(formats(),txt.splitlines(),strict=True):
        match=re.fullmatch(expect,line)
        assert match, (line,expect)
        if line.startswith('DATA'):
            case=int(line.split()[1].split('=')[1])
            assert hashes.setdefault(case,match.groups())==match.groups()
        elif line.startswith('TIME'):
            cross,r,pos,pair,slot,use=[int(a.split('=')[1]) for a in line.split()[1:-1]]
            value=float(match[1])*1000/16
            assert math.isfinite(value) and 0<value<62500
            times[cross,pair,r].append((use,value))
    assert len(hashes)==4 and len(times)==86 and len({v[2] for v in hashes.values()})==4
    assert hashes[1][3]==hashes[2][3] and hashes[0][3]!=hashes[3][3]
    out={}
    for key,q in times.items():
        assert len(q)==4
        x=[t for use,t in q if not use]
        y=[t for use,t in q if use]
        assert len(x)==len(y)==2
        a,b=med(x),med(y)
        out[key]=(a-b,a,b,bool(q[0][0]))
    return 132,(hashes,out)

def analyze(results):
    assert len(results)==4 and all(r[0]==results[0][0] for r in results)
    runs=[r[1] for r in results]
    winners=[]
    edge=[]
    for cross in [0,1]:
        p=3 if cross else 5
        nr=12 if cross else 10
        print('XOR 64' if cross else 'Stock order')
        null={k:p95([d[cross,k,r][0] for d in runs for r in range(nr)]) for k in range(3,p+1) if k!=4}
        print('absolute controls p95',null)
        by_arm={}
        for k in range(1,p+1):
            groups=[[d[cross,k,r] for r in range(nr)] for d in runs]
            pooled=sum(groups,[])
            per=[med(x[0] for x in rows) for rows in groups]
            by_arm[k]=per
            orders=[med(x[0] for x in pooled if x[3]==b) for b in [False,True]]
            delta=med(per)
            print('arm',k,'parent test saved µs','%.5f %.5f %+.5f'%(med(x[1] for x in pooled),med(x[2] for x in pooled),delta),
                  'replicas',*[round(t,5) for t in per],'orders',*[round(t,5) for t in orders],'wins',sum(x[0]>0 for x in pooled),'of',len(pooled))
            if cross or k not in (1,2,4):continue
            threshold=2*(max(null.values()) if k==4 else null[3])
            if delta>threshold and min(orders)>0 and sum(v>7.21 for v in per)>=3:
                winners.append((delta,k))
        advantage=[early-late for early,late in zip(by_arm[1],by_arm[2])]
        edge.append((advantage,null[3]))
        print('low minus high saving',*[round(v,5) for v in advantage],'median',round(med(advantage),5))
        if not cross:
            print('compression adjusted for address control',*[round(a-b,5) for a,b in zip(by_arm[4],by_arm[5])])
    flips=sum(x*y<0 for x,y in zip(edge[0][0],edge[1][0]))
    temporal=flips>=3 and all(abs(med(d))>n for d,n in edge) and med(edge[0][0])*med(edge[1][0])<0
    print('reversed',flips,'of 4, temporal criterion',temporal)
    print('Synthetic decision',max(winners) if winners else 'CLOSE')
    return winners,temporal

def self_test():
    synthetic=[]
    for row in formats():
        if row.startswith('PLANE'):row=row.replace('[0-9]+','13000')
        if row.startswith('DATA'):
            k=int(row[7])
            row=row.replace('([0-9a-f]{16})',str(k+1)*16,3).replace('([0-9a-f]{16})',str(9 if k in (1,2) else k)*16)
        if row.startswith('TIME'):
            win='use=2 ' if 'cross=1 ' in row else 'use=1 '
            row=row.replace(r'(\d+\.\d{9})','1.440000000' if win in row else '1.600000000')
        synthetic.append(row)
    txt='\n'.join(synthetic)+'\n'
    sms,result=decode(txt)
    assert sms==132 and analyze([result]*4)==([(10.,1)],True)
    for a,b in [('local=0','local=1'),('A=3','A=0'),('slot=1','slot=2'),('cross=1','cross=0'),
                ('verified=2','verified=1'),('checked=12','checked=8'),('1.440000000','0.000000000')]:
        assert a in txt
        try: decode(txt.replace(a,b,1))
        except AssertionError:continue
        raise ValueError(a)

def by_order(results):
    # Report both directions because condition × position are not fully crossed.
    runs=[d for _,d in results]
    for cross,n in [(0,10),(1,12)]:
        for a,b in [(1,2)]+([] if cross else [(4,5)]):
            for order in [0,1]:
                delta=[d[cross,a,r][0]-d[cross,b,r][0] for d in runs for r in range(order,n,2)]
                print('cross',cross,'arms',a,b,'BPPB' if order else 'PBBP','same-round median delta',round(med(delta),5))

if __name__=='__main__':
    assert __debug__
    root=Path(__file__).resolve().parent / 'raw'
    logs=[Path(k) for k in sys.argv[1:]] or [root/f'{k}.txt' for k in range(4)]
    assert len(logs)==len(set(logs))==4
    runs=[decode(f.read_text())[1] for f in logs]
    analyze(runs)
    by_order(runs)
