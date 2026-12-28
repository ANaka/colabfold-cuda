"""Check both inventories, digests and timing quartets. Does not launch CUDA tools."""
from pathlib import Path
from statistics import median
import hashlib,json,sys


def load(path):
    rows=iter(map(json.loads,path.read_text().splitlines()))
    flip=path.parent.name=='run03b'
    env=next(rows)
    assert env[:2]==['env',path.parent.name] and env[3]==4
    for name in ['measure.py','harness.py']:
        assert env[4][name]==hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    tools=[next(rows) for _ in range(5)]
    assert [q[1] for q in tools]==['nvcc','ptxas','cuobjdump','nvdisasm','readelf']
    fixture=next(rows)
    assert fixture[0]=='fixture' and fixture[2]>2**21
    assert next(rows)[0]=='previous'
    inventory=next(rows)
    assert inventory[:6]==['inventory',1074,1231,156,137,{'1':118,'2':19}]
    signature=next(rows)
    assert signature[0]=='direct' and signature[2][0]*16==inventory[6]
    assert min(signature[2][1:])>0
    for k in (2,3,4):
        tag,num,counts,digest=next(rows)
        assert tag=='matched' and num==k and len(counts)==k and sum(counts)==1074
        assert digest==signature[1]
    owners=next(rows)
    assert owners[:2]==['owners',767] and owners[2]>owners[3]>0
    patch=next(rows)
    assert patch[0]=='patch' and patch[1]!=patch[2] and patch[1]==env[4]['warp-indexed.py']
    ref=set()

    def verify(row,arm):
        current,t,cpu,n,s=row
        assert arm==current and t>0 and cpu>0 and n==owners[3] and len(s)==64
        ref.add(s)
        return t/1e9,cpu/1e9

    for arm in ('BA' if flip else 'AB'):
        tag,row=next(rows)
        assert tag=='check'
        verify(row,arm)
    blocks=[]
    for r in range(4):
        expected='BAAB' if flip^(r%2) else 'ABBA'
        for pair in (['AB','AA'] if (r in [0,3])^flip else ['AA','AB']):
            tag,i,p,order,calls=next(rows)
            assert (tag,i,p,order,len(calls))==('timed',r,pair,expected,4)
            positions=[verify(row,pair[s=='B']) for s,row in zip(order,calls)]
            means=[[sum(col)/2 for col in zip(*(v for v,pos in zip(positions,order) if pos==s))] for s in 'AB']
            blocks.append((path.parent.name,order,pair,*means))
    assert len(ref)==1 and next(rows)==['ok',path.parent.name] and next(rows,None) is None
    print(path.parent.name,'matrix',inventory[1:6],'instructions and markers',signature[2],'owners',owners[1:])
    return (env[2:],tools,fixture[1][0],inventory[1:7],signature,owners,ref,patch),blocks


def main(paths):
    assert [p.parent.name for p in paths]==['run03a','run03b']
    (one,a),(two,b)=map(load,paths)
    assert one==two
    print('Metric, A/B s, paired saving %, range, worst absolute A/A, a/ABBA a/BAAB b/ABBA b/BAAB, wins')
    for idx,label in enumerate(['wall','cpu']):
        control=[]
        paired=[]
        for name,order,method,baseline,new in a+b:
            x,y=baseline[idx],new[idx]
            value=100*(1-y/x)
            if method=='AA':
                control.append(abs(value))
            else:
                paired.append((name,order,x,y,value))
        pct=[t[-1] for t in paired]
        cells=[median(t[-1] for t in paired if t[:2]==(guest,order))
               for guest in ['run03a','run03b'] for order in ['ABBA','BAAB']]
        wins=sum(x>0 for x in pct)
        ok=min(cells)>max(2,*control) and wins>=7
        stats=[median(t[2] for t in paired),median(t[3] for t in paired),
               median(pct),min(pct),max(pct),max(control),*cells]
        print(label,*(f'{v:.4f}' for v in stats),wins,('pass' if ok else 'unclear'))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    main(list(map(Path,sys.argv[1:])))
