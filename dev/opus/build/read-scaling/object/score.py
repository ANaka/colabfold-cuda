"""Check both inventories, digests and timing quartets. Does not launch CUDA tools."""
from pathlib import Path
from statistics import median
import hashlib,json,sys


def load(path):
    rows=iter(map(json.loads,path.read_text().splitlines()))
    flip=path.parent.name in ('run01b','run00b')
    env=next(rows)
    assert env[:2]==['env',path.parent.name] and env[3]==8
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
    for k in (4,5,6,8):
        tag,num,counts,digest=next(rows)
        assert tag=='matched' and num==k and len(counts)==k and sum(counts)==1074
        assert digest==signature[1]
    owners=next(rows)
    assert owners[:2]==['owners',767] and owners[2]>owners[3]>0
    ref=set()

    def verify(row,arm):
        current,t,cpu,n,s=row
        assert arm==current and t>0 and cpu>0 and n==owners[3] and len(s)==64
        ref.add(s)
        return t/1e9,cpu/1e9

    samples=path.parent.name=='run00b'
    for k in ([8,6,5,4] if flip else [4,5,6,8]):
        if samples:
            tag,j,data=next(rows)
            assert tag=='samples' and j==k and len(data)>30 and all(not t[4] for t in data)
            print('pilot',k,'RSS / PSS MiB',*(round(max(r[i] for r in data)/1024,1) for i in [1,2]),
                  'max sample gap ms',round(max(b[0]-a[0] for a,b in zip(data,data[1:]))/1e6,2))
        tag,row=next(rows)
        assert tag=='check'
        verify(row,k)
    blocks=[]
    controls=[]
    if not samples:
        orders=['4586','5648','6854','8465']
        if flip:orders.reverse()
        for i,s in enumerate(orders):
            if i in (0,2):
                tag,plan,events=next(rows)
                assert (tag,plan,len(events))==('control','ABBA' if bool(i==0)^flip else 'BAAB',4)
                vs=[verify(row,4)[0] for row in events]
                a,b=[sum(v for k,v in zip(plan,vs) if k==x)/2 for x in 'AB']
                controls.append(100*(1-b/a))
            tag,plan,events=next(rows)
            assert (tag,plan,len(events))==('timed',s,4)
            blocks.append({int(k):verify(row,int(k)) for k,row in zip(plan,events)})
        assert next(rows)==['end',path.parent.name]
    assert len(ref)==1 and next(rows)==['ok',path.parent.name] and next(rows,None) is None
    return (env[2:],tools,fixture,inventory[1:7],signature,owners,ref),blocks,controls


def main(paths):
    assert [p.parent.name for p in paths]==['run00b','run01a','run01b']
    (pilot,_,_),(a,av,ac),(b,bv,bc)=map(load,paths)
    assert pilot==a==b
    print('A/A four-reader wall %',*[round(x,3) for x in ac+bc])
    floor=max(5,*map(abs,ac+bc))
    for k in (4,5,6,8):
        print('readers',k,'median wall and CPU s',*(round(median(d[k][i] for d in av+bv),4) for i in [0,1]))
    for x,y in [(4,5),(4,6),(4,8),(5,6),(6,8),(5,8)]:
        for i in [0,1]:
            p=[100*(1-d[y][i]/d[x][i]) for d in av+bv]
            ok=min(p)>0 and min(median(p[:4]),median(p[4:]))>floor
            print(x,y,'wall' if not i else 'cpu','paired % range, guests',
                  *(round(q,3) for q in [median(p),min(p),max(p),median(p[:4]),median(p[4:])]),
                  ('pass' if ok else 'unclear') if not i else 'cost')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    main(list(map(Path,sys.argv[1:])))
