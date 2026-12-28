"""Recheck versioned linked inspection timing logs."""
import json,hashlib,itertools,sys
from pathlib import Path
from statistics import median
CASES=[('light',25,16,4),('many',25,192,64),('four',4,512,64),('tiny',2,4,4),('one',1,512,512),('mixed',25,[16,32,64,128,512,1024]*4+[4472],16)]
ARMS='AB'
PAIRS=['AA1','AB1','AA2','AB2','AA4','AB4']
def parse(file):
    rows=iter(map(json.loads,Path(file).read_text().splitlines()))
    meta=next(rows)
    assert meta[3]==4 and meta[0]=='version' and type(meta[-1]) is bool
    rev=meta[-1]
    for arm in ARMS:
        path=Path(__file__).with_name(arm+'.py')
        assert next(rows)==['source',arm,hashlib.sha256(path.read_bytes()).hexdigest()]
    checks=[]
    for name,nf,n,u in CASES:
        obj=next(rows)
        assert obj[:5]==['fixture',name,nf,n,u]
        assert len(obj[5])==nf and len(obj[8])==nf+1
        counts=n if isinstance(n,list) else [n]*nf
        for i,(count,distinct,size,h) in enumerate(obj[8]):
            data=next(rows)
            assert count==([sum(counts)]+counts)[i] and distinct==u
            assert data[0]=='report' and data[2:4]==[count,u] and len(data[4])==64
            checks.append(data)
        assert next(rows)==['passed',name,f'Checked {sum(counts)} linked kernels and a single definition of each overflow flag']
    data={}
    slots=set()
    for r in range(12):
        order=('ABBA','BAAB')[(r+rev)%2]
        for j in range(len(CASES)*len(PAIRS)):
            tag,idx,k,arm,layout,values=next(rows)
            assert (tag,idx,layout)==('sample',r,order) and (k,arm,r) not in data
            assert len(values)==4 and all(len(v)==3 and all(type(x) is int and x>0 for x in v) for v in values)
            data[k,arm,r]=(layout,values)
            key=(k,arm,layout,j%6)
            assert key not in slots
            slots.add(key)
    for name,*_ in CASES:
        for variant in ('A4','B4'):
            record=next(rows)
            assert record[:3]==['peak',name,variant] and type(record[3]) is int and record[3]>0
    assert next(rows)==['verified',1728] and next(rows,None) is None
    assert set(data)==set(itertools.product([name for name,*_ in CASES],PAIRS,range(12)))
    return data,checks
def result(data,k,arm,clock=0):
    blocks=[]
    for r in range(12):
        order,values=data[k,arm,r]
        a,b=[sum((v[clock] if clock<3 else v[1]+v[2]) for t,v in zip(order,values) if t==key)/2e6 for key in 'AB']
        blocks.append((order,a,b,100*(1-b/a)))
    gains=[z for _,_,_,z in blocks]
    orders=[median(z for o,a,b,z in blocks if o==key) for key in ['ABBA','BAAB']]
    return (*orders,median(gains),median(row[1] for row in blocks),median(row[2] for row in blocks),
            min(gains),max(gains),sum(g>0 for g in gains))
def report(path):
    data,checks=parse(path)
    print(str(path),'   ABBA   BAAB   paired     Ams      Bms      min     max     +   proc%  total%')
    for k,*_ in CASES:
        for arm in PAIRS:
            noise=max(1,*map(abs,result(data,k,'AA'+arm[-1])[:2]))
            x,y,g,a,b,lo,hi,wins=result(data,k,arm)
            cpu=result(data,k,arm,1)[2]
            total=result(data,k,arm,3)[2]
            decision='same' if arm[0]==arm[1] else 'gain' if min(x,y)>noise else 'loss' if max(x,y)<-noise else 'unclear'
            print(f'{k:<7} {arm} {x:+7.2f} {y:+7.2f} {g:+7.2f}  {a:7.3f} {b:7.3f} {lo:+7.2f} {hi:+7.2f} {wins:2}/12 {cpu:+7.2f} {total:+7.2f} {decision}')
    return checks
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    reference=None
    for path in sys.argv[1:]:
        checks=report(path)
        if reference is None:reference=checks
        assert checks==reference
