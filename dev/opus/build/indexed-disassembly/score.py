"""Offline replay of balanced single-image reading trials, no compiler required."""
from pathlib import Path
from statistics import median
import hashlib,json,sys

cases=['small','uniform','uneven']
def read(file):
    items=iter(json.loads(line) for line in file.read_text().splitlines())
    tag,label,cpu,version,sources=next(items)
    assert (tag,label,cpu)==('env',file.parent.name,4)
    rev=label.endswith('b')
    assert set(sources)=={'measure.py','fixture.py','readers.py'}
    for k,v in sources.items():
        assert v==hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
    tools=[next(items) for _ in range(4)]
    assert [s[1] for s in tools]==['nvcc','cuobjdump','nvdisasm','readelf']
    facts={}
    objects={}
    for case in (cases[::-1] if rev else cases):
        tag,k,stamp,n,length,totals,signature=next(items)
        assert (tag,k)==('base',case) and len(signature)==64 and length>0
        i=cases.index(case)
        assert (n,totals[2])==[(32,2048),(128,131072),(192,172032)][i]
        assert tuple(totals[:2])==[(11,11),(43,43),(64,64)][i] and totals[-1]>totals[2]
        objects[case]=stamp[1]
        volumes={'A':length}
        loads=[]
        for arm,num in [('B',1),('C',4)]:
            tag,c,workers,volume,parts=next(items)
            assert (tag,c,workers)==('match',case,num)
            assert len(parts)==num and sum(x[0] for x in parts)==n
            assert min(x[0] for x in parts)>0 and sum(x[1] for x in parts)==16*totals[-1]
            volumes[arm]=volume
            loads.append(parts)
        facts[case]=(volumes,signature,stamp[0],stamp[2],totals,loads)
    def verify(c,arm,call):
        code,elapsed,cost,size,h=call
        assert code==arm and min(elapsed,cost)>0
        assert facts[c][0][arm]==size and h==facts[c][1]
        return (elapsed/1e9,cost/1e9)
    controls=[]
    def noise(index):
        for case in (cases[::-1] if index^rev else cases):
            tag,i,c,plan,rows=next(items)
            assert (tag,i,c,plan)==('control',index,case,'BAAB' if index^rev else 'ABBA')
            assert len(rows)==4
            times=[verify(case,'A',r)[0] for r in rows]
            a,b=[sum(t for k,t in zip(plan,times) if k==mark) for mark in 'AB']
            controls.append(100*(1-b/a))
    noise(0)
    schedule=[(i,cases[(i+k)%3],p) for i,p in enumerate(['ABC','BCA','CAB','CBA','ACB','BAC']) for k in range(3)]
    if rev:schedule=[(i,c,p[::-1]) for i,c,p in reversed(schedule)]
    samples={case:[] for case in cases}
    for idx,case,order in schedule:
        tag,i,c,o,calls=next(items)
        assert (tag,i,c,o,len(calls))==('timed',idx,case,order,3)
        samples[case].append({arm:verify(case,arm,call) for arm,call in zip(order,calls)})
    noise(1)
    assert next(items)==['done',78] and next(items,None) is None
    print(label,'A/A wall %',*(f'{t:.3f}' for t in controls))
    return (facts,version,tools,sources),objects,controls,samples

def main(paths):
    assert [p.parent.name for p in paths]==['run02a','run02b']
    a,b=map(read,paths)
    assert a[0]==b[0]
    threshold=max(5,*map(abs,a[2]+b[2]))
    print('Wall threshold %',threshold)
    for case in cases:
        rows=a[3][case]+b[3][case]
        assert len(rows)==12
        print(case,'identical object across guests',a[1][case]==b[1][case])
        for j,metric in enumerate(('wall','cpu')):
            print(metric,'A/B/C s',*(f'{median(r[x][j] for r in rows):.4f}' for x in 'ABC'))
            for x,y in ('AC','AB','BC'):
                pct=[100*(1-r[y][j]/r[x][j]) for r in rows]
                cells=[median(pct[:6]),median(pct[6:])]
                result='descriptive' if j else 'pass' if min(cells)>threshold else 'loss' if max(cells)<-threshold else 'unclear'
                print(x+'->'+y,'%, guest medians, range, wins in 12',
                      *(f'{v:.3f}' for v in [median(pct),*cells,min(pct),max(pct)]),sum(v>0 for v in pct),result)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Leave assertions enabled')
    main(list(map(Path,sys.argv[1:])))
