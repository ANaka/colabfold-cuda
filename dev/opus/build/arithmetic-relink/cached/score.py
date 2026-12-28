"""Recompute the predeclared compiler comparisons directly from the JSONL logs."""
from pathlib import Path
import hashlib,json,sys
from statistics import median

HERE=Path(__file__).resolve().parent

def check(path):
    rows=iter(map(json.loads,Path(path).read_text().splitlines()))
    for name in ('g++','nvcc','nm','readelf','cuobjdump'):
        assert next(rows)[:2]==['version',name]
    _,n,pick,rev,cpus,scripts=next(rows)
    assert (n,pick,cpus)==(118,41,1) and type(rev) is bool
    assert set(scripts)=={'measure.py','audit.py','bench.py'}
    for p,h in scripts.items():
        assert h==hashlib.sha256((HERE/p).read_bytes()).hexdigest()
    _,sources=next(rows)
    assert set(sources)=={'full.cu','base.cu','full.cpp','base.cpp','add.cu'}
    for f in sources.values(): assert len(f)==64
    tag,created,size,hash0=next(rows)
    assert tag=='cache' and min(size,created)>0 and len(hash0)==64
    sig={}
    sizes=[]
    for key in ('base','full','reuse','reuse'):
        if key=='full':
            old=[next(rows),next(rows)]
            assert all(t[0]=='retained' and len(t[2])==64 for t in old)
            assert sorted(t[-1] for t in old)==[0,n]
            mark,duration=next(rows)
            assert mark=='prime' and duration>0
            print('Cache retained',sum(t[1] for t in old),'binary bytes in',round(duration/1e6,3),'ms')
        x=next(rows)
        assert x[0]==key
        if key=='reuse': assert x[1]==(['base','add'] if len(sizes)==2 else ['add','base'])
        counts,h=x[-2:]
        assert counts[:4]==[n]+[n+(key=='reuse')]*3 and counts[5]>0
        assert len(h)==64 and sig.setdefault(key,h)==h
        sizes.append(counts[5])
    assert len(set(sig.values()))==3
    for key in ['stale','setup','launch']:
        assert next(rows)==['caught',key,'wrong table' if key=='stale' else 'entry mismatch']
    checks={}
    for r in range(4):
        order=['ABBA','BAAB'][(r+rev)%2]
        for name in (('reuse','full') if rev else ('full','reuse')):
            for probe in (('AA','AB') if (r%4 in (0,3))^rev else ('AB','AA')):
                kind,idx,image,pair,how,vals=next(rows)
                assert (kind,idx,image,pair,how)==('validation',r,name,probe,order)
                assert len(vals)==4 and min(vals)>0
                x,y=[sum(t for slot,t in zip(how,vals) if slot==marker)/2e6 for marker in 'AB']
                checks.setdefault((name,pair),[]).append((how,x,y,100*(1-y/x)))
    for name in ('full','reuse'):
        for pair in ('AA','AB'):
            pts=checks[name,pair]
            medians=[median(r[col] for r in pts) for col in [1,2,3]]
            orders=[median(r[-1] for r in pts if r[0]==o) for o in ('ABBA','BAAB')]
            if pair=='AA': gate=max(1,*map(abs,orders))
            print(name,pair,'fixed',*[round(x,3) for x in medians+orders+[gate]],'control' if pair=='AA' else 'pass' if min(orders)>gate else 'unclear')
    data=[]
    for i in range(8):
        first=(i%4 in (0,3))^rev
        for which in (['AA','AB'] if first else ['AB','AA']):
            tag,r,pair,order,calls=next(rows)
            assert (tag,r,pair,order)==('sample',i,which,['ABBA','BAAB'][(i+rev)%2])
            assert len(calls)==4
            for slot,call in zip(order,calls):
                inc=which=='AB' and slot=='B'
                assert len(call)==7 and sum(call[:4])==call[4] and min(call[:5])>0
                assert call[-1]==sig['reuse' if inc else 'full']
                assert call[5]==sizes[2+int(rev) if inc else 1]
            data.append((pair,order,calls))
    assert next(rows)==['verified',64] and next(rows,None) is None
    print(path,'cache',size,'bytes',round(created/1e6,3),'ms','images',sizes)
    print('phase   arm     A ms     B ms     ABBA     BAAB    saved      min      max   gate')
    for col,label in enumerate(['cuda','host','link','check','total','build']):
        for pair in ('AA','AB'):
            q=[]
            for key,order,items in data:
                if key!=pair: continue
                a,b=[sum((v[col] if col<5 else sum(v[:3])) for slot,v in zip(order,items) if slot==mark)/2e6 for mark in 'AB']
                q.append((order,a,b,100*(1-b/a)))
            orders=[median(row[3] for row in q if row[0]==o) for o in ('ABBA','BAAB')]
            means=[median(row[i] for row in q) for i in [1,2]]
            vals=[row[3] for row in q]
            if pair=='AA': gate=max(1,*map(abs,orders))
            print(f"{label:7} {pair}",*(f"{z:8.2f}" for z in (*means,*orders,median(vals),min(vals),max(vals),gate)),
                  'control' if pair=='AA' else 'pass' if min(orders)>gate else 'loss' if max(orders)<-gate else 'unclear')
    return sources,sig

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    reference=None
    for f in sys.argv[1:]:
        x=check(f)
        if reference is not None:assert reference==x
        reference=x
