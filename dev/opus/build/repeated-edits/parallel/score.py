"""Verify compiled fixture schedules, signatures and elapsed times without executing tools."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

cases=('pair','single','cold')
arms='MGQ'
layouts=['MGQ','GQM','QMG','QGM','MQG','GMQ']

def loop(path):
    inp=iter(json.loads(row) for row in path.read_text().splitlines())
    tools=[next(inp) for _ in range(5)]
    assert [row[1] for row in tools]==['g++','nvcc','nm','readelf','cuobjdump']
    tag,n,name,files,quota=next(inp)
    assert (tag,n,name)==('env',4,path.parent.name)
    print(name,'quota',quota)
    assert set(files)=={'measure.py','audit.py','shards.py','bench.py'}
    assert all(hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()==v for k,v in files.items())
    rev=name.endswith('b')
    saved={}
    refs={}
    hits={}
    prime={}
    def check(row,arm,case):
        label,edit,dirty,misses,nbytes,reused,host,sha,cost,workers=row
        assert (label,edit)==(arm,case) and host[:4]==[151]*4 and len(sha)==64
        assert len(cost)==5 and sum(cost[:4])==cost[4] and min(cost)>0
        assert nbytes>reused>=0 and host[-1]>nbytes
        i=arms.index(arm)
        expected=([26,27,30] if case=='original' else [25,1,4] if case=='pair' else [1]*3)[i]
        assert dirty==expected and misses==dirty+(case=='original')
        assert workers==[min(4,dirty),min(4,misses)]
        assert saved.setdefault((arm,case),row[:8])==row[:8]
        return tuple(t/1e9 for t in cost)
    for case in ('original',*cases):
        for arm in (arms[::-1] if rev else arms):
            tag,edit,mode,row,trace,direct=next(inp)
            assert (tag,edit,mode)==('prepared',case,arm)
            check(row,arm,case)
            assert refs.setdefault(case,(row[7],direct))==(row[7],direct)
            assert len(direct)==64 and len(trace)==[27,28,31][arms.index(arm)]
            assert sum(x[3] for x in trace)==151 and all(len(x[1])==64 for x in trace)
            assert row[4]==sum(x[0] for x in trace) and row[5]==sum(x[0] for x in trace if x[2])
            assert row[3]==sum(not x[2] for x in trace)
            if case=='original':
                prime[arm]={x[1] for x in trace}
            else:
                assert all(x[2]==(x[1] in prime[arm]) for x in trace)
                expected={'pair':[150,50,50],'single':[6,50,14],'cold':[6,4,4]}[case]
                assert sum(x[3] for x in trace if not x[2])==expected[arms.index(arm)]
            hits[arm,case]=(len(trace)-row[3],len(trace),row[5],row[4])
            if case=='original':
                print(name,arm,'initial setup',round(row[8][-1]*1e-9,4),'s')
    assert len(set(refs.values()))==4 and next(inp)==['checked',4]
    if name.startswith('run00'):
        assert next(inp,None) is None
        print(hits)
        return
    controls=[]
    def noise(index):
        for case in cases:
            tag,k,edit,order,rows=next(inp)
            assert (tag,k,edit,order)==('noise',index,case,'BAAB' if index^rev else 'ABBA')
            assert len(rows)==4
            times=[check(row,'M',case)[-1] for row in rows]
            a,b=(sum(t for t,o in zip(times,order) if o==mark) for mark in 'AB')
            controls.append(100*(1-b/a))
    noise(0)
    trials={c:[] for c in cases}
    schedule=[(r,cases[(r+j)%3],plan) for r,plan in enumerate(layouts) for j in range(3)]
    if rev:schedule=[(r,c,p[::-1]) for r,c,p in reversed(schedule)]
    for idx,case,plan in schedule:
        tag,k,edit,order,rows=next(inp)
        assert (tag,k,edit,order)==('timed',idx,case,plan)
        assert len(rows)==3
        data={arm:check(metrics,arm,case) for arm,metrics in zip(plan,rows)}
        trials[case].append(data)
    noise(1)
    assert next(inp)==['done',78] and next(inp,None) is None
    print(name,'controls',*(f'{x:.4f}' for x in controls))
    return trials,controls,(files,tools,refs,hits)

def main(paths):
    if len(paths)==1 and paths[0].parent.name.startswith('run00'):
        return loop(paths[0])
    assert [p.parent.name for p in paths]==['run01a','run01b']
    a,b=map(loop,paths)
    assert a[2]==b[2]
    threshold=max(5,*map(abs,a[1]+b[1]))
    print('gate %',round(threshold,4))
    for case in cases:
        print(case,'staging,compile,link,audit,total median s and image hit count, total, hit bytes, all bytes')
        combined=a[0][case]+b[0][case]
        assert len(combined)==12
        for arm in arms:
            print(arm,*(f'{median(d[arm][i] for d in combined):.5f}' for i in range(5)),a[2][-1][arm,case])
        for start,finish in ('MG','MQ','GQ'):
            diffs=[100*(1-d[finish][-1]/d[start][-1]) for d in combined]
            cells=[median(diffs[:6]),median(diffs[6:])]
            result='faster' if min(cells)>threshold else 'slower' if max(cells)<-threshold else 'unclear'
            print(start+' to '+finish,'paired %, both guest medians, min, max, wins of 12',
                  *(f'{x:.3f}' for x in [median(diffs),*cells,min(diffs),max(diffs)]),
                  sum(x>0 for x in diffs),result)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    main(list(map(Path,sys.argv[1:])))
