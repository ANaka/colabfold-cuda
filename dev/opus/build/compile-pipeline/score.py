"""Replay all event traces and paired comparisons without launching tools."""
import hashlib,json,sys
from pathlib import Path
from statistics import median

cases=['four','eight','flat','late']
def check(call,n,arm,signature):
    tag,elapsed,cpu,total,whole_cpu,digest,events=call
    assert (tag,digest)==(arm,signature) and 0<elapsed<total and 0<cpu<whole_cpu
    assert [(p,i) for p,i,*_ in events]==[(0,i) for i in range(n)]+[(1,i) for i in range(1,n)]
    assert all(0<=sent<=start<finish<=elapsed for _,_,sent,start,finish in events)
    starts=events[:n]
    reads=events[n:]
    assert [x[2] for x in starts]==sorted(x[2] for x in starts)
    assert all(r[2]>=max(starts[-1][2],starts[r[1]][4]) for r in reads)
    last=max(x[-1] for x in starts)
    if arm=='A':assert min(x[2] for x in reads)>=last
    else:
        # A scan can be dispatched only when all compiles have been submitted.
        assert min(x[2] for x in reads)>=max(x[2] for x in starts)
    for index in (2,3):
        active=peak=0
        for _,delta in sorted(pair for e in events for pair in ((e[index],1),(e[4],-1))):
            active+=delta
            assert 0<=active<=4
            peak=max(peak,active)
        assert active==0 and peak==4
    return [x/1e9 for x in (elapsed,cpu,total,whole_cpu,last,elapsed-last,max(0,last-min(y[3] for y in reads)))]

def guest(path):
    rows=iter(json.loads(s) for s in path.read_text().splitlines())
    tag,label,n,version,sources=next(rows)
    rev=label.endswith('b')
    assert (tag,label,n)==('env',path.parent.name,4)
    assert set(sources)=={'schedule.py','fixture.py','measure.py'}
    for f,h in sources.items():
        assert h==hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
    tools=[next(rows) for _ in range(3)]
    assert [x[1] for x in tools]==['nvcc','cuobjdump','g++']
    inputs={}
    refs={}
    for name in cases:
        _,case,shapes,stamps=next(rows)
        assert name==case and len(shapes)==len(stamps)==(8 if case=='eight' else 4)
        assert all(len(s)==64 for s in stamps)
        inputs[case]=(shapes,stamps)
    for name in (cases[::-1] if rev else cases):
        tag,k,digests,ready=next(rows)
        shapes=inputs[name][0]
        assert (tag,k,len(ready),len(digests))==('ready',name,2,len(shapes))
        assert all(n==m and size>n*d and len(h)==64 for (n,size,h),(m,d) in zip(digests,shapes))
        refs[name]=hashlib.sha256(json.dumps(digests).encode()).hexdigest()
        for arm,call in zip(('BA' if rev else 'AB'),ready):
            check(call,len(shapes),arm,refs[name])
    blocks=[]
    for r in range(4):
        plan='BAAB' if (r%2)^rev else 'ABBA'
        for offset in range(4):
            name=cases[(r+rev+offset)%4]
            for pair in (['AB','AA'] if (r in (0,3))^rev else ['AA','AB']):
                tag,i,c,p,layout,calls=next(rows)
                assert (tag,i,c,p,layout,len(calls))==('timed',r,name,pair,plan,4)
                checked=[check(call,len(inputs[c][0]),pair[t=='B'],refs[c]) for t,call in zip(layout,calls)]
                means=[]
                for token in 'AB':
                    two=[row for mark,row in zip(layout,checked) if mark==token]
                    means.append([sum(xs)/2 for xs in zip(*two)])
                blocks.append((c,pair,label,plan,*means))
    assert next(rows)==['done',128] and next(rows,None) is None
    return (version,tools,sources,inputs,refs),blocks

def main(paths):
    assert [p.parent.name for p in paths]==['run01a','run01b']
    a,b=map(guest,paths)
    assert a[0]==b[0]
    print('128 scheduled builds per guest. All traces and signature maps passed.')
    for case in cases:
        print(case)
        for i,metric in enumerate(('schedule','cpu','total','total-cpu')):
            for p in ('AA','AB'):
                rows=[r for r in a[1]+b[1] if r[:2]==(case,p)]
                assert len(rows)==8
                pct=[100*(1-r[5][i]/r[4][i]) for r in rows]
                orders=[median(q for q,r in zip(pct,rows) if r[2:4]==(guest,plan))
                        for guest in ('run01a','run01b') for plan in ('ABBA','BAAB')]
                if p=='AA':
                    gate=max(5,*map(abs,orders))
                    noise=max(map(abs,orders))
                else:
                    result='pass' if min(orders)>gate else 'loss' if max(orders)<-gate else 'unclear'
                    print(metric,'A/B s, paired %, four cells, peak |AA| %, wins of 8',
                          *(f'{n:.4f}' for n in [median(r[4][i] for r in rows),median(r[5][i] for r in rows),
                                                  median(pct),*orders,noise]),sum(x>0 for x in pct),result)
        for offset in (4,5):
            print('AB'[offset-4],'s to last compile, s from last compile to final side, s first side to last compile',
                  *(f'{median(r[offset][i] for r in rows):.4f}' for i in [4,5,6]))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    main(list(map(Path,sys.argv[1:])))
