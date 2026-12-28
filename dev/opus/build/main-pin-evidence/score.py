"""Replay the two old-seed / reviewed-seed trials. No compiler is invoked."""
import hashlib
import json
from pathlib import Path
from statistics import median
import re
import sys

def replay(path):
    rows=iter(json.loads(x) for x in path.read_text().splitlines())
    label=path.parent.name
    rev=label.endswith('b')
    env=next(rows)
    assert env[0]=='env' and env[2]==4 and env[3]['measure.py']==hashlib.sha256(Path(__file__).with_name('measure.py').read_bytes()).hexdigest()
    tools=[next(rows) for _ in range(5)]
    assert [t[1] for t in tools]==['nvcc','cuobjdump','ar','nm','g++']
    base_source=next(rows)
    assert base_source[:2]==['source',40]
    tag,initial=next(rows)
    assert tag=='initial' and initial[2:4]==[1,8]
    tag,prior,report,rns,hns,stamp=next(rows)
    assert tag=='report' and prior[2:4]==[0,4] and min(rns,hns)>0 and len(stamp)==64
    dropped=report['no_direct_marker']
    assert report==dict(active=56,direct=40,unmatched=1,no_direct_marker=sorted(set(dropped)))
    assert len(dropped)==16 and {int(re.search(r'demoILi(\d+)E',x)[1]) for x in dropped}==set(range(40,56))
    assert initial[6]==prior[6] and initial[7]!=prior[7]
    source={}
    evidence={}
    def check(n,arm,m):
        assert len(m)==8 and min(m[:2])>0
        retry=int(n==56 and arm=='B')
        assert m[2]==retry and m[3]==4*(1+retry)
        template=initial if arm=='B' and n==40 else prior
        assert m[4]==template[4] and m[7]==template[7]
        assert min(m[4])>0 and len(m[4])==4 and sum(m[4])==128
        assert all(len(h)==64 for h in m[6:])
        assert m[4][0]==(n if arm=='B' else 56)
        assert len(m[5])==4 and min(m[5])>0
        if n==40:
            assert m[6]==initial[6] and m[5]==template[5]
        else:
            assert m[6]!=initial[6]
        assert evidence.setdefault((n,arm),m[2:])==m[2:]
    for n in (40,56):
        tag,x,src=next(rows)
        assert tag=='source' and x==n and (src==base_source[2])==(n==40)
        source[n]=src
        for arm in ('BA' if rev else 'AB'):
            tag,k,m,info=next(rows)
            assert (tag,k,m)==('reference',n,arm)
            check(n,arm,info)
    for n in source:
        assert evidence[n,'A'][-2]==evidence[n,'B'][-2]
    assert evidence[56,'A'][2:]==evidence[56,'B'][2:]
    print(label,'JSON report, hints command s',round(rns/1e9,4),round(hns/1e9,4))
    if label.startswith('run00'):
        assert next(rows)==['ok',label] and next(rows,None) is None
        return
    blocks=[]
    for r in range(4):
        plan='BAAB' if (r%2)^rev else 'ABBA'
        for edit in ([56,40] if (r%2)^rev else [40,56]):
            for pair in (['AB','AA'] if (r in (0,3))^rev else ['AA','AB']):
                tag,n,i,p,layout,data=next(rows)
                assert (tag,n,i,p,layout)==('timed',edit,r,pair,plan) and len(data)==4
                for token,m in zip(layout,data):
                    check(n,pair[token=='B'],m)
                a,b=[sum(m[0] for m,t in zip(data,layout) if t==position)/2e9 for position in 'AB']
                blocks.append((n,pair,label,layout,a,b,100*(1-b/a)))
    assert next(rows)==['ok',label] and next(rows,None) is None
    return blocks,(env,tools,report,source,evidence),hns/1e9

def main(paths):
    if len(paths)==1 and paths[0].parent.name.startswith('run00'):
        return replay(paths[0])
    assert [p.parent.name for p in paths]==['run01a','run01b']
    a,b=map(replay,paths)
    assert a[1]==b[1]
    print('Guest/order cells are 01a ABBA, 01a BAAB, 01b ABBA, 01b BAAB.')
    for edit in (40,56):
        for pair in ('AA','AB'):
            rows=[x for x in a[0]+b[0] if x[:2]==(edit,pair)]
            assert len(rows)==8
            cells=[median(x[-1] for x in rows if x[2:4]==(g,p)) for g in ('run01a','run01b') for p in ('ABBA','BAAB')]
            ma,mb,pct=[median(x[i] for x in rows) for i in (4,5,6)]
            if pair=='AA':
                limit=max(5,*map(abs,cells))
            label='control' if pair=='AA' else 'faster' if min(cells)>limit else 'slower' if max(cells)<-limit else 'unclear'
            print(edit,pair,'A / B median s, paired %, cell medians %, gate %, wins of 8',
                  *(f'{n:.4f}' for n in [ma,mb,pct,*cells,limit]),sum(x[-1]>0 for x in rows),label)
            if pair=='AB':
                for g,record in zip(('run01a','run01b'),(a,b)):
                    delta=median(x[4]-x[5] for x in rows if x[2]==g)
                    print(g,'saved s',round(delta,4),'less once-only hint cost',round(delta-record[-1],4))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    main(list(map(Path,sys.argv[1:])))
