"""Offline replay of descendant process memory samples."""
from pathlib import Path
from statistics import median
import json,sys,hashlib

def main(path):
    raw=iter(map(json.loads,path.read_text().splitlines()))
    env=next(raw)
    assert env[0]=='env' and env[2]==4
    for script in ['measure.py','slots.py']:
        assert env[3][script]==hashlib.sha256(Path(__file__).with_name(script).read_bytes()).hexdigest()
    assert env[3]['warp-split.py']=='cf852c932207b2dd521f685b2a5e9f6604ae55da159ef47589e8bec159ecee79'
    assert env[3]['original.py']=='0528563f0716e08c50a1d523d4546faaf6c370b6f962bf015303e07e1fe3569d'
    assert [next(raw)[1] for _ in range(5)]==['nvcc','cuobjdump','ar','nm','g++']
    assert next(raw)[0]=='source'
    digests=set()
    for case in ('three','seven','balanced'):
        groups={'A':[],'B':[]}
        gaps=[]
        for i,arm in enumerate('ABBABAAB'):
            tag,layout,pos,method,digest,events=next(raw)
            assert (tag,layout,pos,method)==('samples',case,i,arm)
            digests.add(digest)
            assert len(events)>30
            assert all(x[0]<y[0] for x,y in zip(events,events[1:]))
            assert all(r>=p>=0 and n==len(cmd) and not missing for t,r,p,n,missing,cmd in events)
            gaps.extend((y[0]-x[0])/1e6 for x,y in zip(events,events[1:]))
            combined=sum('cuobjdump' in row[-1] and 'nvcc' in row[-1] for row in events)
            groups[arm].append([max(e[1] for e in events)/1024,max(e[2] for e in events)/1024,combined])
        print(case,"gaps median and maximum ms",round(median(gaps),2),round(max(gaps),2))
        for arm,v in groups.items():
            print(arm,'peak RSS MiB, PSS MiB, paired-process samples')
            for col in zip(*v):
                print(*(f'{x:.2f}' for x in col),'median',round(median(col),2))
    assert len(digests)==1 and next(raw)[0]=='ok' and next(raw,None) is None

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    main(Path(sys.argv[1]))
