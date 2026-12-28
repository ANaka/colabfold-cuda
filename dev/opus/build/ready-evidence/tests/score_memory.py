"""Offline replay of descendant process memory samples."""
from pathlib import Path
from statistics import median
import json,sys

def main(path):
    raw=iter(map(json.loads,path.read_text().splitlines()))
    env=next(raw)
    assert env[0]=='env' and env[2]==4
    assert [next(raw)[1] for _ in range(5)]==['nvcc','cuobjdump','ar','nm','g++']
    assert next(raw)[0]=='source'
    digests=set()
    for case in ('three','seven','balanced'):
        groups={'A':[],'B':[]}
        for i,arm in enumerate('ABBABAAB'):
            tag,layout,pos,method,digest,events=next(raw)
            assert (tag,layout,pos,method)==('samples',case,i,arm)
            digests.add(digest)
            assert len(events)>30
            assert all(x[0]<y[0] for x,y in zip(events,events[1:]))
            assert all(r>=p>=0 and n==len(cmd) and not missing for t,r,p,n,missing,cmd in events)
            combined=sum('cuobjdump' in row[-1] and 'nvcc' in row[-1] for row in events)
            groups[arm].append([max(e[1] for e in events)/1024,max(e[2] for e in events)/1024,combined])
        print(case)
        for arm,v in groups.items():
            print(arm,'peak RSS MiB, PSS MiB, paired-process samples')
            for col in zip(*v):
                print(*(f'{x:.2f}' for x in col),'median',round(median(col),2))
    assert len(digests)==1 and next(raw)[0]=='ok' and next(raw,None) is None

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    main(Path(sys.argv[1]))
