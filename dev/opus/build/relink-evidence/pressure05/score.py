"""Summarize sampled peaks including every sample, not wall-clock measurements."""
from pathlib import Path
from statistics import median
from collections import defaultdict
import hashlib,json,re,sys
def sha(b):return hashlib.sha256(b).hexdigest()
def read(path):
    rows=iter(map(json.loads,path.read_text().splitlines()))
    env=next(rows)
    assert env[0]=='env' and env[2]==4
    assert env[-1]['original.py']=='0528563f0716e08c50a1d523d4546faaf6c370b6f962bf015303e07e1fe3569d'
    assert env[-1]['warp-split.py']=='cb5e4b9c265b57eb68e5f94061be8af2c2cf3059561e4afbd926909278e26b0a'
    for k in ('measure.py','slots.py'):
        assert env[-1][k]==sha(Path(__file__).with_name(k).read_bytes())
    tools=[next(rows) for _ in range(5)]
    assert [r[1] for r in tools]==['nvcc','cuobjdump','ar','nm','g++']
    refs={}
    for case,n in [('mid',128),('wide',512),('small',32)]:
        r=next(rows)
        assert r[:3]==['base',case,n] and sum(r[-1][0])==n and r[-1][0][0]==n//4
        refs[case]=sha(json.dumps(r[-1],sort_keys=True).encode())
        if case=='mid':
            for stage in ('Device','Part 0'):
                for arm in 'AB':
                    assert next(rows)[:3]==['reject',stage,arm]
    for case in refs:
        p=defaultdict(list)
        for i,arm in enumerate('ABBABAAB'):
            tag,k,num,x,h,seq=next(rows)
            assert [tag,k,num,x,h]==['sample',case,i,arm,refs[case]]
            assert len(seq)>30 and all(a[0]<b[0] for a,b in zip(seq,seq[1:]))
            assert all(rss>=pss>=0 and len(names)==count and bad==0 for _,rss,pss,count,bad,names in seq)
            peak=max(seq,key=lambda z:z[2])
            print(case,i,arm,len(seq),'samples','peak PSS %.2f'% (peak[2]/1024),','.join(peak[-1]))
            p[arm].append([max(row[j] for row in seq)/1024 for j in (1,2)])
        for j,m in enumerate(['RSS','PSS']):
            a,b=([r[j] for r in p[key]] for key in 'AB')
            print('summary',case,m,'A/B median, delta MiB and %, A/B maxima',*(round(v,3) for v in [
                median(a),median(b),median(b)-median(a),100*(median(b)/median(a)-1),max(a),max(b)]))
        assert next(rows)[:2]==['unchanged',case]
    assert next(rows)==['ok',path.parent.name] and next(rows,None) is None
if __name__=='__main__':
    if not __debug__:raise ValueError('enable checks')
    read(Path(sys.argv[1]))
