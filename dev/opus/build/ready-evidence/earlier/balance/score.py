"""Replay only the separate balanced follow-up, using stage29 for expected digests."""
from pathlib import Path
from statistics import median
import json,sys,hashlib

def verify(path,expected):
    label=path.parent.name
    flip=label.endswith('b')
    it=iter(map(json.loads,path.read_text().splitlines()))
    env=next(it)
    assert env[0]=='env' and env[2]==4
    assert env[3]['measure.py']==hashlib.sha256(Path(__file__).with_name('measure.py').read_bytes()).hexdigest()
    for k in ['slots.py','original.py','warp-split.py','warp-pins.py','warp-stage.py']:
        assert env[3][k]==expected[0][3][k]
    assert [next(it) for _ in range(6)]==expected[1:7]
    initial=next(it)
    assert initial[0]=='initial' and initial[1][3:]==expected[7][1][3:]
    def check(call,arm):
        assert call[0]==arm and min(call[1:4])>0 and call[4:6]==[0,4] and call[6:]==initial[1][5:]
        return call[1:4]
    for arm in ('BA' if flip else 'AB'):
        tag,key,call=next(it)
        assert (tag,key)==('check','balanced')
        check(call,arm)
    samples=[]
    for r in range(8):
        reverse=bool(r%2)^flip
        for pair in (['AA','AB'] if bool(r%4 in (0,3))^flip else ['AB','AA']):
            tag,key,i,p,order,rows=next(it)
            assert [tag,key,i,p,len(rows)]==['timed','balanced',r,pair,4]
            assert order==('BAAB' if reverse else 'ABBA')
            checks=[check(row,pair[idx=='B']) for idx,row in zip(order,rows)]
            x,y=[[sum(c)/2e9 for c in zip(*(row for pos,row in zip(order,checks) if pos==idx))] for idx in 'AB']
            samples.append((label,order,pair,x,y))
    assert next(it)==['ok',label] and next(it,None) is None
    return samples

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    seed,a,b=map(Path,sys.argv[1:])
    assert [p.parent.name for p in (a,b)]==['run01a','run01b']
    reference=list(map(json.loads,seed.read_text().splitlines()))
    pairs=verify(a,reference)+verify(b,reference)
    for idx,key in enumerate(('elapsed','cpu','replay')):
        pooled=[]
        for guest in ('run01a','run01b'):
            for order in ('ABBA','BAAB'):
                control=[]
                tests=[]
                for g,o,p,x,y in pairs:
                    if (g,o)!=(guest,order):continue
                    (control if p=='AA' else tests).append(100*(1-y[idx]/x[idx]))
                assert len(tests)==len(control)==4
                pooled.extend(tests)
                print(key,guest,order,'A/B %',*(round(q,4) for q in tests),'median',round(median(tests),4),
                      'max absolute A/A',round(max(map(abs,control)),4))
        print(key,'pooled paired median %',round(median(pooled),4))
