"""Recompute the QT16 synthetic timing gates from four independently started processes."""
from pathlib import Path
from fractions import Fraction as F
import statistics, re, sys
GPU = 'NVIDIA H100 80GB HBM3'
MODES = ('no-pre', 'prefetch')
ARMS = ('control', 'grouped', 'same-build')
THRESHOLD = F('1.01')
median = statistics.median


def schedule(pre):
    for r in range(12):
        for test in ((1,2) if r%2==0 else (2,1)):
            reverse = (r%4 in (1,2)) != (test==2)
            order = (test,0,0,test) if reverse else (0,test,test,0)
            for slot, arm in enumerate(order):
                prefix = f'TIME pre={pre} round={r} test={test} slot={slot} use={arm} ms='
                yield prefix,(pre,test,r),arm,'BAAB' if reverse else 'ABBA'


def decode(text, order):
    assert order in (0,1)
    lines=iter(text.split('\n'))

    def take():
        line=next(lines,None)
        assert line is not None,'truncated log'
        return line

    header=take()
    assert re.fullmatch(r'QT16 n=1000 sms=132 l2=52428800 runtime=13000 driver=[1-9][0-9]*'
                        r' rounds=12 reps=16 gpu='+GPU+f' reversed={order}',header),header
    header=header.rsplit(' ',1)[0]
    hashes=set()
    for pre in (0,1):
        for arm in (0,1):
            m=re.fullmatch(f'CHECK pre={pre} arm={arm} outputs=7680000 gold=([0-9a-f]{{16}}),([0-9a-f]{{16}})',take())
            assert m and m[1]!=m[2]
            hashes.add(m.groups())
    assert len(hashes)==1
    result={}
    for pre in (order,1-order):
        for arm in (0,1,2):
            assert take()==f'GRAPH pre={pre} arm={arm} nodes=16 verified=2'
        pairs={}
        for prefix,key,arm,direction in schedule(pre):
            line=take()
            assert line.startswith(prefix),line
            ms=line[len(prefix):]
            assert re.fullmatch(r'[0-9]{1,3}\.[0-9]{9}',ms) and 0<F(ms)<1000
            groups=pairs.setdefault(key,([],[]))
            groups[int(arm!=0)].append(F(ms)*1000/16)
            if sum(map(len,groups))==4:
                assert key not in result and list(map(len,groups))==[2,2]
                a,b=[sum(v)/2 for v in groups]
                result[key]=(a,b,a-b,a/b,direction)
        assert take()==f'POST pre={pre} exact=3 inputs=2'
    assert take()=='PASS qt16 cases=2 timings=192' and take()=='' and next(lines,None) is None
    assert len(result)==48
    return (header,tuple(hashes)),result


def p95(vals):
    values=sorted(map(abs,vals))
    assert len(values)==48
    return values[45]


def fmt(x):
    return f'{float(x):.8f}'

def analyze(runs,report=True):
    assert len(runs)==4
    passed=[]
    for pre,label in enumerate(MODES):
        noise=p95(run[pre,2,r][2] for run in runs for r in range(12))
        if report:
            print(label,'same-build p95 µs',fmt(noise),'2x',fmt(2*noise))
        for test in (1,2):
            byproc=[[run[pre,test,r] for r in range(12)] for run in runs]
            pooled=sum(byproc,[])
            ratios=[median(v[3] for v in g) for g in byproc]
            times=[median(v[2] for v in g) for g in byproc]
            savings=median(times)
            order=[[v[2] for v in pooled if v[4]==o] for o in ('ABBA','BAAB')]
            alloc=[[v[2] for i in pair for v in byproc[i]] for pair in ((0,3),(1,2))]
            assert all(len(g)==24 for g in order+alloc)
            strata=list(map(median,order+alloc))
            passes=(median(ratios)>THRESHOLD and savings>2*noise and
                    sum(v>THRESHOLD for v in ratios)>=3 and min(strata)>0)
            if test==1:
                passed.append(passes)
            if report:
                print(ARMS[test],'median reference/test',*(fmt(median(v[i] for v in pooled)) for i in (0,1)),
                      'Δµs',fmt(savings),'ratio',fmt(median(ratios)),'proc',*map(fmt,ratios),
                      'ABBA/BAAB/alloc0/1 µs',*map(fmt,strata),
                      'wins',sum(v[2]>0 for v in pooled),'/48',
                      ('CONTROL' if test==2 else ('PASS' if passes else 'STOP')))
    assert len(passed)==2
    if report:
        print('Synthetic decision','ADVANCE' if all(passed) else 'STOP')
    return all(passed)



if __name__=='__main__':
    if not __debug__: raise SystemExit("Enable Python assertions")
    root=Path(__file__).resolve().parent/'raw'
    logs=[Path(x) for x in sys.argv[1:]] or [root/f'{k}.txt' for k in range(4)]
    assert len({q.resolve() for q in logs})==len(logs)==4
    rows=[f.read_text('ascii') for f in logs]
    assert len(set(rows))==4
    results=[decode(row,int(i in (1,2))) for i,row in enumerate(rows)]
    assert all(pre==results[0][0] for pre,_ in results)
    analyze([run for _,run in results])
