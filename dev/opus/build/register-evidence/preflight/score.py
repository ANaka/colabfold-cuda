"""Replay metadata preflight logs, no subprocess or target execution."""
from pathlib import Path
from statistics import median
import hashlib,json,sys

def trial(path):
    lines=iter(json.loads(l) for l in path.read_text().splitlines())
    name=path.parent.name
    rev=name.endswith('b')
    tag,label,ver,cpus,files=next(lines)
    assert (tag,label,cpus)==('env',name,1)
    assert set(files)=={'old.py','new.py','measure.py'}
    for f,h in files.items():
        p=Path(__file__).with_name(f)
        if p.is_file():assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    inputs={}
    for case,n,t in (('full',11585,0),('tail',11585,17),('small',512,17)):
        setup=next(lines)
        assert setup[:4]==['setup',case,n,t]
        assert all(size>0 and len(digest)==64 for size,digest in setup[4])
        assert all(len(h)==64 for h in setup[5:])
        inputs[case]=setup
    assert inputs['full'][4][1]==inputs['tail'][4][1]
    assert len({i[5] for i in inputs.values()})==3
    trials=[]
    for r in range(4):
        order='BAAB' if (r%2)^rev else 'ABBA'
        for j in range(3):
            key=list(inputs)[(r+rev+j)%3]
            for pair in (('AA','AB') if (r in (0,3))^rev else ('AB','AA')):
                tag,i,k,kind,layout,calls=next(lines)
                assert (tag,i,k,kind,layout)==('timed',r,key,pair,order) and len(calls)==4
                for mark,c in zip(layout,calls):
                    assert c[0]==('new.py' if pair[mark=='B']=='B' else 'old.py')
                    assert min(c[1:3])>0 and c[3:]==inputs[key][5:]
                for index in (1,2):
                    a,b=[sum(c[index] for s,c in zip(layout,calls) if s==x)/2e6 for x in 'AB']
                    trials.append((key,pair,index,name,layout,a,b,100*(1-b/a)))
    assert next(lines)==['ok',96] and next(lines,None) is None
    return (ver,files,inputs),trials

def main(paths):
    assert [p.parent.name for p in paths]==['run01a','run01b']
    a,b=map(trial,paths)
    assert a[0]==b[0]
    print('A/B ms, median paired %, guest/order medians %, threshold %, wins of eight')
    for key in a[0][2]:
        for index in (1,2):
            for pair in ('AA','AB'):
                data=[t for t in a[1]+b[1] if t[:3]==(key,pair,index)]
                assert len(data)==8
                vals=[median(row[i] for row in data) for i in (5,6,7)]
                orders=[median(row[7] for row in data if row[3:5]==(guest,plan))
                        for guest in ('run01a','run01b') for plan in ('ABBA','BAAB')]
                if pair=='AA':gate=max(5,*(abs(t[-1]) for t in data))
                result='control' if pair=='AA' else 'pass' if min(orders)>gate and sum(t[-1]>0 for t in data)>=7 else 'unclear'
                print(key,('wall','cpu')[index-1],pair,*(f'{v:.3f}' for v in [*vals,*orders,gate]),
                      sum(row[-1]>0 for row in data),result)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    main(list(map(Path,sys.argv[1:])))
