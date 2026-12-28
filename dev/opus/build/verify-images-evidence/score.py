"""Replay whole-suite comparisons and same-file checks."""
from pathlib import Path
from statistics import median
import hashlib,json,sys

def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]

def score(paths):
    expected={
        'run10a':('ABBA',('AA','AB')),
        'run10b':('BAAB',('AB','AA')),
        'run11a':('ABBA',('AB','AA')),
        'run11b':('BAAB',('AA','AB')),
    }
    inputs=None
    blocks=[]
    for path in paths:
        data=iter(read(path))
        env=next(data)
        label=env[1]
        assert env[0]=='env' and env[3]==3
        layout,pairs=expected.pop(label)
        tools=[next(data) for _ in range(6)]
        assert [x[1] for x in tools]==['g++','nvcc','cuobjdump','ar','objcopy','nm']
        tag,source=next(data)
        assert tag=='sources' and source['candidate.py']==source['verify-split.py']
        for text in ('original.py','candidate.py','measure.py'):
            local=Path(__file__).resolve().parent/text
            if local.is_file():
                assert source[text]==hashlib.sha256(local.read_bytes()).hexdigest()
        if inputs is None:inputs=(source,tools,env[2])
        assert inputs==(source,tools,env[2])
        for lib in ('cublas','cublasLt'):
            assert next(data)==['empty',lib,8]
        for pair in pairs:
            values=[]
            for pos,letter in enumerate(layout):
                tag,p,order,j,call=next(data)
                assert (tag,p,order,j)==('call',pair,layout,pos)
                assert call[0]==pair[int(letter=='B')] and min(call[1:3])>0 and call[3]==0
                assert all(len(h)==64 for h in call[4:6])
                assert call[6].endswith('host-only relink and replay passed.')
                values.append(call)
            times=[]
            for col in (1,2):
                a,b=[sum(v[col] for v,t in zip(values,layout) if t==mark)/2e9 for mark in 'AB']
                times.extend([a,b,100*(1-b/a)])
            print(label,pair,layout,*('%7.3f'%x for x in times))
            blocks.append((pair,layout,times))
        assert next(data)==['ok',8] and next(data,None) is None
    if expected:
        print('Partial only. Missing',*expected)
        return
    for name,index in (('wall',0),('cpu',3)):
        for pair in ('AA','AB'):
            rows=[(layout,t[index:index+3]) for p,layout,t in blocks if p==pair]
            a,b,z=[median(t[i] for _,t in rows) for i in range(3)]
            by_order=[median(t[2] for layout,t in rows if layout==o) for o in ('ABBA','BAAB')]
            if pair=='AA':gate=max(5,*map(abs,by_order))
            print(name,pair,'A/B s, saved %, ABBA %, BAAB %, gate %',
                  *('%7.3f'%x for x in [a,b,z,*by_order,gate]),
                  'control' if pair=='AA' else 'pass' if min(by_order)>gate else 'unclear')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Keep assertions enabled')
    score(sys.argv[1:])
