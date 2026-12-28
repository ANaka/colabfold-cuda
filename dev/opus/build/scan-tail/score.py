"""From the evidence directory, replay saved records without the toolkit."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import json,runpy,sys

check=runpy.run_path('check_tail.py')['check']
api=runpy.run_path('measure.py')
layouts={'three':3,'seven':7,'balanced':3}
observations=defaultdict(list)
identities=set()
tools=set()


def analyze(records,n,arm):
    lines=['WARP_SCAN_TAIL '+json.dumps(q) for q in records]
    return check(lines,n,arm=='A')


def trace(rows):
    tag,size,sig=next(rows)
    assert tag=='disabled' and size==32
    identities.add(sig)
    for case in ('three','seven','serial','retry','discovery','ready','discard'):
        modified=set()
        for arm in 'AB':
            head=next(rows)
            assert head[:5]==['trace',case,arm,layouts.get(case,3),1 if case=='serial' else 4]
            n,jobs,t0,events=head[3:]
            msg=next(rows)
            assert msg[:3]==['report',case,arm]
            records=msg[-1]
            api['prove'](records,t0,events,case,n)
            expected=api['verify'](events,arm,jobs,n,case)
            settled=analyze(records,n,arm)[-1]
            end=settled['after_compiler_wrapper']
            good=next(rows)
            assert good[:4]==['check',case,arm,expected]
            if case=='discard':modified.add(good[-1])
            else:identities.add(good[-1])
            print('callbacks',case,arm,*expected,'attempts',len(records),
                  'last reused sides',settled['reused_sides'],'tail ms',round(end['elapsed_ns']/1e6,3))
        if case=='discard':assert len(modified)==1 and modified.isdisjoint(identities)


def sample(rows,label):
    for r in range(2):
        rev=bool(r)^label.endswith('b')
        order='BAAB' if rev else 'ABBA'
        for case in (reversed(layouts) if rev else layouts):
            n=layouts[case]
            for pos,arm in enumerate(order):
                msg=next(rows)
                assert msg[:6]==['sample',case,r,pos,arm,n]
                wall,row,sig=msg[6:]
                identities.add(sig)
                assert not row['ready']
                rec,=analyze([row],n,arm)
                data=rec['after_compiler_wrapper']
                x,y,z=(data[k] for k in ('elapsed_ns','active_ns','gap_ns'))
                b=rec['after_compile_callback']['elapsed_ns']
                assert 0<=b<=x<wall and x==y+z
                observations[case,arm].append([wall,x,y,z,b,rec['join_residual_ns']])


def replay(path):
    rows=iter(map(json.loads,path.read_text().splitlines()))
    env=next(rows)
    label=path.parent.name
    assert env[0]=='env' and env[2]==4
    for fname in ['measure.py','slots.py','observe.py']:
        assert env[3][fname]==api['sha'](Path(fname).read_bytes())
    tools.add((env[3]['original.py'],env[3]['warp-split.py']))
    assert [next(rows)[1] for _ in range(5)]==['nvcc','cuobjdump','ar','nm','g++']
    assert next(rows)[0]=='source'
    if label.startswith('run01'):sample(rows,label)
    else:trace(rows)
    assert next(rows)==['ok',label] and next(rows,None) is None


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    inputs=[Path(p) for p in sys.argv[1:]]
    assert len(inputs) in (1,3) and not inputs[0].parent.name.startswith('run01')
    if len(inputs)==3:assert [p.parent.name for p in inputs[1:]]==['run01a','run01b']
    for p in inputs:replay(p)
    assert len(identities)==len(tools)==1
    if observations:
        print('Medians in ms. Wall, elapsed tail, active, gaps, callback tail, join residual, zeros out of eight')
        for case in layouts:
            for arm in 'AB':
                data=observations[case,arm]
                assert len(data)==8
                print(case,arm,*(f'{median(c)/1e6:.3f}' for c in zip(*data)),sum(v[1]==0 for v in data))
