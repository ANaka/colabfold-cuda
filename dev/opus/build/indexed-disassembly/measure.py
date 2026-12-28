"""Paired inspection of self-generated arithmetic objects only, no execution."""
import runpy,json,sys,time,os,resource,hashlib,subprocess as sp
from pathlib import Path
fixture=runpy.run_path('fixture.py')['fixture']
read=runpy.run_path('readers.py')['read']

def emit(*row):
    print(json.dumps(row),flush=True)
def cpu():
    return sum(r.ru_utime+r.ru_stime for r in [resource.getrusage(resource.RUSAGE_SELF),
                                                resource.getrusage(resource.RUSAGE_CHILDREN)])
def sha(data):
    return hashlib.sha256(data).hexdigest()

def sample(case,arm):
    path,names,ref,tag=fixtures[case]
    workers={'A':0,'B':1,'C':4}[arm]
    c=cpu()
    t=time.monotonic_ns()
    results,volume=read(path,names,workers,True)
    measured=sha(json.dumps(results,sort_keys=True).encode())
    assert results==ref and measured==tag
    elapsed=time.monotonic_ns()-t
    cost=round((cpu()-c)*1e9)
    return [arm,elapsed,cost,volume,measured]

def noise(idx):
    plan='BAAB' if idx^rev else 'ABBA'
    for case in (cases[::-1] if idx^rev else cases):
        emit('control',idx,case,plan,[sample(case,'A') for _ in plan])

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Leave assertions enabled')
    assert len(os.sched_getaffinity(0))==os.cpu_count()==4
    label=Path('order.txt').read_text().strip()
    rev=label.endswith('b')
    emit('env',label,os.cpu_count(),sys.version,{f:sha(Path(f).read_bytes()) for f in ('measure.py','fixture.py','readers.py')})
    for tool in ('nvcc','cuobjdump','nvdisasm','readelf'):
        emit('tool',tool,sp.check_output([tool,'--version'],text=True).splitlines()[:4])
    fixtures={}
    cases=['small','uniform','uneven']
    for case in (cases[::-1] if rev else cases):
        path,names,stamp=fixture(case)
        base,volume=read(path,names,0,True)
        assert all(base[k][2]==n for k,n in names.items())
        assert all(base[k][3]>n for k,n in names.items())
        totals=[sum(x[i] for x in base.values()) for i in range(4)]
        tag=sha(json.dumps(base,sort_keys=True).encode())
        emit('base',case,stamp,len(base),volume,totals,tag)
        for readers in (1,4):
            details=[]
            other,size=read(path,names,readers,True,details)
            assert other==base
            emit('match',case,readers,size,details)
        fixtures[case]=(path,names,base,tag)
    if not label.startswith('run00'):
        noise(0)
        tasks=[]
        for r,order in enumerate(('ABC','BCA','CAB','CBA','ACB','BAC')):
            offset=r%3
            for case in cases[offset:]+cases[:offset]:
                tasks.append((r,case,order))
        if rev:
            tasks=[(r,c,o[::-1]) for r,c,o in reversed(tasks)]
        for r,c,o in tasks:
            emit('timed',r,c,o,[sample(c,arm) for arm in o])
        noise(1)
        emit('done',78)
    else:emit('checked',3)
