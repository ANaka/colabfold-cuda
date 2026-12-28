"""Time the exact linked resource and symbol check with fresh CUDA utility calls."""
import json,os,platform,resource,runpy,sys,time
from pathlib import Path
fixture=runpy.run_path('generate.py')
sha,emit,call,generate=(fixture[k] for k in ('sha','emit','call','generate'))
CASES=[('r192',4,192,24),('r512',4,512,64),('large',1,3072,384),('unique',1,512,512),('tiny',2,4,4),('legacy',1,5221,892)]
ARMS='ACEQ'
PAIRS=['AA','AC','AE','AQ','CC','CQ','EE','EQ']
def check_all(scans,case,nf,n,u):
    exe,objects,expected,bound=case
    correct=f'Checked {nf*n} linked kernels and a single definition of each overflow flag'
    for p in [exe]+objects:
        records=None
        for arm,fn in scans.items():
            rows=list(fn.__globals__['resource_table'](p).items())
            assert len(rows)==(nf*n if p==exe else n)
            assert len(set(v for k,v in rows))==u
            if records is None: records=rows
            assert records==rows,(arm,p)
        emit('report',str(p),len(records),len(set(v for k,v in records)),sha(json.dumps(records).encode()))
    for arm,fn in scans.items():
        result=fn.__globals__['log'].__self__
        result.clear()
        fn(*case)
        assert result==[correct]
        for args,msg in [
            ((exe,objects+[objects[0]],expected,bound),'Duplicate active kernel '),
            ((exe,objects,expected,bound+1),'Expected 3 flag pointer tables, saw 2'),
            ((exe,objects,{'add_one_x':n*nf+1},bound),'Wrong linked kernel count')]:
            try:fn(*args)
            except ValueError as e:
                if msg.endswith(' '): assert str(e).startswith(msg)
                else: assert str(e)==msg
            else: raise AssertionError('missing error')
        assert result==[correct]
        result.clear()
    return correct
def usage():
    t=resource.getrusage(resource.RUSAGE_CHILDREN)
    return t.ru_utime+t.ru_stime
def measure(fn,case,expected):
    result=fn.__globals__['log'].__self__
    w=usage()
    c=time.process_time_ns()
    t=time.perf_counter_ns()
    fn(*case)
    t=time.perf_counter_ns()-t
    c=time.process_time_ns()-c
    w=round((usage()-w)*1e9)
    assert result==[expected]
    result.clear()
    return t,c,w
def schedule(reverse):
    names=[row[0] for row in CASES]
    pairs=PAIRS
    if reverse:names,pairs=names[::-1],pairs[::-1]
    for r in range(16):
        order='BAAB' if (r%2)^reverse else 'ABBA'
        i=(r//2+3*(r%2)+reverse)%len(names)
        for j,k in enumerate(names[i:]+names[:i]):
            start=(r//2+4*j+3*(r%2)+reverse)%len(pairs)
            for arm in pairs[start:]+pairs[:start]:
                yield r,k,arm,order
def main():
    reverse=Path('order.txt').read_text().strip().endswith('b')
    versions={k:call(k,'--version').decode().splitlines()[-2:] for k in ('ptxas','nvlink','cuobjdump')}
    emit('version',sys.version,platform.machine(),os.cpu_count(),versions,reverse)
    scans={}
    for arm in ARMS:
        script=Path(arm+'.py')
        emit('source',arm,sha(script.read_bytes()))
        scans[arm]=runpy.run_path(str(script))['inspect_linked']
        scans[arm].__globals__['log']=[].append
    cases={}; expected={}
    for name,nf,n,u in CASES:
        cases[name]=generate(name,nf,n,u)
        expected[name]=check_all(scans,cases[name],nf,n,u)
        emit('passed',name,expected[name])
    for r,k,arm,order in schedule(reverse):
        rows=[measure(scans[arm[int(tag=='B')]],cases[k],expected[k]) for tag in order]
        emit('sample',r,k,arm,order,rows)
    emit('verified',len(CASES)*len(PAIRS)*16*4)
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    main()
