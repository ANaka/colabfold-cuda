"""Time the exact linked resource and symbol check with fresh CUDA utility calls."""
import json,os,platform,resource,runpy,sys,time
from pathlib import Path
fixture=runpy.run_path('generate.py')
sha,emit,call,generate=(fixture[k] for k in ('sha','emit','call','generate'))
CASES=[('tiny',2,4,1),('two',2,192,1),('light',25,16,1),('many',25,192,1)]
ARMS='AB'
PAIRS=['AA1','AB1','AA2','AB2','AA4','AB4']
def inspect(fn,*args):
    return fn(*args,jobs=fn.jobs)
def check_all(scans,case,nf,n,u):
    exe,objects,expected,bound=case
    counts=n if isinstance(n,list) else [n]*nf
    correct=f'Checked {sum(counts)} linked kernels and a single definition of each overflow flag'
    for p, count in zip([exe]+objects,[sum(counts)]+counts):
        records=None
        for arm,fn in scans.items():
            rows=list(fn.__globals__['resource_table'](p).items())
            assert len(rows)==count
            assert len(set(v for k,v in rows))==u
            if records is None: records=rows
            assert records==rows,(arm,p)
        emit('report',str(p),len(records),len(set(v for k,v in records)),sha(json.dumps(records).encode()))
    for arm,fn in scans.items():
        result=fn.__globals__['log'].__self__
        result.clear()
        inspect(fn,*case)
        assert result==[correct]
        for args,msg in [
            ((exe,objects+[objects[0]],expected,bound),'Duplicate active kernel '),
            ((exe,objects,expected,bound+1),'Expected 3 flag pointer tables, saw 2'),
            ((exe,objects,{'add_one_x':sum(counts)+1},bound),'Wrong linked kernel count')]:
            try:inspect(fn,*args)
            except ValueError as e:
                if msg.endswith(' '): assert str(e).startswith(msg)
                else: assert str(e)==msg
            else: raise AssertionError('missing error')
        import subprocess
        try:inspect(fn,exe,objects[:1]+[Path('missing.o')]+objects[1:],expected,bound)
        except subprocess.CalledProcessError as exc:
            assert exc.returncode and exc.cmd==['cuobjdump','-res-usage','missing.o']
        else:raise AssertionError('missing object did not fail')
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
    inspect(fn,*case)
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
    for r in range(12):
        order='BAAB' if (r%2)^reverse else 'ABBA'
        i=(r//2+3*(r%2)+reverse)%len(names)
        for j,k in enumerate(names[i:]+names[:i]):
            start=(r//2+names.index(k)+3*(r%2)+reverse)%len(pairs)
            for arm in pairs[start:]+pairs[:start]:
                yield r,k,arm,order
def main():
    reverse=Path('order.txt').read_text().strip().endswith('b')
    versions={k:call(k,'--version').decode().splitlines()[-2:] for k in ('nvcc','cuobjdump')}
    emit('version',sys.version,platform.machine(),os.cpu_count(),versions,reverse)
    scans={}
    for arm in ARMS:
        script=Path(arm+'.py')
        emit('source',arm,sha(script.read_bytes()))
        for jobs in (1,2,4):
            fn=runpy.run_path(str(script))['inspect_linked']
            assert fn.__code__.co_argcount==5
            fn.jobs=jobs
            fn.__globals__['log']=[].append
            scans[arm+str(jobs)]=fn
    cases={}; expected={}
    for name,nf,n,u in CASES:
        cases[name]=generate(name,nf,n,u)
        expected[name]=check_all(scans,cases[name],nf,n,u)
        emit('passed',name,expected[name])
        if Path('order.txt').read_text().startswith('run00'):
            emit('smoke',name)
            return
    for r,k,arm,order in schedule(reverse):
        rows=[measure(scans[arm[int(tag=='B')]+arm[-1]],cases[k],expected[k]) for tag in order]
        emit('sample',r,k,arm,order,rows)
    import gc,tracemalloc
    for k in cases:
        for variant in ('A4','B4'):
            gc.collect()
            tracemalloc.start()
            measure(scans[variant],cases[k],expected[k])
            peak=tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            emit('peak',k,variant,peak)
    emit('verified',len(CASES)*len(PAIRS)*12*4)
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    main()
