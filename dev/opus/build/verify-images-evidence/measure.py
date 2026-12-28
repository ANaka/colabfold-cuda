"""End-to-end test of two complete versions of the synthetic compiler suite."""
from pathlib import Path
import hashlib,json,os,resource,shutil,subprocess as sp,sys,tempfile,time
def emit(*row):
    print(json.dumps(row),flush=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def run(*args):
    return sp.check_output(args,text=True,stdin=sp.DEVNULL,timeout=45)
def cpu():
    used=resource.getrusage(resource.RUSAGE_CHILDREN)
    return used.ru_utime+used.ru_stime
def run_suite(which):
    script=Path('original.py' if which=='A' else 'candidate.py')
    cmd=[sys.executable,'-IBS',str(script)]
    before=cpu()
    start=time.monotonic_ns()
    result=sp.run(cmd,stdin=sp.DEVNULL,capture_output=True,timeout=150)
    elapsed=time.monotonic_ns()-start
    cpu_ns=round((cpu()-before)*1e9)
    if result.returncode:
        print(result.stdout[-900:],result.stderr[-2000:],file=sys.stderr)
        result.check_returncode()
    last=result.stdout.strip().splitlines()[-1].decode()
    assert 'host-only relink and replay passed' in last,last
    return [which,elapsed,cpu_ns,result.returncode,digest(result.stdout),digest(result.stderr),last]
def main():
    label=Path('order.txt').read_text()
    spec={'run10a':('ABBA',['AA','AB']), 'run10b':('BAAB',['AB','AA']),
          'run11a':('ABBA',['AB','AA']), 'run11b':('BAAB',['AA','AB'])}
    order,pairs=spec[label]
    assert os.cpu_count()==3 and Path('candidate.py').read_bytes()==Path('verify-split.py').read_bytes()
    emit('env',label,sys.version,os.cpu_count(),shutil.disk_usage('/tmp').free)
    for cmd in ['g++','nvcc','cuobjdump','ar','objcopy','nm']:
        emit('tool',cmd,run(cmd,'--version').splitlines()[:4])
    emit('sources',{p.name:digest(p.read_bytes()) for p in sorted(Path.cwd().glob('*.py'))})
    with tempfile.TemporaryDirectory() as td:
        for name in ('cublas','cublasLt'):
            target=Path(td)/('lib'+name+'.a')
            run('ar','rcs',str(target))
            assert not run('ar','t',str(target))
            emit('empty',name,target.stat().st_size)
        os.environ['LIBRARY_PATH']=td+':'+os.environ.get('LIBRARY_PATH','')
        for pair in pairs:
            for i,token in enumerate(order):
                emit('call',pair,order,i,run_suite(pair[int(token=='B')]))
    emit('ok',8)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    main()
