"""End-to-end test of two complete versions of the synthetic compiler suite."""
from pathlib import Path
import hashlib,json,os,resource,shutil,subprocess as sp,sys,tempfile,time
def emit(*row):
    print(json.dumps(row),flush=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def run(*args):
    return sp.check_output(args,text=True,stdin=sp.DEVNULL,timeout=45)

# Full power set with the opt-in option plus serial controls
cases=json.loads(Path('orders.json').read_text())['cases']
groups=[(k,True) for k in cases]+[(k,False)for k in ('stock','DPC')]

def main():
    assert os.cpu_count()==4 and Path('order.txt').read_text()=='run00a'
    emit('env',sys.version,os.cpu_count())
    for cmd in ['g++','nvcc','cuobjdump','ar','objcopy','nm']:
        emit('tool',cmd,run(cmd,'--version').splitlines()[:4])
    with tempfile.TemporaryDirectory() as td:
        for name in ('cublas','cublasLt'):
            target=Path(td)/('lib'+name+'.a')
            run('ar','rcs',str(target))
            assert target.stat().st_size==8 and not run('ar','t',str(target))
        os.environ['LIBRARY_PATH']=td+':'+os.environ.get('LIBRARY_PATH','')
        for key,parallel in groups:
            name=key+('-parallel' if parallel else '-serial')
            path=Path(td)/name
            path.mkdir()
            files=cases[key]['files']
            for k,src in files.items():
                shutil.copyfile(src,path/k)
            hashes={k:digest((path/k).read_bytes()) for k in files}
            args=[sys.executable,'-IBS','verify-split.py']
            if parallel:args.append('--parallel')
            r=sp.run(args,cwd=path,capture_output=True,text=True,timeout=180,stdin=sp.DEVNULL)
            emit('suite',name,hashes,parallel,r.returncode,r.stdout,r.stderr)
            r.check_returncode()
            assert 'C7512' not in r.stdout+r.stderr and r.stdout.strip().endswith('host-only relink and replay passed.')
            assert r.stdout.count('Compiled part ')==54 and r.stdout.count('partition files match')==13
    emit('ok',len(groups))
if __name__=='__main__':
    if not __debug__:raise ValueError('keep assertions on')
    main()
