"""Focused check of a failed integer fixture in the generic compiler test suite. Never run outputs."""
from pathlib import Path
import concurrent.futures as cf
import hashlib,os,sys,subprocess as sp,runpy,tempfile,shutil,time,json,traceback

def emit(*args):print(json.dumps(args),flush=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def keep(slot):
    spdir=slot/'.sp'
    paths=sorted(q for q in spdir.rglob('*') if q.is_file() and not q.is_symlink())
    info={str(q.relative_to(spdir)):q.stat().st_size for q in paths}
    log={str(q.relative_to(spdir)):q.read_bytes()[-12288:].decode(errors='replace') for q in paths if q.suffix in ('.csv','.log','.inc','.syms')}
    return [info,log]
def run():
    assert __debug__ and os.cpu_count()==2
    label=Path("order.txt").read_text()
    emit("env",label,os.cpu_count(),{p.name:sha(p.read_bytes()) for p in sorted(Path('.').glob('*.py'))})
    api=runpy.run_path('verify-split.py')
    tool=runpy.run_path("warp-split.py")
    registered=tool['pins']['registered']
    with tempfile.TemporaryDirectory(prefix='warp-smoke-') as d:
        root=Path(d)
        for name in ('cublas','cublasLt'):
            target=root/('lib'+name+'.a')
            sp.run(['ar','rcs',target],check=True)
            assert target.stat().st_size==8 and not sp.check_output(['ar','t',target])
        os.environ['LIBRARY_PATH']=d+':'+os.environ.get('LIBRARY_PATH','')
        n=1 if label=='run30a' else 20
        count=0
        for i in range(n):
            trial=sp.run([sys.executable,'-IBS','measure.py','--child'],input=b'',capture_output=True,timeout=200)
            emit("result",i,trial.returncode,sha(trial.stdout),sha(trial.stderr),
                 trial.stdout.count(b'Compiled part '),trial.stdout.count(b'partition files match'))
            if trial.returncode:
                count+=1
                emit('failure',i,trial.stdout[-36000:].decode(errors='replace'),trial.stderr[-64000:].decode(errors='replace'))
                if count>=2:break
            else:
                assert trial.stdout.count(b'Compiled part ')==54
                assert trial.stdout.count(b'partition files match')==13
                assert trial.stdout.rstrip().endswith(b'host-only relink and replay passed.')
                assert b'C7512' not in trial.stderr+trial.stdout
        emit('done',i+1,count)

def child():
    api=runpy.run_path("verify-split.py")
    call=api['call']
    def inspect(*args,expected=True,log=None):
        try:
            return call(*args,expected=expected,log=log)
        except Exception:
            if '--slot' in args:
                slot=Path(args[args.index('--slot')+1])
                # Generated paths in this private guest, while the suite still owns its temporary tree.
                if slot.is_relative_to('/tmp') and slot.is_dir():
                    print('retained slot',slot,json.dumps(keep(slot)),file=sys.stderr,flush=True)
            raise
    api['test'].__globals__['call']=inspect
    api['test'](parallel=True)

if __name__=='__main__':
    if sys.argv[1:]==['--child']: child()
    else:run()
