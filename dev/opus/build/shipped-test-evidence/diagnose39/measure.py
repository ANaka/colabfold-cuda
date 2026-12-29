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
        tmp=root/'independent'
        src=tmp/'input'
        for name in ("af3/src", "cpp/featurise", "ef2/src", "af2/src", "plm"):
            f=src/name
            f.mkdir(parents=True)
            (f/"empty.h").write_text("#pragma once\n")
        (src/"cpp/featurise/standalone.cpp").write_text("int host_value(int a){return a+1;}\n")
        p=src/'af3/src'
        (p/"fp8_extra.cuh").write_text("#pragma once\n")
        (p/"fp8pair.cu").write_text('#include "fp8_extra.cuh"\nint unused_peer(int i){return i*5;}\n')
        try:
            emit('check',api['check_overlap_names'](tmp,src,registered))
        except Exception:
            for name in ('ordinary','renamed','cast'):emit('failed',name,keep(tmp/name))
            raise
        old=tmp/'renamed'
        known=registered(old/'.sp/stub.c')
        ref=tmp/'cast'
        emit('before',len(known),keep(ref))
        def attempt(slot):
            cmd=[sys.executable,'-B','warp-split.py','--src',src,'--parts','1','--jobs','2',
                 '--slot',slot,'--previous',old,'--overlap-front-end']
            trial=sp.run(cmd,capture_output=True,text=True,timeout=35)
            info=[slot.name,trial.returncode,trial.stdout,trial.stderr]
            if trial.returncode:return [*info,keep(slot)]
            assert "Assignment changed" in trial.stdout and (slot/'.sp/discarded').is_dir()
            assert registered(slot/'.sp/stub.c')==known
            assert all((slot/'.sp'/k).read_bytes()==(ref/'.sp'/k).read_bytes()
                      for k in ('part0.inc','part1.inc','part0.syms','part1.syms'))
            replay=sp.run([sys.executable,'-B','warp-split.py','--replay',slot],capture_output=True,text=True,timeout=35)
            if replay.returncode:return [*info,keep(slot),replay.stdout,replay.stderr]
            return sorted(p.name for p in (slot/'.sp/discarded').iterdir())
        count=2 if label=='run30a' else 128
        failures=0
        with cf.ThreadPoolExecutor(max_workers=2) as pool:
            for i in range(count):
                with tempfile.TemporaryDirectory(dir=tmp) as f:
                    rows=list(pool.map(attempt,[Path(f)/s for s in ('first','other')]))
                    for row in rows:
                        if row and any(type(k)!=str for k in row):
                            emit('failure',i,row)
                            failures+=1
                    emit('batch',i,[x if all(type(k)==str for k in x) else ['failure'] for x in rows])
                    if failures>=3:break
        emit('done',i+1,failures)
if __name__=='__main__':run()
