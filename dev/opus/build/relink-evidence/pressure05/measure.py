"""Compile and inspect arithmetic-only relinks. Never run the generated outputs."""
from pathlib import Path
import time
import hashlib, json, os, re, resource, runpy, subprocess as sp, sys, tempfile
api = runpy.run_path('slots.py')
emit, sha, call, source, inspect, snapshots, fingerprint = (api[k] for k in ('emit','sha','call','source','inspect','snapshots','fingerprint'))
py=[sys.executable,'-IBS']
tools={'A':'original.py','B':'warp-split.py'}
cases={'mid':(128,96),'wide':(512,32),'small':(32,8)}
def cpu():
    z=resource.getrusage(resource.RUSAGE_CHILDREN)
    return round((z.ru_utime+z.ru_stime)*1e9)

def check(p, n, driver, *, fresh):
    folder=p/'.sp'
    meta=['p0.ptx.sha256','p0.gpu.sha256','af3.complete.gpu.sha256','af3.complete.ptx.sha256']
    stamps=[(folder/name).read_text().strip() for name in meta]
    assert all(re.fullmatch(r'[0-9a-f]{64}',d) for d in stamps)
    inventory=[set((folder/f'part{k}.syms').read_text().split()) for k in range(4)]
    rows=inspect(p,n)
    assert all(inventory) and set.union(*inventory)==set(rows) and sum(map(len,inventory))==n
    assert set((p/'.sp-pin').read_text().split())==inventory[0]
    assert {rows[k][0] for k in inventory[0]}==set(range(n//4))
    gl=[(folder/f'p{i}.gl').read_text().splitlines() for i in range(1,4)]
    assert all(lines==[f'#functions {len(o)}','#owners-sha256 '+sha('\n'.join(sorted(o)).encode())] for lines,o in zip(gl,inventory[1:]))
    obj=[sha((folder/f'p{i}.o').read_bytes()) for i in range(1,4)]
    assignments=[sha((folder/f'part{k}.{e}').read_bytes()) for k in range(4) for e in ('inc','syms')]
    nm,_=call('nm',p/'cf-af3-sp')
    assert len(re.findall(r'(?m)^[\da-f]+ T after_host_edit$',nm))==int(fresh)
    assert all((folder/name).stat().st_size for name in ['stub.c','p0.stub.c'])
    if fresh:
        assert (folder/'host_relink').is_dir() and not (folder/'host_relink/tmp').exists()
        assert all((folder/f'host_{k}.log').is_file() for k in ('pre_host','cudafe_host','cicc','gxx'))
    out,replay_ns=call(*py,driver,'--replay',p)
    assert f'{n} template declarations' in out and '8 partition files match' in out
    result=[list(map(len,inventory)),sum(r[1] for r in rows.values()),fingerprint(rows),fingerprint([sorted(q) for q in inventory]),fingerprint(gl),fingerprint(assignments),obj,stamps]
    return result,replay_ns

def sample(pid):
    # Only processes started by this test. Follow each thread's children once.
    todo=[str(pid)]
    seen=set()
    rss=pss=procs=unavailable=0
    commands=[]
    while todo:
        pid=todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        place=Path('/proc')/pid
        try:
            exe=(place/'comm').read_text().strip()
            for thread in (place/'task').iterdir():
                try:
                    todo.extend((thread/'children').read_text().split())
                except (FileNotFoundError,ProcessLookupError):
                    pass
            data=(place/'smaps_rollup').read_text()
            metrics=dict(re.findall(r'^(Rss|Pss):\s+([0-9]+) kB',data,re.M))
            if set(metrics)!={'Rss','Pss'}:
                continue
            rss+=int(metrics['Rss'])
            pss+=int(metrics['Pss'])
            procs+=1
            commands.append(exe)
        except PermissionError:
            unavailable+=1
        except (FileNotFoundError,ProcessLookupError):
            continue
    return [rss,pss,procs,unavailable,sorted(commands)]


def measure(cmd):
    with tempfile.TemporaryFile() as log:
        with sp.Popen(cmd,stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT) as child:
            t0=time.monotonic_ns()
            samples=[]
            while child.poll() is None:
                now=time.monotonic_ns()-t0
                if now>120_000_000_000:
                    child.kill()
                    raise TimeoutError(cmd)
                samples.append([now,*sample(child.pid)])
                time.sleep(.01)
        log.seek(0)
        data=log.read().decode()
    assert child.returncode==0 and 'C7512' not in data and 'Repeating with' not in data,data[-600:]
    assert data.count('Host-only built ')==1 and 'No GPU execution.' in data
    assert 'discarding provisional objects' not in data
    assert len(samples)>30 and not sum(row[4] for row in samples)
    assert max(row[1] for row in samples)>0
    return samples


def reject(folder,src,before):
    cu=src/'af3/src/af3.cu'
    old=cu.read_text()
    for stage,prefix in [('Device',''),('Part 0','#ifdef SP_LIST\n')]:
        change=old.replace('x>>11','x>>13')
        assert old!=change
        cu.write_text(prefix+change+'\n#else\n'+old+'\n#endif\n' if prefix else change)
        for arm in 'AB':
            with tempfile.TemporaryDirectory(dir=folder.parent) as d:
                child=Path(d)/'bad'
                result=sp.run([*py,tools[arm],'--src',src,'--previous',folder,'--slot',child,'--host-only'],
                              stdin=sp.DEVNULL,capture_output=True,text=True,timeout=130)
                error=result.stderr.splitlines()[-1]
                assert result.returncode==1 and error.startswith('Split stopped. '+stage) and 'changed' in error,(arm,error)
                assert not any((child/f).exists() for f in ['cf-af3-sp','.sp/af3.complete.gpu.sha256','.sp/af3.complete.ptx.sha256','.sp/p0.ptx.sha256','.sp/host_gxx.log','.sp/host_relink/tmp'])
                assert (child/'.sp/host_relink').exists()==bool(prefix)
                emit('reject',stage,arm,error.split('changed')[0].strip())
    cu.write_text(old)
    assert before==snapshots(folder)

def work(label,root):
    reverse=label.endswith('b')
    pilot=label.startswith('run00')
    prior={}
    for k,(n,steps) in cases.items():
        src=root/(k+'src')
        base=root/(k+'base')
        code_hash=source(src,n//4,str(steps),n)
        status,start_ns=call(*py,tools['A'],'--src',src,'--slot',base,'--prepare-host-only','--jobs','4','--parts','3','--nvcc-threads','1','--split-compile','1')
        assert status.count('Repeating with')==1
        ref,replay_ns=check(base,n,tools['A'],fresh=False)
        before=snapshots(base)
        cu=src/'af3/src/af3.cu'
        cu.write_text(cu.read_text()+'extern "C" int after_host_edit() {return 91;}\n')
        fresh_hash=sha(cu.read_bytes())
        emit('base',k,n,steps,start_ns,replay_ns,code_hash,fresh_hash,ref)
        if k=='mid':
            reject(base,src,before)
        prior[k]=base,src,n,ref,before,snapshots(src)

    for k,(base,src,n,ref,old,new) in prior.items():
        flags=['--nvcc-threads','1','--split-compile','1'] if k=='small' else []
        for i,arm in enumerate('ABBABAAB'):
            with tempfile.TemporaryDirectory(dir=root) as d:
                child=Path(d)/'child'
                cmd=[*py,tools[arm],'--src',src,'--previous',base,'--slot',child,'--host-only',*flags]
                samples=measure(cmd)
                data,replay_ns=check(child,n,tools[arm],fresh=True)
                assert data==ref
                emit('sample',k,i,arm,fingerprint(data),samples)
        assert old==snapshots(base) and new==snapshots(src)
        emit('unchanged',k,fingerprint(old),fingerprint(new))
    emit('ok',label)

if __name__=='__main__':
    assert __debug__ and os.cpu_count()==4
    assert sha(Path('original.py').read_bytes())=='0528563f0716e08c50a1d523d4546faaf6c370b6f962bf015303e07e1fe3569d'
    assert sha(Path('warp-split.py').read_bytes())=='cb5e4b9c265b57eb68e5f94061be8af2c2cf3059561e4afbd926909278e26b0a'
    emit('env',sys.version,os.cpu_count(),{p.name:sha(p.read_bytes()) for p in sorted(Path.cwd().glob('*.py'))})
    for tool in ('nvcc','cuobjdump','ar','nm','g++'):
        emit('tool',tool,call(tool,'--version')[0].splitlines()[:4])
    with tempfile.TemporaryDirectory() as td:
        for lib in ('cublas','cublasLt'):
            p=Path(td)/('lib'+lib+'.a')
            sp.run(['ar','rcs',str(p)],check=True)
            assert p.stat().st_size==8 and not sp.check_output(['ar','t',str(p)])
        os.environ['LIBRARY_PATH']=td+':'+os.environ.get('LIBRARY_PATH','')
        work(Path('order.txt').read_text(),Path(td))
