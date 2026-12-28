"""Independent memory samples for the compiler task tree on generated sources."""
from pathlib import Path
import collections,os,re,runpy,subprocess as sp,sys,tempfile,time
api=runpy.run_path('slots.py')
emit,sha,call,source,build,notation,inspect,fingerprint=(api[k] for k in
    ('emit','sha','call','source','build','notation','inspect','fingerprint'))
py=[sys.executable,'-IBS']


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
                time.sleep(.02)
        log.seek(0)
        data=log.read().decode()
    assert child.returncode==0 and 'C7512' not in data and 'Repeating with' not in data,data[-600:]
    assert data.count('Overlapped inventory verified')==1 and data.count('front checked')==1
    assert 'discarding provisional objects' not in data
    assert len(samples)>30 and not sum(row[4] for row in samples)
    assert max(row[1] for row in samples)>0
    return samples


def work(label,folder):
    src=folder/'src'
    emit('source',source(src,32,'96'))
    initial=folder/'initial'
    _,rows,active=build(src,initial,None,'A',3)
    assert len(active)==32
    for n in [32,96]:
        (folder/f'seed{n}').write_text(notation({key for key,val in rows.items() if val[0]<n}))
    for case,parts,n in [('three',3,96),('seven',7,96),('balanced',3,32)]:
        previous=folder/('previous'+case)
        _,prior,old=build(src,previous,folder/f'seed{n}','A',parts)
        assert prior==rows and len(old)==n
        snapshot=api['snapshots'](previous)
        for idx,arm in enumerate('ABBABAAB'):
            with tempfile.TemporaryDirectory(dir=folder) as td:
                dest=Path(td)/'test'
                compiler='original.py' if arm=='A' else 'warp-split.py'
                cmd=[*py,compiler,'--src',src,'--slot',dest,'--parts',str(parts),
                     '--jobs','4','--nvcc-threads','1','--split-compile','1','--previous',previous,'--overlap-front-end','--prepare-host-only']
                data=measure(cmd)
                assert api['snapshots'](previous)==snapshot
                for k in ('af3.complete.gpu.sha256','af3.complete.ptx.sha256','p0.gpu.sha256','p0.ptx.sha256'):
                    assert re.fullmatch('[0-9a-f]{64}',(dest/'.sp'/k).read_text().strip())
                assert inspect(dest)==rows
                assert '128 template declarations' in call(*py,compiler,'--replay',dest)[0]
                assert set((dest/'.sp-pin').read_text().split())=={key for key,val in rows.items() if val[0]<n}
                emit('samples',case,idx,arm,fingerprint(rows),data)
    emit('ok',label)


if __name__=='__main__':
    assert __debug__ and os.cpu_count()==4
    assert sha(Path('warp-split.py').read_bytes())=='cf852c932207b2dd521f685b2a5e9f6604ae55da159ef47589e8bec159ecee79'
    assert sha(Path('original.py').read_bytes())=='0528563f0716e08c50a1d523d4546faaf6c370b6f962bf015303e07e1fe3569d'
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
