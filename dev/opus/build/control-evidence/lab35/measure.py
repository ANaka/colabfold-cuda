"""End-to-end test of two complete versions of the synthetic compiler suite."""
from pathlib import Path
import hashlib,json,os,resource,shutil,subprocess as sp,sys,tempfile,time
def emit(*row):
    print(json.dumps(row),flush=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def run(*args):
    return sp.check_output(args,text=True,stdin=sp.DEVNULL,timeout=45)
import re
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


def cpu():
    used=resource.getrusage(resource.RUSAGE_CHILDREN)
    return used.ru_utime+used.ru_stime

def suite(key,probe=False):
    args=[sys.executable,'-IBS','original.py' if key=='A' else 'verify-split.py']
    if key in ('A','B'):
        args.append('--parallel')
    with tempfile.TemporaryFile() as data,tempfile.TemporaryFile() as log:
        before=cpu()
        start=time.monotonic_ns()
        if probe:
            samples=[]
            with sp.Popen(args,stdin=sp.DEVNULL,stdout=data,stderr=log) as p:
                while p.poll() is None:
                    t=time.monotonic_ns()-start
                    if t>180*10**9:
                        p.kill()
                        raise TimeoutError('suite')
                    samples.append([t,*sample(p.pid)])
                    time.sleep(.025)
            rc=p.returncode
        else:
            rc=sp.run(args,stdin=sp.DEVNULL,stdout=data,stderr=log,timeout=180).returncode
        elapsed=time.monotonic_ns()-start
        cpu_ns=round((cpu()-before)*1e9)
        data.seek(0)
        log.seek(0)
        out=data.read()
        err=log.read()
    if rc:
        print(out[-800:],err[-1500:],file=sys.stderr)
        raise RuntimeError(rc)
    assert b'C7512' not in out+err and out.strip().endswith(b'host-only relink and replay passed.')
    markers=[b'Flash slice checks passed',b'Token epilogue checks passed',b'Registration tail, pin, declarations and malformed wrapper checks passed.',
             b'Cluster checks passed.',b'All 12 changed device functions checked',b'Ordinary kernel rename and include-only change checks passed.',
             b'Family hints avoided a retry.',b'host-only relink and replay passed.']
    positions=[out.index(m) for m in markers]
    assert positions==sorted(positions) and all(out.count(m)==1 for m in markers)
    signature=[digest(line) for line in out.splitlines() if any(m in line for m in markers)]
    assert len(signature)==len(markers)
    counts=[out.count(s) for s in (b'Compiled part ',b'Probed part ',b'partition files match',b'Repeating with',b'front checked',b'final checked')]
    if probe:
        assert len(samples)>250 and all(s[4]==0 for s in samples)
        emit('pilot',key,out.decode(),err.decode(),samples)
    return [key,elapsed,cpu_ns,rc,digest(out),digest(err),signature,counts]

def main():
    label=Path('order.txt').read_text()
    assert re.fullmatch('run[012][01][ab]',label)
    assert os.cpu_count()==(8 if label[3]=='2' else 4)
    hashes={p.name:digest(p.read_bytes()) for p in sorted(Path.cwd().glob('*.py'))}
    assert hashes['original.py']=='72c5b104d3b9f20352388212e6768dbf64a5ac0a336e06086099134689886317'
    assert hashes['verify-split.py']=='5dbf46c6c927d94cc61af78ec217c7fb5f536d9fe069e077d7925166bcd1c321'
    emit('env',label,sys.version,os.cpu_count(),hashes)
    for cmd in ['g++','nvcc','cuobjdump','ar','objcopy','nm']:
        emit('tool',cmd,run(cmd,'--version').splitlines()[:4])
    with tempfile.TemporaryDirectory() as td:
        for name in ('cublas','cublasLt'):
            target=Path(td)/('lib'+name+'.a')
            run('ar','rcs',str(target))
            assert target.stat().st_size==8 and not run('ar','t',str(target))
        os.environ['LIBRARY_PATH']=td+':'+os.environ.get('LIBRARY_PATH','')
        results=[]
        if label.startswith('run0'):
            for key in ('ASB' if label.endswith('a') else 'BSA'):
                results.append(suite(key,probe=True))
                emit('check',results[-1])
        else:
            reverse=label.endswith('b')
            order='BAAB' if reverse else 'ABBA'
            for pair in (['AB','AA'] if reverse^(label[4]=='1') else ['AA','AB']):
                for i,pos in enumerate(order):
                    results.append(suite(pair[pos=='B']))
                    emit('call',pair,order,i,results[-1])
        assert all(r[-2:]==results[0][-2:] for r in results)
    emit('ok',len(results))
if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    main()
