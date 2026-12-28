"""One synthetic sm_90a image with helpers. No CUDA or host code is executed."""
from collections import Counter
from contextlib import redirect_stderr
from hashlib import sha256
import threading,io,json,os,platform,re,resource,runpy,shutil,subprocess as sp,sys,tempfile,time
from pathlib import Path

def emit(*row):
    print(json.dumps(row),flush=True)

def digest(data):
    return sha256(data).hexdigest()

def cmd(*args):
    p=sp.run(args,check=True,capture_output=True,timeout=120)
    assert not p.stderr,p.stderr[:132]
    return p.stdout

def extract(blob,indexed):
    start=b'.section\t.text.' if indexed else b'Function : '
    records={}
    for b in blob.split(start)[1:]:
        entry=b.partition(b',' if indexed else b'\n')[0].strip().rstrip(b':').decode()
        assert entry not in records
        words=re.findall(rb'/\* 0x([0-9a-fA-F]{16}) \*/',b)
        assert words and len(words)%2==0
        records[entry]=(len(words)//2,digest(b''.join(words)),b.count(b'c[0x3]'),b.count(b'c[0x4]'))
    return records

def inspect(image,api):
    p=sp.run(['readelf','-sSW',image],check=True,capture_output=True)
    symbols=api['inventory'](p.stdout,p.stderr,image.stat().st_size)
    original=runpy.run_path("earlier.py")
    try:original["inventory"](p.stdout,p.stderr,image.stat().st_size)
    except ValueError as err:emit('previous',str(err))
    else:raise AssertionError("earlier reader accepted the input")
    table=[s.split() for s in p.stdout.splitlines() if b' FUNC ' in s]
    members=[f for f in table if int(f[1],16)]
    held=Counter(f[-2] for f in members)
    assert len(table)==1231 and len(symbols)==1074
    assert len(members)==156 and all(f[4]==b'WEAK' for f in members)
    assert len(held)==137 and Counter(held.values())=={1:118,2:19}
    assert sum(f[-2]==b'UND' for f in table)==1
    assert sum(f[4]==b'LOCAL' for f in table)==3
    assert all(i==int(f[0][:-1]) for f in table if f[-1].decode() in symbols
               for i,n in [symbols[f[-1].decode()]])
    emit('inventory',len(symbols),len(table),len(members),len(held),Counter(held.values()),
         sum(n for _,n in symbols.values()),len(p.stderr.splitlines()))
    direct=extract(cmd('cuobjdump','-sass',image),False)
    assert direct.keys()==symbols.keys()
    assert all(direct[k][0]*16==size for k,(_,size) in symbols.items())
    fingerprint=digest(json.dumps(direct,sort_keys=True).encode())
    counts=[sum(values[i] for values in direct.values()) for i in (0,2,3)]
    emit('direct',fingerprint,counts)
    for jobs in (4,5,6,8):
        seen={}
        parts=api['groups'](symbols,jobs)
        for part in parts:
            indices=','.join(map(str,sorted(i for i,_ in part.values())))
            output=cmd('nvdisasm','-c','-hex','-fun',indices,image)
            item=extract(output,True)
            assert part.keys()==item.keys() and not item.keys() & seen.keys()
            markers=api['parse'](io.BytesIO(output),part)
            assert markers=={k for k,(_,_,x,y) in item.items() if x or y}
            seen.update(item)
        assert seen==direct,[(k,seen.get(k),direct[k]) for k in direct if seen.get(k)!=direct[k]][:2]
        emit('matched',jobs,[len(k) for k in parts],digest(json.dumps(seen,sort_keys=True).encode()))
    return {k for k,(_,_,x,y) in direct.items() if x or y},symbols

def time_review(image,hits,symbols,label):
    active={k for k in symbols if 3<=int(re.search(r'calc(\d+)',k)[1])<770}
    assert all(re.fullmatch(r"_Z[A-Za-z_0-9]+",k) for k in active),[k for k in sorted(active) if not re.fullmatch(r"_Z[A-Za-z_0-9]+",k)][:4]
    assert len(active)==767 and len(hits-active)>10
    pins=runpy.run_path("warp-pins.py")
    need=hits & active
    emit("owners",len(active),len(hits),len(need))
    def cpu():
        return round(1e9*sum(u.ru_utime+u.ru_stime for u in
                        (resource.getrusage(resource.RUSAGE_SELF),resource.getrusage(resource.RUSAGE_CHILDREN))))
    def trial(arm,record=False):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            shutil.copyfile(image,folder/'p0.raw.o')
            (folder/'part0.syms').write_text('\n'.join(sorted(active))+'\n')
            if record:
                sample=runpy.run_path('sample.py')['sample']
                calls=[]
                stop=threading.Event()
                def observe():
                    while not stop.wait(.04):
                        calls.append([time.monotonic_ns(),*sample(str(os.getpid()))])
                thread=threading.Thread(target=observe,daemon=True)
                thread.start()
            with redirect_stderr(io.StringIO()) as err:
                cost=cpu()
                t=time.monotonic_ns()
                got=pins['review_references'](folder,active,arm)
                wall=time.monotonic_ns()-t
                used=cpu()-cost
            if record:
                stop.set()
                thread.join()
                assert len(calls)>10 and not sum(row[4] for row in calls)
                emit('samples',arm,calls)
            assert got==need
            assert err.getvalue()==(f"Indexed main review with {arm} readers.\n" if arm>1 else ''),err.getvalue()[:174]
            return [arm,wall,used,len(got),digest('\n'.join(sorted(got)).encode())]
    rev=label.endswith('b')
    for arm in ([8,6,5,4] if rev else [4,5,6,8]):
        emit('check',trial(arm,label.startswith('run00')))
    if not label.startswith('run00'):
        orders=['4586','5648','6854','8465']
        if rev:orders.reverse()
        for i,order in enumerate(orders):
            if i in (0,2):
                control=('ABBA' if bool(i==0)^rev else 'BAAB')
                emit('control',control,[trial(4) for _ in range(4)])
            emit('timed',order,[trial(int(arm)) for arm in order])
        emit('end',label)

if __name__=='__main__':
    assert __debug__ and os.cpu_count()==8
    label=Path('order.txt').read_text()
    emit('env',label,sys.version,os.cpu_count(),{p.name:digest(p.read_bytes()) for p in sorted(Path.cwd().glob('*.py'))})
    for tool in ['nvcc','ptxas','cuobjdump','nvdisasm','readelf']:
        emit('tool',tool,cmd(tool,'--version').decode().splitlines()[:4])
    image,hashes=runpy.run_path('harness.py')['build'](1074,1776)
    emit('fixture',hashes,image.stat().st_size)
    hits,entries=inspect(image,runpy.run_path('warp-indexed.py'))
    time_review(image,hits,entries,label)
    emit('ok',label)
