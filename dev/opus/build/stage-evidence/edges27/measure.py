"""Compare standalone staging on generated directory trees. No compiler or generated program."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess as sp,sys,tempfile,time

def emit(*row):
    print(json.dumps(row),flush=True)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def digest(values):
    return sha(json.dumps(values,sort_keys=True,separators=(',',':')).encode()+b'\n')

def names(root):
    return {str(p.relative_to(root)):sha(p.read_bytes())for p in sorted(root.rglob('*')) if p.is_file()}

cases={'below':128,'above':128,'page':256,'medium':80,'largest':20}
anchors=['af3/src/af3.cu','af3/src/fp8pair.cu','cpp/featurise/standalone.cpp','ef2/src/one.h','af2/src/two.cc','plm/three.inc']
roots=['plm','cpp','ef2/src','af2/src','af3/src']
obj='cpp/featurise/standalone.o'
skip='cpp/skip.txt'
def body(k,n):
    return (hashlib.sha256(k.encode()).digest()*((n+31)//32))[:n]

def make(root,key):
    base,src=root/'base',root/'source'
    n=cases[key]
    data={}
    for i in range(n):
        if i<len(anchors):
            path,size=anchors[i],2048
        else:
            path=f'{roots[i%5]}/headers/d{i%13}/f{i}.hpp'
            if key=='below':size=131072-(1,2,511,4096,8192)[i%5]
            elif key=='above':size=131072+(0,1,333,4096,16384)[i%5]
            elif key=='page':size=(8192,16384,65536)[i%3]+i%5-2
            elif key=='medium':size={7:524288,18:6291456}.get(i,1024+131*i)
            else:size=33554432 if i==n-1 else 2048
        data[path]=body(path,size)
    assert len(data)==n
    objdata=b'\x7fELF'+b'placeholder only\n'*4096
    for folder in [base,src]:
        if folder==src:data[anchors[1]]+=b'changed\n'
        for k,b in data.items():
            path=folder/k
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(b)
        (folder/skip).write_text('ignore\n')
    (base/obj).write_bytes(objdata)
    expected={k:sha(v) for k,v in data.items()}
    h=sha(objdata)
    stamp=dict(sources=n,changed=[anchors[1]],source_sha256=digest(expected),host_sha256=h)
    expected[obj]=h
    initial=[names(base),names(src)]
    emit('input',key,n,sum(map(len,data.values())),digest(initial),stamp,digest(expected))
    return stamp,expected,digest(initial)

trace="""import runpy,sys,tracemalloc
sys.argv.pop(0)
tracemalloc.start()
runpy.run_path(sys.argv[0],run_name='__main__')
print(tracemalloc.get_traced_memory()[1],file=sys.stderr)"""
def command(root,arm,stamp,expected,probe=False,bad=None):
    slot=root/'destination'
    assert not slot.exists()
    args=[sys.executable,'-IBS']
    if probe:args+=['-c',trace]
    args += [arm+'.py','--base',root/'base','--src',root/'source','--slot',slot]
    with tempfile.TemporaryFile()as out,tempfile.TemporaryFile()as err:
        start=time.monotonic_ns()
        with sp.Popen(args,stdout=out,stderr=err,stdin=sp.DEVNULL)as proc:
            who,rc,usage=os.wait4(proc.pid,0)
            proc.returncode=os.waitstatus_to_exitcode(rc)
            elapsed=time.monotonic_ns()-start
        assert who==proc.pid
        out.seek(0)
        err.seek(0)
        stdout,stderr=out.read(),err.read()
    if bad:
        assert proc.returncode==1 and bad in stderr and not stdout and not slot.exists(),(stdout,stderr)
        return [arm,sha(stderr)]
    assert proc.returncode==0 and (stderr.strip().isdigit() if probe else not stderr),stderr[:512]
    result=dict(stamp,slot=str(slot))
    assert stdout==(json.dumps(result,sort_keys=True)+'\n').encode()
    assert names(slot)==expected
    shutil.rmtree(slot)
    return [arm,elapsed,round((usage.ru_utime+usage.ru_stime)*1e9),int(stderr)if probe else None,digest(stamp),digest(expected)]

def reject(root,stamp,expected):
    for key,file,data,msg in [('extra','source/cpp/extra.cc',b'chg',b'Source list changed'),
                              ('outside','source/plm/three.inc',b'chg',b'Sources outside'),
                              ('empty','source/'+anchors[0],b'',b'Missing or empty'),
                              ('host','base/'+obj,b'tiny',b'Expected a compiled')]:
        path=root/file
        old=path.read_bytes()if path.exists()else None
        try:
            path.write_bytes(data)
            results=[command(root,a,stamp,expected,bad=msg) for a in 'AB']
            assert results[0][1]==results[1][1]
            emit('reject',key,results)
        finally:
            if old is None:path.unlink()
            else:path.write_bytes(old)

def work(root,label):
    refs={}
    order=list(cases)
    reverse=label[-1]=='b'
    for k in order:
        refs[k]=make(root/k,k)
        for a in ('BA' if reverse else 'AB'):
            emit('warm',k,command(root/k,a,*refs[k][:2]))
    reject(root/'medium',*refs['medium'][:2])
    if label=='run10a':
        for k in order:
            for a in 'AB':emit('probe',k,command(root/k,a,*refs[k][:2],probe=True))
    else:
        for i in range(4):
            pos=(i+reverse)%len(order)
            seq='BAAB' if (i%2)^reverse else 'ABBA'
            for k in order[pos:]+order[:pos]:
                for pair in (['AA','AB']if(i in (0,3))^reverse else['AB','AA']):
                    runs=[command(root/k,pair[ch=='B'],*refs[k][:2]) for ch in seq]
                    emit('trial',i,k,pair,seq,runs)
    for k in order:
        live=digest([names(root/k/f)for f in ['base','source']])
        assert live==refs[k][-1]
        emit('after',k,live)
    emit('done',label)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    label=Path('order.txt').read_text()
    assert label in ['run10a','run11a','run11b'] and os.cpu_count()==1
    emit('env',label,sys.version,os.cpu_count(),{p.name:sha(p.read_bytes()) for p in sorted(Path.cwd().glob('*.py'))})
    with tempfile.TemporaryDirectory()as td:
        work(Path(td),label)
