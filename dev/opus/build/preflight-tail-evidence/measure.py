"""Preflight of generated registration text only. No target or compiler is run."""
from pathlib import Path
import hashlib,json,os,resource,subprocess as sp,sys,tempfile,time

def emit(*row):
    print(json.dumps(row),flush=True)

def sha(b):return hashlib.sha256(b).hexdigest()

def fixture(root,n,tail):
    spdir=root/'.sp'
    spdir.mkdir(parents=True)
    names=[f'_Z10arithmeticILi{i}EEvi' for i in range(n+1)]
    def text(keys,t):
        s=''.join(f'void __device_stub_{name}(int);\n' for name in keys)
        s+=''.join(f'void __device_stub_{k}(int){{__cudaLaunch(((char *)((void ( *)(int))fn{k})));}}\n'
                   for k in reversed(keys))
        s+=''.join(f'__cudaRegisterEntry(handle, ((void ( *)(int))fn{k}), {k}, 1);\n'
                   for k in keys[:len(keys)-t])
        if t:s+='__cudaRegisterEntry(handle, '
        return s
    def formatted(values):
        return ''.join(k+'\n' for k in sorted(values))
    (spdir/'stub.c').write_text(text(names[:-1],tail))
    (root/'current.c').write_text(text(names,0))
    (spdir/'newpin').write_text('')
    (root/'cf-af3-sp').write_text('non-executable placeholder')
    for part in range(25):
        (spdir/f'part{part}.syms').write_text(formatted(names[part:n-2:25]))
    keep=set(names[:n-2:25])|{'_Z7retiredv'}
    (root/'.sp-pin').write_text(formatted(keep))
    expected=keep|{names[-1]}
    if tail:expected.update(names[n-2:n])
    return formatted(expected).encode()

def cpu():
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime+r.ru_stime

def call(root,script,expected,diagnostics):
    cmd=[sys.executable,'-IBS',script,root,'--stub',root/'current.c','--include-existing']
    c=cpu()
    t=time.monotonic_ns()
    p=sp.run(cmd,stdin=sp.DEVNULL,capture_output=True,timeout=25)
    wall=time.monotonic_ns()-t
    cpu_ns=round((cpu()-c)*1e9)
    assert p.returncode==0 and p.stdout==expected and p.stderr,(p.returncode,p.stdout[-160:],p.stderr[-280:])
    assert diagnostics.setdefault(root,p.stderr)==p.stderr
    return [script,wall,cpu_ns,sha(p.stdout),sha(p.stderr)]

if __name__=='__main__':
    assert __debug__
    label=Path('order.txt').read_text().strip()
    rev=label.endswith('b')
    assert os.cpu_count()==1
    tests={'full':(11585,0),'tail':(11585,17),'small':(512,17)}
    scripts=['old.py','new.py']
    emit('env',label,sys.version,os.cpu_count(),{k:sha(Path(k).read_bytes()) for k in [*scripts,'measure.py']})
    with tempfile.TemporaryDirectory() as folder:
        folders={name:Path(folder)/name for name in tests}
        expected={}
        diagnostics={}
        for name,(count,recovered) in tests.items():
            path=folders[name]
            expected[name]=fixture(path,count,recovered)
            for script in (scripts[::-1] if rev else scripts):
                call(path,script,expected[name],diagnostics)
            files=[path/'.sp/stub.c',path/'current.c']
            emit('setup',name,count,recovered,[[p.stat().st_size,sha(p.read_bytes())] for p in files],
                 sha(expected[name]),sha(diagnostics[path]))
        names=list(tests)
        for r in range(4):
            order='BAAB' if (r%2)^rev else 'ABBA'
            offset=(r+rev)%3
            for name in names[offset:]+names[:offset]:
                for pair in (['AA','AB'] if (r in (0,3))^rev else ['AB','AA']):
                    calls=[]
                    for position in order:
                        script=scripts[pair[position=='B']=='B']
                        calls.append(call(folders[name],script,expected[name],diagnostics))
                    emit('timed',r,name,pair,order,calls)
        emit('ok',96)
