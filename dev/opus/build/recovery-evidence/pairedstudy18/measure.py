"""CPU-only symbol file validation on synthetic compiler metadata. No application or kernel."""
import contextlib,hashlib,io,json,os,resource,runpy,shutil,subprocess as sp,sys,tempfile,time,zlib
from pathlib import Path
from collections import Counter

def emit(*args):
    print(json.dumps(args),flush=True)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def snapshot(path):
    return sha(json.dumps({str(p.relative_to(path)):[p.stat().st_mtime_ns,sha(p.read_bytes())]
                    for p in sorted(path.rglob('*')) if p.is_file()},sort_keys=True).encode())

def make(root,n,missing):
    folder=root/'.sp'
    folder.mkdir(parents=True)
    stub=folder/'stub.c'
    def item(i):
        if root.name in ['full','integer','small']:
            return f'_Z10arithmeticILi{i}EEvi','int','int'
        kind=i if root.name=='unique' else i%({'near':129, 'churn':257}.get(root.name,64))
        t=f'Value{kind:05d}'
        return (f'_Z10arithmeticILi{i}EEv{len(t)}{t}PKimd',
                f'const {t}, const int *, unsigned long, double',
                f'const __grid_constant__ {t}, int const*, unsigned long, double')
    entries=[item(i) for i in range(n)]
    names=[v[0] for v in entries]
    keep=set(names[::8])
    def signature(sig):
        return sig[:16]+' &'+sig[16:] if root.name in ('refs','near','churn','unique') else sig
    data=''.join(f'void __device_stub_{k}({signature(sig)});\n' for k,sig,_ in entries)
    data+=''.join(f'void __device_stub_{k}({signature(sig)}){{__cudaLaunch(((char *)((void ( *)({sig}))fn{k})));}}\n'
                  for k,sig,_ in reversed(entries))
    data+=''.join(f'__cudaRegisterEntry(handle, ((void ( *)({sig}))fn{k}), {k}, 1);\n'
                  for k,sig,_ in entries[:n-missing])
    if missing:data+='__cudaRegisterEntry(handle, '
    stub.write_text(data)
    build=runpy.run_path('A/warp-split.py')
    with contextlib.redirect_stdout(io.StringIO()):
        build['assign'](stub,folder,24,keep)
    expected=[(sig,'fn'+key,key) for key,sig,_ in entries]
    for arm in ('A','B'):
        pinned=runpy.run_path(arm+'/warp-pins.py')
        ready,tail=pinned['entries'](stub)
        assert ready==expected[:n-missing] and tail==expected[n-missing:]
    (folder/'newpin').write_bytes(b'')
    (root/'.sp-pin').write_text(''.join(k+'\n' for k in sorted(keep)))
    (root/'cf-af3-sp').write_bytes(b'placeholder only'*65536)
    rows=sorted((f'extern template __global__ void arithmetic<{i}>({ps});\n',
                 k,0 if k in keep else 1+zlib.crc32(k.encode())%24) for i,(k,_,ps) in enumerate(entries))
    size=0
    tree=hashlib.sha256()
    for i in range(25):
        needed=[k for d,k,p in rows if p==i]
        listing=''.join(d for d,k,p in rows if p!=i).encode()
        symbols=''.join(k+'\n' for k in needed).encode()
        assert needed and (folder/f'part{i}.inc').read_bytes()==listing
        assert (folder/f'part{i}.syms').read_bytes()==symbols
        tree.update(listing)
        tree.update(symbols)
        size+=len(listing)+len(symbols)
        (folder/f'p{i}.o').write_bytes(b'placeholder')
        if i:
            digest=sha('\n'.join(sorted(needed)).encode())
            (folder/f'p{i}.gl').write_text(f'#functions {len(needed)}\n#owners-sha256 {digest}\n')
            tree.update((folder/f'p{i}.gl').read_bytes())
    emit('input',root.name,n,missing,sha(stub.read_bytes()),size,snapshot(root),tree.hexdigest())

def profile(root,arm,stage):
    mod=runpy.run_path(arm+'/warp-pins.py')
    counts=Counter()
    def observe(frame,event,arg):
        if event=='call' and frame.f_code.co_filename.endswith('warp-pins.py'):
            fn=frame.f_code.co_name
            if fn in ['entries','_parse_entries','audit','inventory','names','text']: counts[fn]+=1
    with contextlib.redirect_stdout(io.StringIO()):
        sys.setprofile(observe)
        try:mod['audit'](root,stage)
        finally:sys.setprofile(None)
    assert counts['entries']==counts['_parse_entries']==counts['inventory']==counts['audit']==1
    assert counts['names']==26 and counts['text']==(27 if stage=='front' else 52),counts
    emit('profile',root.name,arm,stage,counts)

def call(root,arm,stage,negative=None):
    with tempfile.TemporaryFile() as output,tempfile.TemporaryFile() as errors:
        start=time.monotonic_ns()
        with sp.Popen([sys.executable,'-IBS',arm+'/warp-pins.py',root,'--stage',stage],
                      stdin=sp.DEVNULL,stdout=output,stderr=errors) as proc:
            who,status,u=os.wait4(proc.pid,0)
            proc.returncode=os.waitstatus_to_exitcode(status)
            elapsed=time.monotonic_ns()-start
        output.seek(0)
        errors.seek(0)
        out=output.read()
        err=errors.read()
    assert who==proc.pid
    if negative:
        assert proc.returncode==1 and negative in err,(negative,out[:128],err[:280])
        return [arm,sha(err)]
    assert proc.returncode==0 and not err,(arm,out[:160],err[:320])
    n=512 if root.name=='small' else 11585
    token=(n+7)//8
    expected=f'{stage} checked {n} front-end names, {n} template assignments, {token} live pins in {token} list entries, 24 side parts\n'
    if stage=='final':expected=f'SHA256 {sha(b"placeholder only"*65536)} cf-af3-sp\n'+expected
    assert out==expected.encode(),(out,expected)
    return [arm,elapsed,round(1e9*(u.ru_utime+u.ru_stime)),sha(out)]

def rejected(root):
    for label,filename,data,diagnostic in [
        ('bad-pin','../.sp-pin',b'_Zbad!\n',b'Invalid symbol list'),
        ('names','part4.syms',b'_Z9abc-\n',b'Invalid symbol list'),
        ('report','p3.gl',b'#extra\n',b'Scan assignment mismatch'),
        ('digest','p3.gl',None,b'Scan assignment mismatch'),
        ('registration','stub.c',b'__cudaRegisterEntry(bad);',b'Malformed registration'),
        ('unsettled','newpin',b'x',b'Unresolved pins')]:
        file=root/'.sp'/filename
        if label=='registration':file=root.parent/'full'/'.sp'/filename
        before=file.read_bytes()
        stat=file.stat()
        try:
            if label=='digest':
                file.write_bytes(before[:-2]+(b'1' if before[-2:-1]==b'0' else b'0')+b'\n')
            else:
                file.write_bytes(before+data)
            values=[call(root if label!="registration" else root.parent/"full",arm,"final",diagnostic) for arm in 'AB']
            assert len(set(r[1] for r in values))==1
            emit('reject',label,values)
        finally:
            file.write_bytes(before)
            os.utime(file,ns=(stat.st_atime_ns,stat.st_mtime_ns))

def work(folder,label):
    flip=label.endswith('b')
    for arm in 'AB':
        p=Path(arm)
        p.mkdir()
        for name in ['split','pins','stage']:
            revised=name=='pins' and arm=='B'
            src='changed-'+name+'.txt' if revised else 'warp-'+name+'.py'
            shutil.copyfile(src,p/('warp-'+name+'.py'))
    expected={}
    inputs=['full', 'typed', 'equal', 'refs', 'near', 'churn', 'unique', 'integer', 'small']
    inputs=[(name,stage) for name in inputs for stage in ('front','final')]
    originals={}
    for name,n,t in [('full', 11585, 0), ('typed', 11585, 0), ('equal', 11585, 17), ('refs', 11585, 17), ('near', 11585, 17), ('churn', 11585, 17), ('unique', 11585, 17), ('integer', 11585, 17), ('small', 512, 17)]:
        root=folder/name
        make(root,n,t)
        originals[name]=snapshot(root)
        for arm in 'AB':
            for stage in ['front','final']:
                profile(root,arm,stage)
                row=call(root,arm,stage)
                assert expected.setdefault((name,stage),row[-1])==row[-1]
                emit('warm',name,stage,row)
    rejected(folder/'small')
    if label[4]=='1':
        for i in range(4):
            first=(i+flip)%len(inputs)
            for name,stage in inputs[first:]+inputs[:first]:
                order='BAAB' if (i%2)^flip else 'ABBA'
                seq=('AA','AB') if (i in [0,3])^flip else ('AB','AA')
                for pair in seq:
                    which='AAAA' if pair=='AA' else order
                    samples=[call(folder/name,arm,stage) for arm in which]
                    assert all(s[-1]==expected[name,stage] for s in samples)
                    emit('sample',name,stage,i,pair,order,samples)
    for name in originals:
        assert snapshot(folder/name)==originals[name]
        emit('after',name,originals[name])
    emit('ok',label)

if __name__=='__main__':
    assert __debug__ and os.cpu_count()==1
    label=Path('order.txt').read_text()
    emit('env',label,sys.version,os.cpu_count(),
         {p.name:sha(p.read_bytes()) for p in sorted(Path.cwd().glob('*')) if p.suffix in ['.py','.txt'] and p.name!='order.txt'},
         sp.check_output(['c++filt','--version'],text=True).splitlines()[0])
    with tempfile.TemporaryDirectory() as td:
        work(Path(td),label)
