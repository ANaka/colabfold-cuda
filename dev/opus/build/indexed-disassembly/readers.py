"""Only handles fixture.py's single image and distinct arithmetic entry points."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import re
import subprocess as sp
import tempfile

def fetch(*cmd,cwd=None):
    p=sp.run(cmd,stdin=sp.DEVNULL,capture_output=True,cwd=cwd,timeout=110)
    if p.returncode or p.stderr:
        raise RuntimeError((cmd[0],p.returncode,p.stderr[:350]))
    return p.stdout

def sections(image,names):
    proc=sp.run(['readelf','-sSW',image],stdin=sp.DEVNULL,capture_output=True,
                check=True,timeout=60)
    data=proc.stdout
    functions={}
    text={}
    for line in data.splitlines():
        section=re.match(rb'\s*\[\s*(\d+)\]\s+\.text\.(\w+)\s+PROGBITS\s+\S+\s+\S+\s+([0-9a-fA-F]+)\s+',line)
        if section:
            i=int(section[1])
            assert i not in text
            text[i]=(section[2].decode(),int(section[3],16))
        f=line.split()
        if len(f)<8 or f[3]!=b'FUNC':continue
        name=f[-1].decode()
        assert f[4]==b'GLOBAL' and name in names and name not in functions,line
        number=int(f[0].rstrip(b':'))
        length=int(f[2],0)
        assert number and length and length%16==0
        functions[name]=(number,length,int(f[-2]))
    assert functions.keys()==names.keys()
    assert len({v[0] for v in functions.values()})==len(names)
    assert len({v[2] for v in functions.values()})==len(names)
    assert text=={idx:(k,length) for k,(_,length,idx) in functions.items()}
    # In this binutils release every CUDA text section's info value is
    # reported as a warning. Require an exact match to its symbol index.
    expected=[f'readelf: Warning: [{section}]: Unexpected value ({number}) in info field.'.encode()
              for section,number in sorted((s,n) for n,_,s in functions.values())]
    if proc.stderr:
        assert proc.stderr.splitlines()==expected,proc.stderr[:200]
    return functions

def groups(symbols,count):
    # Balance by section bytes. Symbol indices are private to this object.
    loads=[0]*count
    parts=[{} for _ in loads]
    for name in sorted(symbols,key=lambda k:(-symbols[k][1],k)):
        i=loads.index(min(loads))
        parts[i][name]=symbols[name][0]
        loads[i]+=symbols[name][1]
    assert all(parts)
    return parts

def parse(text,native,words):
    # Delimit the generated sections, then count markers within each.
    if native:
        blocks=text.split(b'.section\t.text.')[1:]
    else:
        blocks=text.split(b'Function : ')[1:]
    found={}
    for b in blocks:
        name=b.partition(b',' if native else b'\n')[0].strip().rstrip(b':').decode()
        assert name not in found
        data=(b.count(b'c[0x3]'),b.count(b'c[0x4]'),b.count(b'FFMA'))
        if words:
            codes=re.findall(rb'/\* 0x([0-9a-fA-F]{16}) \*/',b)
            assert codes and len(codes)%2==0
            data+=len(codes)//2,hashlib.sha256(b''.join(codes)).hexdigest()
        found[name]=data
    return found

def read(obj,names,workers,words=False,details=None):
    if workers==0:
        data=fetch('cuobjdump','-sass',obj)
        result=parse(data,False,words)
        assert result.keys()==names.keys(),list(result)[:3]
        return result,len(data)
    with tempfile.TemporaryDirectory() as td:
        fetch('cuobjdump','-xelf','all',obj,cwd=td)
        image,=Path(td).iterdir()
        assert image.suffix=='.cubin' and image.is_file()
        symbols=sections(image,names)
        buckets=groups(symbols,workers)
        if details is not None:
            details.extend([[len(b),sum(symbols[k][1] for k in b)] for b in buckets])
        def group_read(part):
            indices=','.join(map(str,sorted(part.values())))
            data=fetch('nvdisasm','-c','-hex','-fun',indices,image)
            found=parse(data,True,words)
            assert found.keys()==part.keys(),(list(found)[:2],list(part)[:2])
            if words:
                assert all(values[3]*16==symbols[k][1] for k,values in found.items())
            return found,len(data)
        if workers==1:
            results=[group_read(buckets[0])]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results=list(pool.map(group_read,buckets))
        merged={}
        total=0
        for part,length in results:
            assert part.keys().isdisjoint(merged)
            merged.update(part)
            total+=length
        assert merged.keys()==names.keys()
        return merged,total
