"""Time the isolated SASS side scanner with actual concurrent cuobjdump processes."""
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import statistics
import subprocess as sp
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# Insert reviewed unmodified pin helpers and isolated scans.
def ensure(b, text):
    if not b:
        raise ValueError(text)

def text(path):
    ensure(path.is_file() and not path.is_symlink(), f"Missing or symlinked input {path}")
    return path.read_text(errors="replace")

def names(path):
    lines = text(path).split()
    ensure(all(re.fullmatch(r"_Z[A-Za-z_0-9]+", s) for s in lines), f"Invalid symbol list {path}")
    return set(lines)

def owner_tag(kernels):
    data = "\n".join(sorted(kernels)).encode("ascii")
    return "#owners-sha256 " + hashlib.sha256(data).hexdigest()

def scanA(folder, i, probe=False):
    raw = folder / (f"p{i}.cubin" if probe else f"p{i}.raw.o")
    refs = set()
    seen = set()
    count = 0
    current = None
    with (
        (folder / f"p{i}.sasserr").open("wb") as log,
        sp.Popen(["cuobjdump", "-sass", str(raw)], stdout=sp.PIPE, stderr=log) as proc,
    ):
        for line in proc.stdout:
            if b"Function :" in line:
                current = line.split()[2].rstrip(b":").decode()
                seen.add(current)
                count += 1
            # sm_90a can read __constant__ data directly from bank 3.
            # Pin these readers too so host updates reach the same module.
            if b"c[0x4]" in line or b"c[0x3]" in line:
                ensure(current, "Unattributed device-global reference")
                refs.add(current)
        ensure(proc.wait() == 0 and count > 0, f"Failed disassembly scan of part {i}")
    # Other entries in the image can hide a missing template in the count.
    owners = pins["names"](folder / f"part{i}.syms")
    missing = owners - seen
    if missing:
        image = "discovery image" if probe else "object disassembly"
        raise ValueError(f"Incomplete {image} for part {i}. Missing assigned name {min(missing)}")
    report = [f"#functions {count}", pins["owner_tag"](owners), *sorted(refs)]
    (folder / f"p{i}.gl").write_text("\n".join(report) + "\n")
    return refs & owners

def scanB(folder, i, probe=False):
    raw = folder / (f"p{i}.cubin" if probe else f"p{i}.raw.o")
    refs = set()
    seen = set()
    count = 0
    current = None
    with (
        (folder / f"p{i}.sasserr").open("wb") as log,
        sp.Popen(["cuobjdump", "-sass", str(raw)], stdout=sp.PIPE, stderr=log) as proc,
    ):
        for line in proc.stdout:
            # Cheap single-byte misses avoid full substring searches on most SASS lines.
            if line.find(b":") >= 0 and line.find(b"Function :") >= 0:
                current = line.split()[2].rstrip(b":").decode()
                seen.add(current)
                count += 1
            # sm_90a can read __constant__ data directly from bank 3.
            # Pin these readers too so host updates reach the same module.
            if line.find(b"[") >= 0 and (line.find(b"c[0x4]") >= 0 or line.find(b"c[0x3]") >= 0):
                ensure(current, "Unattributed device-global reference")
                refs.add(current)
        ensure(proc.wait() == 0 and count > 0, f"Failed disassembly scan of part {i}")
    # Other entries in the image can hide a missing template in the count.
    owners = pins["names"](folder / f"part{i}.syms")
    missing = owners - seen
    if missing:
        image = "discovery image" if probe else "object disassembly"
        raise ValueError(f"Incomplete {image} for part {i}. Missing assigned name {min(missing)}")
    report = [f"#functions {count}", pins["owner_tag"](owners), *sorted(refs)]
    (folder / f"p{i}.gl").write_text("\n".join(report) + "\n")
    return refs & owners
pins = dict(owner_tag=owner_tag, names=names)
ROOT = Path.cwd()
def write_ptx(nfn=64, nfma=1024):
    assert nfn % 2 == 0
    header = """.version 8.7
.target sm_90a
.address_size 64
.visible .const .align 4 .b8 pattern[1024];
"""
    generated = [header]
    for i in range(nfn):
        s = f"""\
.visible .entry _Z5benchILi{i}EEvPf(.param .u64 ptr) {{
   .reg .u64 %p;
   .reg .f32 %x, %y, %z;
   ld.param.u64 %p, [ptr];
   ld.global.f32 %x, [%p];
   ld.global.f32 %y, [%p+4];
"""
        if i % 2:
            s+=f"   ld.const.f32 %z, [pattern+{4*i}];\n"
        else:
            s+=f"   ld.global.f32 %z, [%p+{4*i+8}];\n"
        s+="   fma.rn.f32 %x, %x, %y, %z;\n"*nfma
        s+="   st.global.f32 [%p], %x;\n   ret;\n}\n"
        generated.append(s)
    Path("fixture.ptx").write_text("".join(generated))
    return {f"_Z5benchILi{i}EEvPf" for i in range(nfn)}

def emit(*fields):
    print(json.dumps(fields),flush=True)

def prepare():
    emit('environment',sys.version,sp.check_output(["cuobjdump","--version"],text=True))
    all_names = write_ptx()
    sp.run(["ptxas","-arch=sm_90a","-O2","fixture.ptx","-o","fixture.cubin"],check=True,timeout=65)
    data=sp.check_output(["cuobjdump","-sass","fixture.cubin"],timeout=30)
    seen=set()
    readers=set()
    for line in data.splitlines():
        if b'Function :' in line:
            current=line.split()[2].rstrip(b':').decode()
            seen.add(current)
        if b'c[0x3]' in line or b'c[0x4]' in line:
            readers.add(current)
    emit('fixture',len(data),data.count(b'\n'),data.count(b'FFMA'),len(seen),len(readers),
         hashlib.sha256(data).hexdigest(),len(Path('fixture.cubin').read_bytes()))
    assert seen==all_names and 0<len(readers)<len(seen) and data.count(b'FFMA')>=64*1024
    for i in range(1,5):
        os.link('fixture.cubin',f'p{i}.cubin')
        Path(f'part{i}.syms').write_text('\n'.join(sorted(all_names))+'\n')
    report='\n'.join([f'#functions {len(seen)}',owner_tag(all_names),*sorted(readers)])+'\n'
    return readers,report

def times():
    kids=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.perf_counter(),time.process_time(),kids.ru_utime+kids.ru_stime

def trial(pool,workers,fn,want):
    t0=times()
    out=list(pool.map(lambda i: fn(ROOT,i,True),range(1,workers+1)))
    t1=times()
    for i,result in enumerate(out,1):
        assert result==want[0]
        assert Path(f'p{i}.gl').read_bytes()==want[1].encode()
        assert not Path(f'p{i}.sasserr').read_bytes()
    return [round((b-a)*1000,6) for a,b in zip(t0,t1)]

def main():
    assert os.environ.get('QUILL_TARGET','cpu')=='cpu'
    want=prepare()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n in (1,4):
            for k in (scanA,scanB):
                emit('warm',n,k.__name__,trial(pool,n,k,want))
        # Each combination has 8 blocks. Rotate 1/4 threads, A/A vs A/B, and ABBA vs BAAB.
        for r in range(8):
            for n in ((4,1) if r%4 in (0,3) else (1,4)):
                for arm in ('AB' if r%4 in (0,1) else 'BA'):
                    order='ABBA' if r%2==0 else 'BAAB'
                    calls={'A':scanA,'B':scanB if arm=='B' else scanA}
                    results=[trial(pool,n,calls[c],want) for c in order]
                    emit('row',r,n,arm,order,results)
    emit('done',8)

if __name__=='__main__': main()
