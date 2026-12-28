"""Generate and link standalone synthetic floating-point add kernels, no application inputs."""
import subprocess as sp
import re,json,hashlib
from pathlib import Path
def sha(b):return hashlib.sha256(b).hexdigest()
def emit(*fields):print(json.dumps(fields),flush=True)
def call(*args):
    return sp.check_output(args,stdin=sp.DEVNULL,timeout=35)

FLAGS=('LF_FL_PVOVF','TOK_S192_OVF_MASK','TOK_S192_OVF_MAX')
def generate(tag,nfiles,n,variants):
    objects=[]
    counts=n if isinstance(n,list) else [n]*nfiles
    assert len(counts)==nfiles
    expected={'add_one_x':sum(counts)}
    genids=[]
    for f in range(nfiles):
        text='.version 8.7\n.target sm_90a\n.address_size 64\n'
        if f==0:
            text+=''.join(f'.visible .global .align 4 .u32 {s};\n' for s in (*FLAGS,'qb_ptr_a','qb_ptr_b'))
        for i in range(counts[f]):
            sym='_Z9add_one_xILi'+str(i+sum(counts[:f]))+'EEvPf'
            width=4*(1+(i%variants))
            text+=f""".visible .entry {sym}(.param .u64 buf, .param .align 4 .b8 extra[{width}]) {{
    .reg .u64 p;
    .reg .f32 x;
    ld.param.u64 p, [buf];
    ld.global.f32 x,[p];
    add.rn.f32 x,x,0f3f800000;
    st.global.f32 [p], x;
    ret;
}}
"""
        pt=Path(f'{tag}{f}.ptx')
        pt.write_text(text)
        out=pt.with_suffix('.o')
        call('ptxas','-c','-O3','-arch=sm_90a',str(pt),'-o',str(out))
        objects.append(out)
        genids.append([sha(pt.read_bytes()),sha(out.read_bytes())])
    exe=Path(tag+'.cubin')
    call('nvlink','-arch=sm_90a','-o',str(exe),*map(str,objects))
    raw=call('cuobjdump','-symbols',str(exe))
    data=[]
    for p in [exe]+objects:
        r=call('cuobjdump','-res-usage',str(p))
        rows=re.findall(rb'Function ([^:\s]+):\s+([^\n]+)',r)
        data.append([len(rows),len(set(v for k,v in rows)),len(r),sha(r)])
    emit('fixture',tag,nfiles,n,variants,genids,sha(exe.read_bytes()),[len(raw),len(raw.splitlines()),raw.count(b'STT_OBJECT'),sha(raw)],data)
    return (exe,objects,expected,2)
