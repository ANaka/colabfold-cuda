"""Build synthetic relocatable CUDA host objects, without running the resulting binaries."""
import hashlib, json, re, subprocess
from pathlib import Path

def emit(*fields):
    print(json.dumps(fields), flush=True)

def call(*args):
    return subprocess.check_output(args, stdin=subprocess.DEVNULL, timeout=90)

def sha(data):
    return hashlib.sha256(data).hexdigest()

FLAGS=('LF_FL_PVOVF','TOK_S192_OVF_MASK','TOK_S192_OVF_MAX','qb_ptr_a','qb_ptr_b')
NVCC=['nvcc','-std=c++17','-O2','-gencode=arch=compute_90a,code=sm_90a']

def generate(tag,nfiles,n,variants):
    assert variants==1
    objects,ids=[],[]
    expected={'add_one_x':n*nfiles}
    for f in range(nfiles):
        text="template<int N> __global__ void add_one_x(float *v) { v[0] += 1.0f; }\n"
        text+="".join(f"template __global__ void add_one_x<{f*n+i}>(float *);\n" for i in range(n))
        if f==0:
            text+='extern "C" {\n'+''.join(f"__device__ unsigned {s};\n" for s in FLAGS)+'}\nint main() { return 0; }\n'
        src=Path(f"{tag}{f}.cu")
        src.write_text(text)
        obj=src.with_suffix(".o")
        call(*NVCC,"-dc",str(src),"-o",str(obj))
        objects.append(obj)
        ids.append([sha(src.read_bytes()),sha(obj.read_bytes())])
    exe=Path(tag+".elf")
    call(*NVCC,*map(str,objects),"-o",str(exe))
    raw=call("cuobjdump","-symbols",str(exe))
    data=[]
    for p in [exe]+objects:
        d=call("cuobjdump","-res-usage",str(p))
        rows=re.findall(rb"Function ([^:\s]+):\s+([^\n]+)",d)
        data.append([len(rows),len(set(val for _,val in rows)),len(d),sha(d)])
    emit("fixture",tag,nfiles,n,variants,ids,sha(exe.read_bytes()),[len(raw),len(raw.splitlines()),raw.count(b"STT_OBJECT"),sha(raw)],data)
    return exe,objects,expected,2
