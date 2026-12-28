"""CPU compiler schedule test on synthetic integer compiler fixtures. Never run outputs."""
from pathlib import Path
import resource,hashlib,json,os,re,shutil,subprocess as sp,sys,tempfile,time

def emit(*args):
    print(json.dumps(args),flush=True)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def call(*args):
    t=time.monotonic_ns()
    result=sp.run(args,stdin=sp.DEVNULL,capture_output=True,text=True,timeout=130)
    elapsed=time.monotonic_ns()-t
    if result.returncode:
        print(args,result.stdout[-1350:],result.stderr[-1350:],file=sys.stderr)
        result.check_returncode()
    assert 'C7512' not in result.stderr
    return result.stdout,elapsed

def snapshots(root):
    return {str(p.relative_to(root)):(p.stat().st_mtime_ns,sha(p.read_bytes()))
            for p in root.rglob('*') if p.is_file()}

def source(root,readers,steps,total):
    # Use the empty scaffolding required by the upstream compiler smoke test.
    for name in ('af3/src','cpp/featurise','ef2/src','af2/src','plm'):
        d=root/name
        d.mkdir(parents=True,exist_ok=True)
        (d/'empty.h').write_text('#pragma once\n')
    (root/'cpp/featurise/standalone.cpp').write_text('int host_value(int a){return a+1;}\n')
    p=root/'af3/src'
    (p/'fp8_extra.cuh').write_text('#pragma once\n')
    (p/'fp8pair.cu').write_text('#include "fp8_extra.cuh"\nint unused_peer(int i){return i*5;}\n')
    code="""#include <cuda_runtime.h>
__device__ int counter;
struct Param { unsigned* p; };
template<int C>
__global__ void demo(const __grid_constant__ Param a) {
    if constexpr(C < READERS) atomicAdd(&counter,1);
    unsigned x = a.p[threadIdx.x] ^ C;
    #pragma unroll
    for(int i=0;i<STEPS;++i) x=(x^(x>>11))*1664525u+C+1;
    a.p[threadIdx.x]=x;
}
void launch(Param a) {
""".replace('READERS',str(readers)).replace('STEPS',steps)
    code+=''.join(f'  demo<{k}><<<1,32>>>(a);\n' for k in range(total))
    code+='}\nint main(){return 0;}\n'
    (p/'af3.cu').write_text(code)
    return sha(code.encode())

def inspect(root,total):
    exe=str(root/'cf-af3-sp')
    usage=call('cuobjdump','-res-usage',exe)[0]
    resources=re.findall(r'Function ([^:\s]+):\s+([^\n]+)',usage)
    assert len(resources)==len(dict(resources))==total
    rows={}
    for block in call('cuobjdump','-sass',exe)[0].split('Function : ')[1:]:
        key=block.splitlines()[0].strip()
        words=re.findall(r'/\* 0x([0-9a-f]{16}) \*/',block)
        assert words and len(words)%2==0 and key not in rows
        i=int(re.search(r'demoILi(\d+)E',key)[1])
        rows[key]=(i,len(words)//2,sha(''.join(words).encode()),dict(resources)[key])
    assert len(rows)==total and {r[0] for r in rows.values()}==set(range(total))
    return rows

def fingerprint(records):
    return sha(json.dumps(records,sort_keys=True).encode())

def notation(symbols):
    return ''.join(s+'\n' for s in sorted(symbols))

py=[sys.executable,'-IBS']
