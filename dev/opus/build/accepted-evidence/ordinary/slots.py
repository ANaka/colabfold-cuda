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

def source(root,readers,steps):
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
    code+=''.join(f'  demo<{k}><<<1,32>>>(a);\n' for k in range(128))
    code+='}\nint main(){return 0;}\n'
    (p/'af3.cu').write_text(code)
    return sha(code.encode())

def inspect(root):
    exe=str(root/'cf-af3-sp')
    usage=call('cuobjdump','-res-usage',exe)[0]
    resources=re.findall(r'Function ([^:\s]+):\s+([^\n]+)',usage)
    assert len(resources)==len(dict(resources))==128
    rows={}
    for block in call('cuobjdump','-sass',exe)[0].split('Function : ')[1:]:
        key=block.splitlines()[0].strip()
        words=re.findall(r'/\* 0x([0-9a-f]{16}) \*/',block)
        assert words and len(words)%2==0 and key not in rows
        i=int(re.search(r'demoILi(\d+)E',key)[1])
        rows[key]=(i,len(words)//2,sha(''.join(words).encode()),dict(resources)[key])
    assert len(rows)==128 and {r[0] for r in rows.values()}==set(range(128))
    return rows

def fingerprint(records):
    return sha(json.dumps(records,sort_keys=True).encode())

def notation(symbols):
    return ''.join(s+'\n' for s in sorted(symbols))

py=[sys.executable,'-IBS']
def build(src,dest,seed,arm,parts,previous=None):
    opts=['--src',src,'--slot',dest,'--parts',str(parts),'--jobs','4','--nvcc-threads','1','--split-compile','1']
    if seed is not None:opts+=['--pin-hints',seed]
    if previous is not None:opts+=['--previous',previous,'--overlap-front-end']
    compiler='original.py' if arm=='A' else 'warp-split.py'
    def cpu():
        times=resource.getrusage(resource.RUSAGE_CHILDREN)
        return round((times.ru_utime+times.ru_stime)*1e9)
    c=cpu()
    status,elapsed=call(*py,compiler,*opts)
    cpu_ns=cpu()-c
    if previous is not None:
        assert status.count('Overlapped inventory verified')==1 and 'discarding provisional objects' not in status
        assert status.count('front checked')==1+status.count('Repeating with')
    replay,replay_ns=call(*py,compiler,'--replay',dest)
    assert '128 template declarations' in replay
    rows=inspect(dest)
    owners=[set((dest/f'.sp/part{k}.syms').read_text().split()) for k in range(parts+1)]
    assert set.union(*owners)==set(rows) and sum(map(len,owners))==128
    assert set((dest/'.sp-pin').read_text().split())==owners[0]
    tally=[sum(rows[k][1] for k in group) for group in owners]
    gl=[(dest/f'.sp/p{i}.gl').read_text().splitlines() for i in range(1,parts+1)]
    assert all(lines[0]==f'#functions {len(o)}' and lines[1:]==['#owners-sha256 '+sha('\n'.join(sorted(o)).encode())] for lines,o in zip(gl,owners[1:]))
    data=[elapsed,cpu_ns,replay_ns,status.count('Repeating with'),status.count('Compiled part '),
          list(map(len,owners)),tally,fingerprint(rows),fingerprint([sorted(o) for o in owners]),fingerprint(gl)]
    return data,rows,owners[0]
