"""Self-generated arithmetic compiler fixtures. No GPU calls or target execution."""
from pathlib import Path
import hashlib
import subprocess as sp

def digest(data):
    return hashlib.sha256(data).hexdigest()

def fixture(path,n,depth):
    program="""__device__ int io_counter;
__constant__ float table[256];

template<int I>
__global__ void bench(float *p) {
    unsigned x=threadIdx.x;
    float a=p[x+I], b=p[x+257];
    float c;
    if constexpr (I%3==0) c=table[I];
    else {
        if constexpr (I%3==1) atomicAdd(&io_counter,1);
        c=p[x+512];
    }
    #pragma unroll
    for(int i=0;i<ITERS;++i) a=__fmaf_rn(a,b,c);
    p[x]=a;
}
""".replace('ITERS',str(depth))
    program+=''.join(f'extern "C" const void *address{i}() {{ return reinterpret_cast<const void *>(bench<{i}>); }}\n'
                     for i in range(n))
    path.write_text(program)
    return digest(path.read_bytes())

def build(src,obj):
    assert not obj.exists()
    sp.run(['nvcc','-std=c++17','-O2','-gencode=arch=compute_90a,code=sm_90a',
            '--threads','1','--split-compile','1','-static-global-template-stub=false',
            '-c',str(src),'-o',str(obj)],stdin=sp.DEVNULL,check=True,timeout=100)
    assert obj.is_file() and obj.stat().st_size>0
