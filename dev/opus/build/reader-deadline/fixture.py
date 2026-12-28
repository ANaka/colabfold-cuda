"""Self-generated arithmetic compiler fixtures. No GPU calls or target execution."""
from pathlib import Path
import hashlib
import subprocess as sp

def sizes(case):
    if case=='small':return [64]*32
    if case=='uniform':return [1024]*128
    if case=='uneven':return [256,512,768,1024,1280,1536]*32
    raise ValueError(case)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def fixture(case):
    loops=sizes(case)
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
""".replace('ITERS','256*(1+I%6)' if case=='uneven' else str(loops[0]))
    program+=''.join(f'extern "C" const void *address{i}() {{ return reinterpret_cast<const void *>(bench<{i}>); }}\n'
                     for i in range(len(loops)))
    src=Path(case+'.cu')
    obj=Path(case+'.o')
    src.write_text(program)
    cmd=['nvcc','-std=c++17','-O2','-gencode=arch=compute_90a,code=sm_90a',
         '-static-global-template-stub=false','-c',str(src),'-o',str(obj)]
    build=sp.run(cmd,capture_output=True,timeout=240)
    if build.returncode:raise RuntimeError(build.stderr.decode()[-600:])
    assert b'C7512' not in build.stderr
    names={f'_Z5benchILi{i}EEvPf':count for i,count in enumerate(loops)}
    return obj.resolve(),names,[digest(src.read_bytes()),digest(obj.read_bytes()),obj.stat().st_size]
