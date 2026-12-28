"""Stand-alone generated CUDA arithmetic for testing the symbol reader.

No host program, workload inputs, executable launches or GPU. Compile PTX with
relocatable device code to obtain weak template helpers, then assemble one image.
"""
from pathlib import Path
import hashlib
import subprocess as sp


def code(n=16,steps=32):
    source=['''#include <stdio.h>
__device__ unsigned tick;
__constant__ float scale[256];

template<int Tag>
__noinline__ __device__ float muladd(float x,float y,int i) {
    if constexpr (Tag%3==0) x+=scale[i&255];
    if constexpr (Tag%3==1) x+=atomicAdd(&tick,1);
    #pragma unroll
    for (int k=0; k<24; ++k) x=__fmaf_rn(x,y,(float)Tag+k);
    return x;
}

template<int Tag>
__noinline__ __device__ float secondary(float x,int i) {
    return __fmaf_rn(x,(float)i,0.5f);
}
''']
    for i in range(n):
        prefix='static ' if i<3 else ''
        source.append(f'{prefix}__global__ void calc{i}(float *p) {{')
        source.append('    int t=threadIdx.x; float x=p[t],y=p[t+513];')
        if i<137:source.append(f'    x=muladd<{i%3}>(x,y,t);')
        elif i%4==0:source.append('    x+=scale[t&255];')
        elif i%4==1:source.append('    x+=atomicAdd(&tick,1);')
        if i<19:source.append(f'    x=secondary<{i}>(x,t);')
        source.append('    #pragma unroll')
        source.append(f'    for (int k=0; k<{steps}; ++k) x=__fmaf_rn(x,y,{i+1}.0f);')
        if i==0:source.append('    if (t==59) printf("%g",x);')
        source.append('    p[t]=x;\n}')
        if prefix:source.append(f'extern "C" const void *address{i}() {{return reinterpret_cast<const void *>(calc{i});}}')
    return '\n'.join(source)+'\n'


def build(n=16,steps=32):
    src=Path('arith.cu')
    src.write_text(code(n,steps))
    ptx=Path('arith.ptx')
    image=Path('arith.cubin')
    for cmd in (['nvcc','-std=c++17','-O2','-arch=sm_90a','-rdc=true','-ptx',src,'-o',ptx],
                ['ptxas','-O2','-arch=sm_90a',ptx,'-o',image]):
        p=sp.run(cmd,capture_output=True,timeout=275)
        if p.returncode or b'C7512' in p.stderr:
            raise RuntimeError(p.stderr[:580])
    return image.resolve(),[hashlib.sha256(path.read_bytes()).hexdigest() for path in (src,ptx,image)]
