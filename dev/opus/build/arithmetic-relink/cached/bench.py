"""Arithmetic-only incremental compilation. No generated program is executed."""
import hashlib,json,os,re,shutil,subprocess,time
from pathlib import Path

def emit(*row):
    print(json.dumps(row),flush=True)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def digest(path):
    return sha(Path(path).read_bytes())

def run(*args):
    p=subprocess.run(args,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=65)
    if p.returncode:
        print(args,p.stdout[-300:],p.stderr[-1100:],file=__import__('sys').stderr)
        p.check_returncode()
    assert 'C7512' not in p.stderr
    return p.stdout

n=118
pick=41
nvcc=['nvcc','-std=c++17','-O2','-gencode=arch=compute_90a,code=sm_90a','-static-global-template-stub=false']
def plan(edited):
    return [(i,int(edited and i==pick)) for i in range(n)]

def getter(i,r):
    return f"access_{i}_{r}"

def kernel(i,r):
    return f"_Z7add_oneILi{i}ELi{r}EEvPf"

def cuda(keys):
    code = """template<int I, int Revision> __global__ void add_one(float *p) {
    p[0] += float(1 + I + Revision * 256);
}
"""
    return code + ''.join(f'extern "C" const void *{getter(i,r)}() {{ return reinterpret_cast<const void *>(add_one<{i},{r}>); }}\n' for i,r in keys)

def driver(keys):
    decl=''.join(f'extern "C" const void *{getter(i,r)}();\n' for i,r in keys)
    slots=',\n'.join('    '+getter(i,r) for i,r in keys)
    return '#include <cuda_runtime_api.h>\n'+decl+"""
using Get = decltype(&access_0_0);
extern "C" {
Get entries[] = {
"""+slots+"""
};
cudaError_t enqueue(unsigned index, float *p) {
    if (index >= sizeof(entries)/sizeof(*entries)) return cudaErrorInvalidValue;
    const void *const entry = entries[index]();
    cudaError_t status = cudaFuncSetAttribute(entry, cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);
    if (status != cudaSuccess) return status;
    void *args[] = {&p};
    return cudaLaunchKernel(entry, dim3(1), dim3(1), args, 1024, nullptr);
}
}
int main() { return 0; }
"""

def prepare():
    for word,keys in [('base',plan(False)),('full',plan(True)),('add',[(pick,1)])]:
        Path(word+'.cu').write_text(cuda(keys))
        if word!='add':Path(word+'.cpp').write_text(driver(keys))

def compile_cuda(tag):
    run(*nvcc,'-c',tag+'.cu','-o',tag+'.o')

def compile_host(tag):
    include=Path(shutil.which('nvcc')).resolve().parents[1]/'include'
    run('g++','-std=c++17','-O2','-fdump-tree-optimized='+tag+'.tree','-I'+str(include),'-c',tag+'.cpp','-o',tag+'.host.o')

def link(name,host,*tags):
    run(*nvcc,'-Xlinker','--emit-relocs',host+'.host.o',*[t+'.o' for t in tags],'-o',name+'.elf')

def files():
    for tool in ['g++','nvcc','nm','readelf','cuobjdump']:
        emit('version',tool,run(tool,'--version').splitlines()[:4])
    emit('count',n,pick,os.cpu_count())
    prepare()
    for k in ('base','full','add'):
        compile_cuda(k)
        if k!='add':compile_host(k)
    link('base','base','base')
    link('full','full','full')
    link('partial','full','base','add')
    link('reverse','full','add','base')
