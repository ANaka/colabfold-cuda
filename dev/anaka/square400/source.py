"""Produce an isolated BF16 tile comparison from pinned C295."""
from pathlib import Path
from hashlib import sha256
import runpy

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[2]

def once(s,key,repl):
    assert s.count(key)==1,(key,s.count(key))
    return s.replace(key,repl)

def dev():
    files={}
    for row in (HERE/'c295.sha256').read_text().splitlines():
        sha,key=row.split()
        path=BASE/key
        assert path.resolve()==path
        files[key]=path.read_bytes()
        assert sha256(files[key]).hexdigest()==sha,key
    assert len(files)==15
    quick=runpy.run_path(str(BASE/'dev/opus/build/warp-quick.py'))
    s=files['af3/src/tin90.cuh'].decode()
    header=quick['grid_headers'](files,'tin90',s,'tin90K')
    ref=quick['kernel'](s,'tin90K')
    args='false, 2, EdgeParams, true, 3, false, true, true, true, true, false, true, false, true'
    assert 'tin90K<'+args+'>' in s
    assert 'if constexpr (PTRIM && !F16OUT)' in ref
    inputs=header+ref+f'''
constexpr auto ref = tin90K<{args}>;
constexpr int Size = Lay<false,2,false,3>::SMEM;
}} // namespace tin90
'''
    def sl(name,a,b):
        return ''.join(files['af3/src/'+name].decode().splitlines(True)[a-1:b])
    t='tc8_90.cuh'
    c='ctr400s.cuh'
    helpers=sl(t,36,41)+sl(t,64,88)+'#endif\n} // namespace tc8\n'
    ctr=sl(c,13,15)+sl('ctrS_mma.inc',4,2000)+sl(c,18,32)+sl(c,35,160)+'\n} // namespace ctr4s\n'
    assert ctr.count('contract4sK(')==2 and ctr.count('namespace ctrSm {')==1
    return inputs+helpers+ctr

def sources():
    text=dev()
    for name in ('square200.inc','pinwheel.inc','main.inc'):
        text+='\n'+(HERE/name).read_text()+'\n'
    return {'plane.cu':text.encode()}

if __name__=='__main__':
    assert __debug__
    print(sources()['plane.cu'].decode(),end='')
