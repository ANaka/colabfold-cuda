"""Produce an isolated two-kernel TMA reuse fixture from pinned C288."""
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
    for row in (HERE/'c288.sha256').read_text().splitlines():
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
    hinted=once(ref,'template <bool GATE = true,','template <int Priority, bool GATE = true,')
    hinted=once(hinted,' tin90K(',' priorityK(')
    # Select exactly one half of the live 128-channel output at compile time.
    # The reference and the other 64 channels use the original store instruction.
    lines=s.splitlines(True)
    store=''.join(lines[778:780])
    assert store.count('store3(')==2
    pos=s.index('auto planes64H =')
    assert s.count(store,s.index('auto planes64H ='),s.index('auto planes64H =')+6000)==1
    k=hinted.index(store,hinted.index('auto planes64H ='))
    body='''              if constexpr (blk == Priority) {
                static_assert(PTRIM && HALF_G && !F16OUT && !GATE && !E8 && EDGE);
                uint64_t policy;
                asm("createpolicy.fractional.L2::evict_last.b64 %0, %1;" : "=l"(policy) : "f"(1.f));
                auto preferred = [&](const CUtensorMap* map, uint32_t addr) {
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4}], [%1], %5;"
                     :: "l"(map), "r"(addr), "r"(j0), "r"(i), "r"(64 * blk), "l"(policy) : "memory");
                };
                preferred(tail ? maEdge : &p.ma, st);
                preferred(tail ? mbEdge : &p.mb, st + 8192u);
              } else {
'''+''.join('  '+l for l in store.splitlines(True))+'''              }
'''
    hinted=hinted[:k]+body+hinted[k+len(store):]
    inputs=header+ref+hinted+f'''
constexpr auto ref = tin90K<{args}>;
constexpr auto early = priorityK<0, {args}>;
constexpr auto late = priorityK<1, {args}>;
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
    flip=sl(c,35,160).replace('contract4sK(', 'cross4sK(')
    flip=once(flip,'    const int r = t - c * per;', '''    const int r = t - c * per;
    // Only instantiated by the 128-channel 400x400 fixture, MT=4, NT=2.
    c ^= 64;''')
    ctr=once(ctr,'} // namespace ctr4s',flip+'} // namespace ctr4s')
    return inputs+helpers+ctr

def sources():
    return {'plane.cu': (dev()+(HERE/'vmm.inc').read_text().replace('#pragma once','')+(HERE/'main.inc').read_text()).encode()}

if __name__=='__main__':
    assert __debug__
    print(sources()['plane.cu'].decode(),end='')
