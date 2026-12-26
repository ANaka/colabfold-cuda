"""Isolated C295 prototypes. W-only, inputs plus W, and input-only for parity."""
from pathlib import Path
import runpy,re
HERE=Path(__file__).resolve().parent
ctl=runpy.run_path(str(HERE/'controls/source.py'))
names=ctl['NAMES']
kernels=ctl['kernels']()
core='''#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint64_t wide_core(uint32_t a) {
  return ((uint64_t)(a >> 4) & 16383ull) | (8ull << 16) | (64ull << 32);
}
#endif
'''
spec={'q':'<4,768,true>', 'u':'<4,768,1>', 'o':'<8,768,true,true,4>', 'd':'<8,1536,true,true,4>'}
def variant(k,arm):
    assert k in 'quo' and arm in (1,2,4)
    weights=arm!=4
    act=arm!=1
    s=kernels[k]
    kernel={'q':'f16Tile192ZeroYK','o':'f16ZeroY1WgN96K','u':'upSwigluF16_2Wg192K'}[k]
    assert s.count(kernel+'(')==1
    s=s.replace(kernel+'(',f'panel{k}{arm}(')
    changed={'W':0,'X':0,'removed':0}
    lines=[]
    for line in s.splitlines(True):
        if 'tma_load_2d(' in line:
            op='W' if '&p.tmW' in line else 'X'
            assert '&p.tm'+op in line
            if (op=='W' and weights) or (op=='X' and act):
                if op=='W' and '+ 96 * BK * 2' in line:
                    assert k!='o' and line.endswith('n0 + 96);\n')
                    changed['removed']+=1
                    continue
                pat=r', ((?:s|nxtCh|0) \* BK|0), (n0|m0)\);'
                line,n=re.subn(pat,r', (\1) * 4, \2 / 8);',line)
                assert n==1,line
                changed[op]+=1
        lines.append(line)
    assert changed['W']==(0 if not weights else 3),changed
    assert changed['removed']==(3 if weights and k!='o' else 0),changed
    assert changed['X']==(0 if not act else (4 if k=='u' else 3)),changed
    s=''.join(lines)
    if weights:
        s=s.replace('desc_sw128(smem_u32(sB))','wide_core(smem_u32(sB))')
        s=s.replace('desc_sw128(b0)','wide_core(b0)')
        for n in [2,4,6]:
            s=s.replace('dB + '+str(n)+'ull','dB + '+str(n*8)+'ull')
            s=s.replace('wide_core(b0) + '+str(n)+'ull','wide_core(b0) + '+str(n*8)+'ull')
        assert s.count('wide_core(')==(4 if k=='u' else 1)
    if act and k=='o':
        assert s.count('desc_sw128(smem_u32(sA))')==1
        s=s.replace('desc_sw128(smem_u32(sA))','wide_core(smem_u32(sA))')
        for n in [2,4,6]:s=s.replace('dA + '+str(n)+'ull','dA + '+str(8*n)+'ull')
    if act and k=='u':
        assert s.count('out + (size_t)row * p.Hd + c0 + tig * 8;')==1 and s.count('dst + gg * 32')==1
        s=s.replace('out + (size_t)row * p.Hd + c0 + tig * 8;', 'out + 8 * ((size_t)(row >> 3) * p.Hd + c0 + tig * 8 + (row & 7));')
        s=s.replace('dst + gg * 32','dst + gg * 256')
    ns='upsw90' if k=='u' else 'dgemm90'
    return 'namespace '+ns+' {\n'+s+'}\n'

def device():
    # Match the original constant-bank slots for the status flag in C295 p0.
    s='#include <cuda/annotated_ptr>\n__device__ __align__(16) unsigned long long LF_DT_OFF[2];\n'
    s+=ctl['source']()+'\n'+core
    for arm in (1,2,4):
        for k in 'quo':s+=variant(k,arm)
    s+='\nnamespace wide200 {\n'
    for arm in (1,2,4):
        for k in 'quod':
            ns='upsw90' if k=='u' else 'dgemm90'
            s+=f'constexpr auto {k}{arm} = {ns}::panel{"o" if k=="d" else k}{arm}'+spec[k]+';\n'
    return s+'}\n'+(HERE/'writers/writers.inc').read_text()

def sources():return {'plane.cu':(device()+'\n'+(HERE/'main.inc').read_text()).encode()}

if __name__=='__main__':print(sources()["plane.cu"].decode(),end='')
