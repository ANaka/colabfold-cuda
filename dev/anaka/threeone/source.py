"""Extract the unmodified C288 reference and generate two synthetic schedules."""
from pathlib import Path
from hashlib import sha256
import runpy

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
PIN = {
    'af3/src/common.cuh': 'c2720cf3f451cbf5f10e6b1d0f4e5231f537501adf4b374a98ab84c7e40a1da4',
    'af3/src/flash.cuh': 'ce9eaed9cce6b6b7cf395ef397bd717f4f8e004db71b8450d49e4bda54243dd0',
    'af3/src/flash90.cuh': 'c34a89a2e05baa177eae1ffecebda1409bce87447b5c4dd9acd42ed85a5b1d9c',
    'dev/opus/build/warp-quick.py': '1d10aeabc9a655fe49e3f1c18bf7ddb1bdec468b90f9fa1f23f361a16d3064c2',
}

def sub(s, a, b, count=1):
    assert s.count(a) == count, (a, s.count(a))
    return s.replace(a, b)

def device():
    files = {}
    for k, v in PIN.items():
        assert (BASE/k).resolve() == BASE/k
        files[k] = (BASE/k).read_bytes()
        assert sha256(files[k]).hexdigest() == v
    gen = runpy.run_path(str(BASE / 'dev/opus/build/warp-quick.py'))
    src = files['af3/src/flash90.cuh'].decode()
    lines = src.splitlines(True)
    def sl(a, b):
        return ''.join(lines[a-1:b])

    header = gen['heads'](files, 'flash90', src, 'flash90K')
    header = sub(header, 'extern __device__ unsigned LF_FL_PVOVF;', '__device__ unsigned LF_FL_PVOVF;')
    assert 'warpPV16(' in header and 'void tma4(' in header
    ref = sl(1297, 2801)
    assert ref.count('flash90K(') == 1 and ref.endswith('#endif\n}\n')
    args = sl(3730, 3730).split('flash90K<')[1].split('>;')[0]
    for key, value in [('LAST < BK','true'), ('LAST','16'), ('usePipe','true'), ('EF','24'), ('useErel','true')]:
        args = sub(args, key, value)
    names = sl(1297,1297).strip()[len('template <'):-1].split(', ')
    vals = args.split(', ') + ['false']
    assert len(names) == len(vals) == 26 and names[-1] == 'bool HACC_PV_T = false'
    decl = ''.join(('  using OT = half;\n' if key == 'class OT'
                    else '  constexpr ' + key.split(' = ')[0] + ' = ' + value + ';\n')
                   for key, value in zip(names, vals))
    stock = header + ref + '''
constexpr auto Reference = flash90K<''' + args + '''>;
using RefLayout = RBLay<4, 4, 32, false, true, false, true, false, 4, 0, true, false, false, false, 2, true>;
static_assert(RefLayout::BYTES == 166000 && RefLayout::THREADS == 640);
} // namespace fl90
#include "hostmaps.inc"
namespace fl90 {
#include "helper.inc"
constexpr int ThreeBytes = 211200;
template<int PerHead>
__global__ void __launch_bounds__(640, 1) flashThree(const __grid_constant__ Params p,
                                                     const __grid_constant__ ThreeMaps m) {
'''
    producer = sl(1299,1299) + decl + sl(1300,1321) + (HERE/'prefix.inc').read_text()
    front = sl(1660,1678) + '''
  const uint32_t kvOff = __shfl_sync(~0u, wg == 3 ? 0u : 8192u, 0);
''' + sl(1684,1696) + '''
  static_assert(MASK_BIAS && !SPLIT_TAIL);
  uint32_t u = 0;
#pragma unroll 1
  for (uint32_t k = 0; k < num; ++k) {
    const unsigned j = start + k;
    const int wr = 0, wq = wg == 3 ? int(j % 3) : wg;
    const int row0 = wg == 3 ? int(4 * (j / 3)) : primaryRow(j);
    const int q0 = wq * BQ;
    constexpr bool live = true;
'''
    # Keep QK, FP32 PV, threshold recurrence, overflow and output stores.
    inner = sl(1739,2588) + sl(2599,2793) + sl(2798,2798) + sl(2800,2801)
    inner = sub(inner, 'L::O_QGS + qsl * QGB + wg * QSTR',
                'OQ + qsl * slotSize + (wg == 3 ? 13312 : wg * 4096)')
    inner = sub(inner, 'biasOffset + wq * biasPlaneBytes + t * BIAS_B',
                'biasOffset + wq * 8192 + t * panelSize', 2)
    main = sub(front + inner, 'L::O_ONES', 'OOnes', 5)
    for key in ('itemAt(', 'L::O_QGS', 'biasPlaneBytes', 'stNIter','stIsTail','paired','O_BARS'):
        assert key not in main, key
    return stock + producer + main + '} // namespace fl90\n'

def sources():
    blobs = {'three.cu': (device() + (HERE/'harness.inc').read_text()).encode()}
    for name in ['matrix.inc', 'hostmaps.inc', 'maps.inc', 'helper.inc']:
        assert (HERE/name).resolve() == HERE/name
        blobs[name] = (HERE/name).read_bytes()
    return blobs

if __name__ == '__main__':
    assert __debug__
    print(sources()['three.cu'].decode(),end='')
