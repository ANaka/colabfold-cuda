"""WARP's four-map gate layout on the paired arithmetic from QT16.

Only the shared-memory stride, ONES initialization, fourth/fifth gate
addresses and the extra map argument change. The gate TMA payload is still
30 KiB even though two SW128 planes require four KiB of row padding.
"""
from hashlib import sha256
from pathlib import Path
import runpy

QT = Path(__file__).resolve().parents[1] / 'qt16'
ORIGINAL = '8c34c30f68e75cd600ee6cf45862e71e769d4093491700370893dc8f47835fc8'


def candidate(text):
    code = runpy.run_path(str(QT / 'kernel.py'))['candidate'](text)
    if sha256(code.encode()).hexdigest() != ORIGINAL:
        raise ValueError('expected the original five-map QT16 kernel')

    def change(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError('four-map conversion expected one instance of ' + old)
        code = code.replace(old, new)

    change('KV_SLOT = 4 * PLANE128', 'KV_SLOT = 3 * KV_B + 2 * PLANE128')
    change('LayQT16::BYTES == 214120', 'LayQT16::BYTES == 220264')
    change('// LAST_W=48. p.mq32/p.mq are SW128 depth 3/2, p.mg/g2 are dense depth 3/2,',
           '// LAST_W=48. p.mq32/p.mq are SW128 depth 3/2. G uses p.mg (dense 3) and p.mq (SW128 2).')
    change('const __grid_constant__ Params p, const __grid_constant__ CUtensorMap g2',
           'const __grid_constant__ Params p')

    begin = code.index('  // The fourth plane is padding')
    end = code.index('  asm volatile("fence.proxy.async.shared::cta;', begin)
    change(code[begin:end], _ONES)
    change('tma3(dst + 3 * KV_B, &g2,   gate,', 'tma3(dst + 3 * KV_B, &p.mq, gate,')

    # Only WG1/3 use the two SW128 gate planes. Both rows owned by a lane
    # share the XOR phase because the row indices differ by eight.
    change('    const int i0 = qOff + ql, i1 = i0 + 8;\n    acc.checkOvf(',
           '    const int gatePitch = (wg & 1) ? 64 : D;\n'
           '    const int gateXor = (wg & 1) ? ((ql & 7) << 3) : 0;\n'
           '    const int i0 = qOff + ql, i1 = i0 + 8;\n    acc.checkOvf(')
    change('Gs + ql * D + e', 'Gs + ql * gatePitch + (e ^ gateXor)')
    change('Gs + (ql + 8) * D + e', 'Gs + (ql + 8) * gatePitch + (e ^ gateXor)')
    change('  const uint8_t* gBase = smem + L::KV_OFF;\n', _GATE)
    for job in ('A', 'B'):
        change(f'reinterpret_cast<const half*>(gBase + gate{job} * L::KV_SLOT + plane{job} * KV_B)',
               f'gatePlane(gate{job}, plane{job})')
    return code


_ONES = r'''  // One 256-thread group per active 8 KiB plane, repeated at each
  // 34 KiB stride. Leave the gate-only padding uninitialized.
  static_assert(L::THREADS == 3 * 64 * 4 && L::KV_SLOT == 34 * 1024, "QT16 SW128 layout");
  const int initPlane = tid >> 8;
  const int initRow = (tid >> 2) & 63;
  const int initChunk = 6 ^ (initRow & 7);
  const int initOffset = initPlane * L::PLANE128 + initRow * 128 + (initChunk << 4);
#pragma unroll
  for (int s = 0; s < NKV; ++s)
    reinterpret_cast<uint32_t*>(smem + L::KV_OFF + s * L::KV_SLOT + initOffset)[tid & 3] = 0x1c001c00u;
'''

_GATE = r'''  const uint8_t* gBase = smem + L::KV_OFF;
  auto gatePlane = [&](int gate, int plane) __attribute__((always_inline)) {
    const int off = plane < 3 ? plane * KV_B : 3 * KV_B + (plane - 3) * L::PLANE128;
    return reinterpret_cast<const half*>(gBase + gate * L::KV_SLOT + off);
  };
'''
