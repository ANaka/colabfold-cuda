"""Assemble four C295 synthetic dense F16 controls. Does not compile or execute code."""
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[3]/'af3/src'
REV = '2e447cba4ea844e8393c8763cc7e4c3fe07500a0'
FILES = {
    'denoisegemm90.cuh': '71ec54d328e6d84b37750658e0d30331ea6f9024eb9d90dcfa518ccb00eb80c9',
    'upswiglu90.cuh': '3e33eab6df8df4d2b9bbe3cbbefcdb3a0368fc7f94361cb2d78311ddb919b52c',
    'flash90.cuh': 'f5d90095ed373a00ee14c97ccf5f77ec3c26dcff23c1e3ad247dc9a4efde7d3b',
    'common.cuh': '1ea2b99e9cb01fb8cc1bb5342bfb00201b740180ca0c26bcb4211fa9e4e11005',
}
RANGES = {
    'q': ('denoisegemm90.cuh',3685,3810),
    'u': ('upswiglu90.cuh',2554,2666),
    'o': ('denoisegemm90.cuh',3419,3548),
}
NAMES = {
    'q':'_ZN7dgemm9016f16Tile192ZeroYKILi4ELi768ELb1EEEvNS_8F16N256PE',
    'u':'_ZN6upsw9019upSwigluF16_2Wg192KILi4ELi768ELi1EEEvNS_7PParamsE',
    'o':'_ZN7dgemm9015f16ZeroY1WgN96KILi8ELi768ELb1ELb1ELi4EEEvNS_6ZeroYPE',
    'd':'_ZN7dgemm9015f16ZeroY1WgN96KILi8ELi1536ELb1ELb1ELi4EEEvNS_6ZeroYPE',
}

def _read():
    files={}
    for name, digest in FILES.items():
        f=SRC/name
        b=f.read_bytes()
        if f.resolve()!=f or sha256(b).hexdigest()!=digest:
            raise ValueError('Expected pinned C295 header '+name)
        files[name]=b.decode().splitlines(keepends=True)
    return files

def _slice(lines, *ranges):
    return ''.join(''.join(lines[first-1:last]) for first,last in ranges)

def _kernels(files):
    return {k:_slice(files[name],(lo,hi)) for k,(name,lo,hi) in RANGES.items()}

def kernels():
    """Exact templates including their final newline. Both O and D use the 'o' template."""
    return _kernels(_read())

def source():
    files=_read()
    g=files['denoisegemm90.cuh']
    s=files['upswiglu90.cuh']
    k=_kernels(files)
    return '\n'.join([
        '// C295 '+REV+' synthetic F16 control kernels and host launch API',
        '#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_fp16.h>',
        '#include <dlfcn.h>\n#include <stdint.h>\n#include <cstdio>\n#include <cstdlib>\n#include <type_traits>',
        _slice(files['common.cuh'], (2415,2421)),
        '#define LF_FL90 1\nnamespace fl90 {',
        _slice(files['flash90.cuh'], (86,86)),
        '} // namespace fl90',
        'namespace dgemm90 {',
        _slice(g, (29,43),(45,69)),
        _slice(g, (98,109),(118,128),(145,157),(299,311),(367,388),(418,472),(939,990)),
        '#endif // __CUDA_ARCH_FEAT_SM90_ALL',
        k['o'], k['q'],
        '} // namespace dgemm90',
        'namespace upsw90 {',
        _slice(s, (62,83),(103,109),(218,247)),
        '#endif // __CUDA_ARCH_FEAT_SM90_ALL',
        _slice(s, (618,626)), k['u'],
        '} // namespace upsw90',
        (HERE/'launch.inc').read_text()
    ])

if __name__=='__main__':
    print(source(),end='')
