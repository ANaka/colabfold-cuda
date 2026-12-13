#!/usr/bin/env python3
"""Build a single production Hopper kernel and time it without building either model.

python3 dev/probes/tri90.py input --lengths 261 522 783
python3 dev/probes/tri90.py fusion --against HEAD --lengths 522 783
Pass --build-only to compile on a busy card. With --against, the first
timing is the reference and the second is the candidate. Synthetic data,
fixed specialization, no host dispatch or accuracy checks. Use whole folds
for acceptance. See tri90.cpp for the layouts.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
TARGETS = {
    'input': ('triIn90K<false,false,false,false,false,false,InEdgeParams>', 'InEdgeParams', 'smemOf<false>()'),
    'input8': ('triIn90W8K<false,false,InEdgeParams,true>', 'InEdgeParams', 'smemW8<false>()'),
    'fusion': ('triOutTrans90F16K<FEdgeParams>', 'FEdgeParams', 'F16_SMEM'),
}


def sources(root, target):
    """Select device definitions by name, leaving weight loading and host dispatch out."""
    def read(name):
        path = 'ef2/src/' + name + '.cuh'
        if isinstance(root, Path):
            return (root / path).read_text()
        return subprocess.check_output(['git', 'show', root + ':' + path], cwd=ROOT, text=True)

    tri, pair, fusion = map(read, ('triin90', 'pair90', 'pairfusion90'))

    def section(s, start, end):
        i = s.index(start)
        return s[i:s.index(end, i)]

    def struct(s, name):
        return section(s, 'struct ' + name + ' ', '\n};') + '\n};\n'

    abi = struct(tri, 'Params') + struct(tri, 'InEdgeParams') + struct(pair, 'FParams') + struct(fusion, 'FEdgeParams')
    body = '#include <cuda_fp8.h>\n#include <cstdint>\n#include <type_traits>\n'
    bf = 'template <bool HAS_MASK, bool ZF32, bool GATE, bool PF8'
    fp8 = 'template <bool I8> constexpr int smemW8()'
    body += section(tri, '#include <cuda.h>', bf)
    if target == 'input':
        body += section(tri, bf, fp8)
    if target == 'input8':
        body += section(tri, fp8, '__global__ void packK(')
    if target == 'fusion':
        body += section(pair, 'constexpr int TI =', 'template <bool ZB, bool W8 = false')
        body += section(pair, 'constexpr int G_SLOT =', 'struct GResidualParams')
        body += struct(pair, 'FParams')
        body += section(fusion, 'struct FEdgeParams ', 'inline bool triOutTrans16(')
    kernel, param, smem = TARGETS[target]
    body += f'\ntemplate __global__ void {kernel}(const __grid_constant__ {param});\n'
    body += f'extern "C" __device__ __constant__ int config[] = {{NTHR, {smem}, sizeof({param})}};\n}}\n'
    return body, abi


def cached(cache, content, cmd, ext):
    key = hashlib.sha256((content + repr(cmd)).encode()).hexdigest()
    out = cache / (key + ext)
    if out.exists():
        print(f'cached {out.name[:12]}{ext}', flush=True)
        return out
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        tmp = Path(tmp)
        src = tmp / ('probe.cu' if ext else 'probe.cpp')
        src.write_text(content)
        start = time.monotonic()
        subprocess.run([*cmd, str(src), '-o', str(tmp / 'out')], check=True)
        (tmp / 'out').replace(out)
        print(f'built {out.name[:12]}{ext} in {time.monotonic()-start:.2f} s', flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kernel', choices=TARGETS)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--against', help='reference worktree or git revision from this repository')
    parser.add_argument('--lengths', nargs='+', type=int, default=[522])
    parser.add_argument('--build-only', action='store_true')
    args = parser.parse_args()
    if any(n < 193 or n > 1400 or n % 16 == 0 for n in args.lengths):
        parser.error("Choose padded lengths between 193 and 1400, excluding multiples of 16")
    cache = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'localfold/tri90'
    cache.mkdir(parents=True, exist_ok=True)
    nvcc = Path(shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc').resolve()
    inc = nvcc.parents[1] / 'include'
    toolchain = subprocess.check_output([nvcc, '--version']).decode().splitlines()[-1]
    flags = [str(nvcc), '-std=c++17', '-arch=sm_90a', '--cubin', '-diag-suppress=177', '-Xptxas=-v']
    modules = []
    schema = None
    ref = args.against
    if ref:
        if Path(ref).is_dir():
            ref = Path(ref)
        else:
            ref = subprocess.check_output(
                ['git', 'rev-parse', '--verify', '--end-of-options', ref + '^{commit}'],
                cwd=ROOT, text=True).strip()
    for root in filter(None, [ref, args.root]):
        try:
            body, abi = sources(root, args.kernel)
        except (ValueError, FileNotFoundError) as e:
            parser.error(f'{root}: incompatible kernel source for {args.kernel} ({e})')
        if schema and abi != schema:
            parser.error('kernel parameter definitions differ between worktrees')
        schema = abi
        modules.append(cached(cache, '// ' + toolchain + '\n' + body, flags, '.cubin'))
    if args.build_only:
        return
    host = Path(__file__).with_suffix('.cpp').read_text().replace('#include "params.h"', schema)
    toolchain += subprocess.check_output(["g++", "-dumpfullversion"]).decode().strip()
    exe = cached(cache, '// ' + toolchain + '\n' + host,
                 ['g++', '-std=c++17', '-O2', '-I' + str(inc), '-Wl,--no-as-needed', '-lcuda'], '')
    for length in args.lengths:
        subprocess.run([exe, args.kernel, str(length), *modules], check=True)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as e:
        raise SystemExit(e.returncode) from None
