"""Optional CPU-only compilation in a fresh Linux guest. Never link or run a target."""
import json
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def run(args, cwd):
    return subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=90, check=True).stdout


def host_tag(raw):
    """Extract bytes of one relocatable host function. ELF64 little-endian only."""
    assert raw[:6] == b'\x7fELF\x02\x01' and raw[16:18] == b'\x01\x00'
    off, step, count = struct.unpack_from('<Q10xHH', raw, 40)
    assert step == 64 and 1 < count < 1024
    headers = [struct.unpack_from('<IIQQQQIIQQ', raw, off + i * step) for i in range(count)]

    def read(h):
        i, n = h[4:6]
        assert i + n <= len(raw)
        return raw[i:i+n]

    table, = [h for h in headers if h[1] == 2]
    names = read(headers[table[6]])
    found = []
    for name, attrs, _, sec, value, size in struct.iter_unpack('<IBBHQQ', read(table)):
        if names[name:].partition(b'\0')[0] == b'host_tag':
            assert attrs == 0x12 and 0 < size <= 128 and headers[sec][2] & 4
            code = read(headers[sec])[value:value+size]
            assert len(code) == size
            found.append(code.hex())
    one, = found
    return one


def replay(dry, toolkit, cwd, tmp, out):
    lines = [s[3:] for s in dry.decode().splitlines() if s.startswith('#$ ') and
             '--gen_device_file_name' in s and '--stub_file_name' in s]
    cmd, = [shlex.split(line) for line in lines]
    assert Path(cmd[0]).name == 'cicc'
    candidates = [toolkit/'nvvm/bin/cicc', toolkit/'bin/cicc']
    cmd[0] = str(next(p for p in candidates if p.is_file()))
    assert any(x.endswith('cpp1.ii') and Path(x).is_file() for x in cmd)
    for option, name in [('--gen_device_file_name', 'unit_sp.cudafe1.gpu'),
                         ('--stub_file_name', 'unit_sp.dev.stub.c')]:
        assert cmd.count(option) == 1
        cmd[cmd.index(option)+1] = str(tmp.parent/name)
    (out/'cicc.json').write_text(json.dumps(cmd))
    (out/'cicc.log').write_bytes(run(cmd, cwd))
    shutil.copyfile(tmp.parent/'unit_sp.cudafe1.gpu', out/'replayed.gpu')
    shutil.copyfile(tmp.parent/'unit_sp.dev.stub.c', out/'replayed.stub.c')


def capture(out, work, nvcc, arm, anonymous):
    cold = arm in ('base', 'repeat', 'move', 'defaults')
    src, split = work/'src', work/'.sp'
    tmp = split / ('p0keep' if cold else 'host_relink/tmp')
    out.mkdir()
    src.mkdir(parents=True)
    tmp.mkdir(parents=True)
    source = (HERE/'marker.cu').read_text()
    if arm == 'host':
        source = source.replace('11u', '13u')
    if arm == 'device':
        source = source.replace('17u', '29u')
    (src/'marker.cu').write_text(source)
    (out/'marker.cu').write_text(source)
    wrapper = split/'unit_sp.cu'
    wrapper.write_text(f'#include "{src}/marker.cu"\n#include SP_LIST\n')
    shutil.copyfile(wrapper, out/'wrapper.cu')
    (split/'part0.inc').touch()
    obj = split / ('p0.raw.o' if cold else 'p0.o')
    args = [str(nvcc), '-O1', '-std=c++17']
    if cold:
        args.extend(['--threads', '0' if arm == 'defaults' else '1'])
    args.extend(['-gencode', 'arch=compute_90a,code=sm_90a'])
    if cold:
        args.extend(['--split-compile', '4' if arm == 'defaults' else '1'])
    args.extend(['--default-stream', 'per-thread', '--use_fast_math',
                 '-I'+str(nvcc.parent.parent/'extras/CUPTI/include')])
    stub = ['-static-global-template-stub=false']
    diag = ['-diag-suppress', '20279']
    args.extend(stub + diag if cold else diag + stub)
    if cold:
        args.extend(['--keep', '--keep-dir', str(tmp), '--time', str(split/'p0.csv')])
    args.extend(['-I'+str(src), f'-DSP_LIST="{split}/part0.inc"', f'-DANONYMOUS={anonymous}'])
    if not cold:
        args.extend(['--keep', '--keep-dir', str(tmp)])
    args.extend(['-c', str(wrapper), '-o', str(obj)])
    (out/'nvcc.json').write_text(json.dumps(args))
    if not cold:
        dry = run(args[:-4]+['--dryrun']+args[-4:],work)
        (out/'dryrun.txt').write_bytes(dry)
    (out/'build.log').write_bytes(run(args, work))
    (out/'host.txt').write_text(host_tag(obj.read_bytes())+'\n')
    (out/'device.txt').write_bytes(run(['cuobjdump','-sass',str(obj)],work))
    for ext in ('gpu','stub.c'):
        f, = tmp.glob('*.cudafe1.'+ext)
        shutil.copyfile(f, out/('kept.'+ext))
    if not cold:
        # A failed optional dry-run replay stays visible without discarding other controls.
        try:
            replay(dry, nvcc.parent.parent, work, tmp, out)
        except (AssertionError, OSError, ValueError, StopIteration, subprocess.SubprocessError) as exc:
            (out/'replay-error.txt').write_text(repr(exc)+'\n')
            if getattr(exc,'stdout',None):
                (out/'cicc.log').write_bytes(exc.stdout)
    print(out.parent.name, arm, 'done', flush=True)


def main(out):
    assert __debug__ and out.is_dir()
    assert not any(os.environ.get(x) for x in ('NVCC_PREPEND_FLAGS','NVCC_APPEND_FLAGS','NVCC_CCBIN'))
    for key in ('CPATH','C_INCLUDE_PATH','CPLUS_INCLUDE_PATH'):
        os.environ.pop(key, None)
    os.environ['LC_ALL'] = 'C'
    nvcc = Path(shutil.which('nvcc')).resolve()
    version = run([nvcc,'--version'],HERE)
    assert b'V13.' in version
    (out/'version.txt').write_bytes(version)
    (out/'compiler.txt').write_bytes(run(['g++','--version'],HERE))
    with tempfile.TemporaryDirectory(prefix='views_') as scratch:
        root = Path(scratch).resolve()
        for anonymous, shape in enumerate(('plain','anonymous')):
            (out/shape).mkdir()
            for arm in ('base','repeat','move','defaults','relink','host','device'):
                work = root / ('cold' if arm in ('base','repeat') else 'different/longer/slot')
                try:
                    capture(out/shape/arm,work,nvcc,arm,anonymous)
                except subprocess.CalledProcessError as exc:
                    print(exc.stdout.decode(errors='replace')[-1500:],file=sys.stderr)
                    raise
                work.rename(root/(shape+'-'+arm))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    main(Path(sys.argv[1]).resolve())
