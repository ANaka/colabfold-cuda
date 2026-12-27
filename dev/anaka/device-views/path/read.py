"""Inspect retained p0 toy data locally, without invoking any external tool."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

if not __debug__:
    raise RuntimeError('Enable assertions')
HERE = Path(__file__).resolve().parent
ARMS = ('base', 'repeat', 'move', 'defaults', 'relink', 'host', 'device')
NAME = '_Z12write_markerPjj'
_INTERNAL_MOD_RE = re.compile(rb"_INTERNAL_[0-9a-fA-F]{8}_(\d+_[A-Za-z0-9_]+_)[0-9a-fA-F]{8}")


def normalized_gpu_sha256(path):
    """Hash cicc device IR while ignoring #line directives and path-derived anonymous module IDs."""
    h = hashlib.sha256()
    for line in path.read_bytes().splitlines(keepends=True):
        if line.startswith(b"# ") or line.startswith(b"#line "):
            continue
        h.update(_INTERNAL_MOD_RE.sub(rb"_INTERNAL_<MOD>_\1<MOD>", line))
    return h.hexdigest()


def digest(data):
    assert data
    return hashlib.sha256(data).hexdigest()


def ir(folder, kind):
    path = folder / (kind+'.gpu')
    raw = path.read_bytes()
    body = b''.join(line for line in raw.splitlines(keepends=True) if not line.startswith((b'# ',b'#line ')))
    stub = (folder/(kind+'.stub.c')).read_text()
    regs = re.findall(r'__cudaRegisterEntry\([^;\n]+?,\s*(_Z\w+),\s*\(?-?\d+\)?\);',stub)
    assert regs == [NAME] and stub.count('__cudaRegisterEntry(') == 1, (folder,kind,regs)
    assert '__device_stub_'+NAME+'(' in stub
    return dict(raw=digest(raw), body=digest(body), norm=normalized_gpu_sha256(path),
                tags=len(_INTERNAL_MOD_RE.findall(body)))


def record(d, shape, arm):
    folder = d/shape/arm
    src = (HERE/'marker.cu').read_text()
    if arm == 'host':
        src = src.replace('11u','13u')
    if arm == 'device':
        src = src.replace('17u','29u')
    assert (folder/'marker.cu').read_text() == src
    args = json.loads((folder/'nvcc.json').read_text())
    assert args[-4]=='-c' and args[-2]=='-o'
    work = Path(args[-3]).parents[1]
    split = work/'.sp'
    assert (folder/'wrapper.cu').read_text() == f'#include "{work}/src/marker.cu"\n#include SP_LIST\n'
    cold = arm in ARMS[:4]
    tmp = split / ('p0keep' if cold else 'host_relink/tmp')
    assert args[-3]==str(split/'unit_sp.cu')
    assert args[-1]==str(split/('p0.raw.o' if cold else 'p0.o'))
    assert args[args.index('--keep-dir')+1]==str(tmp)
    assert '-I'+str(work/'src') in args and f'-DSP_LIST="{split}/part0.inc"' in args
    assert f'-DANONYMOUS={int(shape=="anonymous")}' in args
    assert 'arch=compute_90a,code=sm_90a' in args and '-static-global-template-stub=false' in args
    assert (args.index('-diag-suppress') > args.index('-static-global-template-stub=false')) == cold
    for key,default in [('--threads','0'),('--split-compile','4')]:
        if cold:
            assert args[args.index(key)+1] == (default if arm=='defaults' else '1')
        else:
            assert key not in args
    assert ('--time' in args)==cold
    host = bytes.fromhex((folder/'host.txt').read_text())
    assert 0 < len(host) <= 128
    sass = (folder/'device.txt').read_text()
    names = re.findall(r'Function\s*:\s*(\S+)', sass)
    words = re.findall(r'/\*\s*0x([a-fA-F0-9]{16})\s*\*/', sass)
    assert names.count(NAME)==1 and 'sm_90a' in sass and 'STG' in sass and 'EXIT' in sass
    assert words and len(words)%2==0
    data = dict(args=args, work=work, host=host.hex(), words=digest(''.join(words).encode()),
                kept=ir(folder,'kept'), replay=None)
    if not cold and not (folder/'replay-error.txt').exists():
        cmd = json.loads((folder/'cicc.json').read_text())
        dry, = [shlex.split(line[3:]) for line in (folder/'dryrun.txt').read_text().splitlines()
                if line.startswith('#$ ') and '--gen_device_file_name' in line and '--stub_file_name' in line]
        assert len(cmd)==len(dry) and Path(cmd[0]).name==Path(dry[0]).name=='cicc'
        assert {i for i in range(1,len(dry)) if cmd[i]!=dry[i]} == {
            dry.index('--gen_device_file_name')+1, dry.index('--stub_file_name')+1}
        assert cmd[cmd.index('--gen_device_file_name')+1]==str(tmp.parent/'unit_sp.cudafe1.gpu')
        assert cmd[cmd.index('--stub_file_name')+1]==str(tmp.parent/'unit_sp.dev.stub.c')
        data['replay'] = ir(folder,'replayed')
    return data


def report(shape, rows):
    base = rows['base']
    assert base==rows['repeat'], (shape,'unstable repeat')
    assert base['work']!=rows['move']['work']
    assert len({rows[k]['work'] for k in ARMS[2:]})==1
    assert rows['relink']['args']==rows['host']['args']==rows['device']['args']
    for arm,r in rows.items():
        assert (r['words']!=base['words'])==(arm=='device'), (shape,arm,'unexpected instruction words')
        assert (r['host']!=base['host'])==(arm=='host'), (shape,arm,'unexpected host code')
        for k in ('kept','replay'):
            if r[k]:
                v=r[k]
                print(shape, arm, k, 'ids',v['tags'],'raw/body/norm',
                      *(v[n][:12] for n in ('raw','body','norm')), 'host',r['host'], 'words', r['words'][:12])
    for a,b in [('base','move'),('move','defaults'),('move','relink'),('relink','host'),('relink','device')]:
        old,new=rows[a]['kept'],rows[b]['kept']
        print(shape,a,'vs',b,'changed', [f for f in ('raw','body','norm') if old[f]!=new[f]])
    missing = [k for k in ARMS[4:] if not rows[k]['replay']]
    if missing:
        print(shape, 'inconclusive standalone replay', missing)
        return False
    for arm in ARMS[4:]:
        r=rows[arm]
        same = r['kept']['norm']==r['replay']['norm']
        cold = base['kept']['norm']==r['replay']['norm']
        status = ('missed device edit' if cold else 'decline device edit') if arm=='device' else (
            'accept' if cold else 'false rejection')
        raw = r['kept']['raw']==r['replay']['raw']
        print(shape,arm,'kept vs cicc', 'byte match' if raw else 'normalized match' if same else 'different',
              'cold vs cicc',status)
    return True


def check(d):
    d=Path(d)
    assert 'V13.' in (d/'version.txt').read_text()
    results={}
    for shape in ('plain','anonymous'):
        rows={k:record(d,shape,k) for k in ARMS}
        results[shape]=report(shape,rows)
    return results


if __name__=='__main__':
    if not all(check(sys.argv[1]).values()):
        raise SystemExit('Missing standalone replay. Inspect replay-error.txt.')
