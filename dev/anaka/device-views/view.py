"""Offline reader for a single control.sh receipt. No imports from a project."""
from pathlib import Path
import hashlib
import re
import shlex
import sys
if not __debug__:
    raise SystemExit("Use Python without -O")

# Identical normalization to the updated 532 patch.
_INTERNAL_MOD_RE = re.compile(rb"_INTERNAL_[0-9a-fA-F]{8}_(\d+_[A-Za-z0-9_]+_)[0-9a-fA-F]{8}")


def normalized_gpu_sha256(path):
    """Hash cicc device IR while ignoring #line directives and path-derived anonymous module IDs."""
    h = hashlib.sha256()
    for line in path.read_bytes().splitlines(keepends=True):
        if line.startswith(b"# ") or line.startswith(b"#line "):
            continue
        h.update(_INTERNAL_MOD_RE.sub(rb"_INTERNAL_<MOD>_\1<MOD>", line))
    return h.hexdigest()


HERE = Path(__file__).resolve().parent
CASES = {'base':(17,19,11), 'repeat':(17,19,11), 'macro':(29,19,11),
         'nested':(17,31,11), 'ordinary':(17,19,37)}
SYMBOL = '_Z12write_markerPj'


def record(path):
    signature = re.findall(r'marker_out\s*\[\s*([01])\s*\]\s*=\s*(\d+)u\s*;',
                           (path/'view.txt').read_text())
    assert [idx for idx,v in signature]==['0','1'], (path,signature)
    values = tuple(int(v) for idx,v in signature)
    gpu = normalized_gpu_sha256(path/'device.gpu')
    assert gpu != hashlib.sha256().hexdigest()
    stub = (path/'stub.c').read_text()
    registrations = re.findall(r'__cudaRegisterEntry\([^;\n]+?,\s*(_Z\w+),\s*\(?-?\d+\)?\);',stub)
    assert registrations==[SYMBOL] and stub.count('__cudaRegisterEntry(')==1, (path,registrations)
    assert '__device_stub_'+SYMBOL+'(' in stub
    sass = (path/'device.txt').read_text()
    assert 'sm_90a' in sass and re.findall(r'Function\s*:\s*(\S+)',sass)==[SYMBOL]
    words = re.findall(r'/\*\s*0x([a-fA-F0-9]{16})\s*\*/',sass)
    assert words and len(words)%2==0 and 'STG' in sass and 'EXIT' in sass
    return values, gpu, hashlib.sha256(''.join(words).encode()).hexdigest()


def check(d):
    d = Path(d)
    assert 'V13.' in (d/'version.txt').read_text()
    full,part = [shlex.split((d/'base'/k/'command.txt').read_text()) for k in ('full','part')]
    assert full[-3:]==['src/probe.cu','-o','test.o'] and full.count('-c')==1
    assert '-static-global-template-stub=false' in full and not any('SP_LIST' in t for t in full)
    assert 'arch=compute_90a,code=sm_90a' in full and '-O1' in full
    work = Path(full[full.index('--keep-dir')+1]).parent
    assert part==full[:-3]+[f'-I{work}/src',f'-DSP_LIST="{work}/part0.inc"',f'{work}/probe_sp.cu','-o','test.o']
    data = {}
    for arm,(m,n,o) in CASES.items():
        p = d/arm
        expected = (HERE/'marker.cuh').read_text().replace('17u',f'{m}u').replace('11u',f'{o}u')
        assert (p/'src/marker.cuh').read_text()==expected
        assert (p/'src/probe.cu').read_bytes()==(HERE/'probe.cu').read_bytes()
        assert (p/'src/toy_optional_q73.cuh').read_text()==f'#define TOY_NESTED {n}u\n'
        assert (p/'part0.inc').read_bytes()==b''
        assert (p/'probe_sp.cu').read_text()==f'#include "{work}/src/probe.cu"\n#include SP_LIST\n'
        data[arm] = {}
        for view,cmd in (('full',full),('part',part)):
            assert shlex.split((p/view/'command.txt').read_text())==cmd
            values,gpu,code = data[arm][view] = record(p/view)
            print(arm,view,values,'IR',gpu[:16],'words',code[:16])
    assert data['base']==data['repeat'], 'unstable repeat'
    for arm,(m,n,o) in CASES.items():
        for k,expected in [('full',(o,13)),('part',(m,n))]:
            actual = data[arm][k]
            assert actual[0]==expected, (arm,k,actual[0],expected)
            changed = (arm=='ordinary' and k=='full') or (arm in ('macro','nested') and k=='part')
            assert tuple(a!=b for a,b in zip(actual,data['base'][k]))==(changed,)*3, (arm,k,'inconclusive')
    print('Confirmed two split-view changes with identical ordinary IR and one unchanged registration per view.')
    return data


if __name__=='__main__':
    check(sys.argv[1])
