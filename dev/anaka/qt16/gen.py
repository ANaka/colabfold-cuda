"""Regenerate the two synthetic QT16 kernels and the paired harness from pinned inputs."""
from pathlib import Path
import runpy
HERE = Path(__file__).resolve().parent
HEADER = HERE.parents[2]/'af3/src/tok90.cuh'

def sources():
    assert __debug__
    raw = HEADER.read_bytes().decode()
    prelude = runpy.run_path(str(HERE/'source.py'))['prelude'](raw)
    candidate = runpy.run_path(str(HERE/'kernel.py'))['candidate'](raw)
    tail = (HERE/'host.inc').read_text()+'\n'+(HERE/'main.inc').read_text()
    data = prelude+'\n'+candidate+'\n} // namespace tk90\n'+tail
    assert 'cudaLaunchAttributeProgrammatic' not in tail
    assert data.count('tok90_QT16K(const') == data.count('tok90_5s2qK(const') == 1
    assert data.count('{') == data.count('}')
    return {'plane.cu': data.encode()}

if __name__ == '__main__':
    print(sources()['plane.cu'].decode(),end='')
