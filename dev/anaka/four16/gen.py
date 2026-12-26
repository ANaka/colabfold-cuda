"""Generate the four-map synthetic QT16 pair, with the original #494 control."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
QT = HERE.parent / 'qt16'
HEADER = HERE.parents[2] / 'af3/src/tok90.cuh'
CONTROL = 'ac603e12871f822e5d17b9243a801f4de6157ca24bcdc382f3ec50f60f62cdc8'
MAIN = '85b79b3759647f83210bdd144901d29fa44bd67f75d6ab95d73c7525f23304f9'


def sources():
    if not __debug__:
        raise RuntimeError('Run without -O')
    text = HEADER.read_bytes().decode()
    prelude = runpy.run_path(str(QT / 'source.py'))['prelude'](text)
    alt = runpy.run_path(str(HERE / 'kernel.py'))['candidate'](text)
    host = (HERE / 'host.inc').read_text()
    main = (QT / 'main.inc').read_text()
    assert sha256(prelude.encode()).hexdigest() == CONTROL
    assert sha256(main.encode()).hexdigest() == MAIN
    assert 'cudaLaunchKernelEx(&cfg, tk90::tok90_QT16K, p)' in host
    assert 'cudaLaunchAttributeProgrammatic' not in host + main
    assert 'CUtensorMap g2' not in alt + host and 'map(g2,' not in host
    data = prelude + '\n' + alt + '\n} // namespace tk90\n' + host + '\n' + main
    assert data.count('tok90_QT16K(const') == data.count('tok90_5s2qK(const') == 1
    assert data.count('{') == data.count('}')
    return {'plane.cu': data.encode()}


if __name__ == '__main__':
    print(sources()['plane.cu'].decode(), end='')
