"""Run the predeclared conditional executable schedule. read.py grades the archive."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

ORDER = 'ACCA' + 'HLRACRLH' + 'HRLCALRH'
DEVICE = 'e8afdcbb4a540065d976c25b1986a930d54f1794f993cf90f4a19892e1612e59'
CUPTI = 'e2f9ed861fe27c492b8bb52b5e3220ef5120f3edcda36312e96b7fd8a186be3e'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def gpu():
    args = ['nvidia-smi', '--query-gpu=name,compute_cap,driver_version,power.limit,uuid',
            '--format=csv,noheader']
    output = subprocess.check_output(args, timeout=10, text=True)
    rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 5:
        raise ValueError('requires one visible GPU')
    name, cc, driver, power, uuid = rows[0]
    if (name,cc,driver) != ('NVIDIA H100 80GB HBM3','9.0','620.70.10') or not re.fullmatch(r'700(?:\.0+)? W',power):
        raise ValueError('GPU or driver differs from first screen')
    return dict(name=name, cc=cc, driver=driver, power=power,
                card=sha256(uuid.encode()).hexdigest())


def environment():
    env = os.environ.copy()
    paths = []
    if env.get('CUPTI_ROOT'):
        paths += [Path(env['CUPTI_ROOT']) / x for x in ('lib64', 'lib')]
    roots = [Path('/usr/local/cuda')]
    if shutil.which('nvcc'):
        roots.insert(0, Path(shutil.which('nvcc')).resolve().parent.parent)
    for root in roots:
        paths += [root / 'extras/CUPTI/lib64', root / 'lib64']
    paths = [str(p) for p in paths if p.is_dir()]
    if env.get('LD_LIBRARY_PATH'):
        paths.append(env['LD_LIBRARY_PATH'])
    env['LD_LIBRARY_PATH'] = ':'.join(paths)
    return env


def provider(output):
    header = output.splitlines()[1].split(' ', 4)
    if len(header) != 5 or header[0] != 'LIB' or header[3] != '1':
        raise ValueError('no profiler or drop query')
    result = dict(path=header[-1], sha256=digest(Path(header[-1])))
    if result['sha256'] != CUPTI:
        raise ValueError('CUPTI differs from first screen')
    return result


def control(output, arm):
    """Cheap early gate only. The archive reader independently checks every line."""
    windows = re.findall(r'^N ([1-6]) ([FHL][1-6]) (\d+) \d+$', output, re.M)
    counts = [Counter() for _ in range(6)]
    old = 0
    for r, name, count in windows:
        counts[int(r)-1][name] += int(count)
        if name[-1] < r:
            old += int(count)
    if any(sum(c.values()) != 38156 for c in counts):
        raise ValueError('missing map entries')
    if arm == 'A':
        return old > 0
    return all(c == {f'F{i}': 932, f'H{i}': 2068, f'L{i}': 35156}
               for i,c in enumerate(counts, 1))


def collect(binary, dest, summary):
    if not shutil.which('nvidia-smi'):
        summary['reason'] = 'nvidia-smi unavailable'
        return 'unavailable'
    summary['device'] = gpu()
    summary['binary'] = digest(binary)
    env = environment()
    deadline = time.monotonic() + 120
    gates = []
    for i,arm in enumerate(ORDER):
        key = f'{i:02d}-{arm}'
        path = dest / key
        path.mkdir()
        print('case', key, flush=True)
        with (path/'stdout').open('xb') as out, (path/'stderr').open('xb') as err:
            try:
                rc = subprocess.run([str(binary), arm], cwd=path, env=env,
                                    stdout=out, stderr=err,
                                    timeout=min(21, deadline - time.monotonic())).returncode
            except subprocess.TimeoutExpired:
                rc = -1
        files = {p.name:digest(p) for p in path.iterdir() if p.is_file()}
        summary['rows'].append(dict(key=key, rc=rc, files=files))
        stderr = (path/'stderr').read_text(errors='replace')
        if rc or stderr:
            summary['reason'] = f'{key} rc={rc} {stderr[:900]}'
            if i == 0 and (rc == 77 or stderr.startswith('--profile needs CUPTI')
                           or 'this CUPTI lacks' in stderr or 'CUPTI kernel tracing failed' in stderr
                           or 'CUPTI callback registration failed' in stderr
                           or 'operation not supported' in stderr or 'insufficient' in stderr):
                return 'unavailable'
            return 'invalid'
        output = (path/'stdout').read_text()
        if files.get('device.tsv') != DEVICE or not output.endswith('D 6 228936\n'):
            raise ValueError(f'{key} invalid device log or incomplete output')
        current = provider(output)
        if summary.setdefault('provider', current) != current:
            raise ValueError('CUPTI provider changed')
        if i < 4:
            gates.append(control(output, arm))
            if i == 3 and not all(gates):
                print('Control response absent. Stopping after A C C A.', flush=True)
                break
    if gpu() != summary['device'] or digest(binary) != summary['binary']:
        raise ValueError('GPU or binary changed')
    return 'complete' if len(summary['rows']) == 20 else 'control-stop'


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: python3 -IB run.py BINARY NEW_RESULTS_DIRECTORY')
    binary, dest = (Path(x).resolve() for x in sys.argv[1:])
    dest.mkdir()
    summary = dict(schema=1, rows=[])
    try:
        summary['status'] = collect(binary, dest, summary)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
        summary.update(status='invalid', reason=str(exc))
    (dest/'summary.json').write_text(json.dumps(summary, sort_keys=True)+'\n')
    with tarfile.open(dest/'result.tar.gz','x:gz', compresslevel=1) as ar:
        for p in sorted(dest.rglob('*')):
            if p.is_file() and p.name != 'result.tar.gz':
                ar.add(p, arcname=str(p.relative_to(dest)), recursive=False)
    print(summary['status'], summary.get('reason',''))
    print(digest(dest/'result.tar.gz'), dest/'result.tar.gz')
    return {'invalid':2,'unavailable':77}.get(summary['status'],0)


if __name__ == '__main__':
    sys.exit(main())
