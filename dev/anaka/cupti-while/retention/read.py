"""CPU replay of the synthetic A-E retention archive. Does not import the runner."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
import tarfile

ORDER = "A E E A B C D A E D C B B D C E A C D B".split()
MASK = dict(A=0, B=6, C=48, D=54, E=63)
PRIOR = [0, 0, 2235, 2235, 37224, 37224]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def reference():
    # Generate the expected tuple bytes without the CUDA fixture or a capture.
    rows = bytearray()
    for r in range(1, 7):
        for name, width, block, repeats in [('F',932,32,1), ('H',188,16+2*r,11), ('L',748,17+2*r,47)]:
            one = ''.join(f'{r} {name} {j} {block}\n' for j in range(1, width+1))
            rows.extend(one.encode('ascii') * repeats)
    require(digest(rows) == 'e8afdcbb4a540065d976c25b1986a930d54f1794f993cf90f4a19892e1612e59',
            'unexpected CPU schedule')
    return rows


def transcript(text, arm):
    lines = iter(text.split('\n'))
    def expect(pattern):
        line = next(lines, None)
        match = re.fullmatch(pattern, line) if line is not None else None
        require(match, f'expected {pattern!r}, got {line!r}')
        return match.groups()

    expect(f'V 2 {arm} 6 932 188 11 748 47')
    toolkit, headers, path = expect(r'LIB (\d+) (\d+) 1 (.+)')
    runtime, driver, api = expect(r'ENV (\d+) (\d+) (\d+)')
    require(int(toolkit) >= 12040 and runtime == toolkit and headers == api and
            int(driver) > 0 and int(api) > 0, 'inconsistent runtime or profiler API')
    windows = []
    for r in range(1,7):
        expect(f'B {r}')
        total_ms, span_ms, busy = expect(r'GPU kernel time (\d+\.\d) ms over a (\d+\.\d) ms span \((\d+)% busy\):')
        require(float(span_ms) > 0 and int(busy) <= 100, 'bad span or busy fraction')
        printed = []
        line = ''
        for line in lines:
            if line.startswith('M '):
                break
            printed.append(line)
        match = re.fullmatch(fr'M {r} (\d+) 38156 0 0 (\d+)', line)
        require(match, f'bad or missing closed counters for round {r}')
        size, total_ns = map(int, match.groups())
        require(0 < size == len(printed) <= 18 and total_ns > 0, 'incomplete table')
        counts, ns = Counter(), {}
        for _ in range(size):
            name, count, duration = expect(fr'N {r} ([FHL][1-6]) ([1-9]\d*) ([1-9]\d*)')
            require(name not in ns and int(name[1]) <= r, 'duplicate or future label')
            counts[name], ns[name] = int(count), int(duration)
        require(sum(counts.values()) == 38156 and sum(ns.values()) == total_ns, 'bad map total')
        require(total_ms == f'{total_ns/1e6:.1f}', 'bad printed total')
        by_time = []
        for row in printed:
            name = row.split()[-1] if row.strip() else ''
            require(name in ns and name not in by_time, 'bad table label')
            expected = f'  {ns[name]/1e6:8.2f} ms {100. * ns[name]/total_ns:5.1f}% {counts[name]:7d}  {name}'
            require(row == expected, 'printed count, duration or percentage differs')
            by_time.append(name)
        require([ns[n] for n in by_time] == sorted(ns.values(), reverse=True), 'table out of order')
        expect(f'R {r} {MASK[arm]}')
        expect(f'E {r} 38156')
        want = Counter({f'F{r}':932, f'H{r}':2068, f'L{r}':35156})
        old = [n for n in ns if int(n[1]) < r]
        windows.append(dict(round=r, missing=dict(want-counts), excess=dict(counts-want),
                            earlier=sum(counts[n] for n in old), earlier_ns=sum(ns[n] for n in old),
                            total_ns=total_ns))
    expect('D 6 228936')
    require(list(lines) == [''], 'unexpected trailing data or missing newline')
    return (toolkit, api, path, driver), windows


def verdict(rows):
    require([x['arm'] for x in rows] == ORDER[:len(rows)] and len(rows) in (4,20),
            'invalid arm sequence')
    def controls(group):
        return all((sum(x['earlier']) > 0 if x['arm']=='A' else x['matched'])
                   for x in group if x['arm'] in ('A','E'))
    require((len(rows) == 20) == controls(rows[:4]), 'early stop rule violated')
    if len(rows) == 4 or not controls(rows):
        return 'inconclusive-controls'
    clean = {arm for arm in 'BCD' if all(x['matched'] for x in rows if x['arm']==arm)}
    if 'D' not in clean:
        return 'stop-conditional-retention-failed'
    if clean == {'D'}:
        return 'both-conditional-handles-only'
    return 'single-handle-candidate-' + ''.join(sorted(clean-{'D'}))


def replay(path):
    ref = reference()
    with tarfile.open(path, 'r:*') as ar:
        members = ar.getmembers()
        inventory = {m.name:m for m in members}
        require(len(inventory) == len(members) <= 61 and
                all(m.isfile() and 0 <= m.size <= 4<<20 for m in members), 'bad members')
        def raw(key):
            require(key in inventory, f'missing {key}')
            return ar.extractfile(inventory.pop(key)).read()

        meta = json.loads(raw('summary.json'))
        require(meta['schema']==1, 'unknown schema')
        if meta['status'] in ('invalid', 'unavailable'):
            raise ValueError(f"{meta['status']} {meta.get('reason','')}")
        require((meta['status'],len(meta['rows'])) in (('complete',20),('control-stop',4)),
                'bad status or process count')
        provider, gpu = meta['provider'], meta['device']
        for fingerprint in (meta['binary'], provider['sha256'], gpu['card']):
            require(re.fullmatch('[0-9a-f]{64}',fingerprint), 'missing fingerprint')
        require(all(gpu[x] for x in ('name','cc','driver','power')), 'incomplete GPU record')
        observations, env = [], None
        for i, entry in enumerate(meta['rows']):
            arm = ORDER[i]
            key = f'{i:02d}-{arm}'
            require(entry['key']==key and entry['rc']==0, f'{key} process failed or out of order')
            files = {x:raw(f'{key}/{x}') for x in ('device.tsv','stdout','stderr')}
            require({n:digest(b) for n,b in files.items()}==entry['files'], f'{key} digest mismatch')
            require(files['device.tsv']==ref and not files['stderr'], f'{key} device log or warning')
            actual, records = transcript(files['stdout'].decode('ascii'), arm)
            if env is None:
                env = actual
            require(env == actual and env[2] == provider['path'], f'{key} environment drift')
            earlier = [r['earlier'] for r in records]
            observations.append(dict(arm=arm, case=key, windows=records, earlier=earlier,
                                     prior_vector_match=earlier==PRIOR if arm=='A' else None,
                                     matched=all(not r['missing'] and not r['excess'] for r in records)))
        require(not inventory, 'unexpected archive entry')
    return dict(decision=verdict(observations), environment=env, device=gpu, provider=provider,
                binary=meta['binary'], device_rows=len(observations)*228936, processes=observations)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: python3 -IB read.py RESULT.tar.gz')
    try:
        print(json.dumps(replay(Path(sys.argv[1])), indent=2, sort_keys=True))
    except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError,
            tarfile.TarError, EOFError) as exc:
        print('REJECT', exc, file=sys.stderr)
        sys.exit(2)
