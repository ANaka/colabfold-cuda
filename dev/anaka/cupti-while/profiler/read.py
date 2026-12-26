"""Offline comparison of six unmodified profiler tables and checked device logs."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import io
import json
import re

CASES = ('primary', 'nofill', 'retain', 'linear')
LIMITS = {'stdout': 512 << 10, 'stderr': 256 << 10, 'device.tsv': 4 << 20}
ROUNDS = 6
HEADER_SHA256 = '5708827b1c9f58187d6e1069a2eea0b28950a5ca5e45249db0e0db3aad4f0be5'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def raw(path, limit, info):
    # Keep the hash even for malformed or oversized output.
    h = sha256()
    chunks = []
    size = 0
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(65536), b''):
            h.update(chunk)
            size += len(chunk)
            if size <= limit:
                chunks.append(chunk)
    info[path.name] = {'bytes': size, 'sha256': h.hexdigest()}
    require(size <= limit, f'{path.name} exceeds {limit} bytes')
    return b''.join(chunks)


def device_counts(data, filler, turns=11):
    device = io.BytesIO(data)
    result = []
    for r in range(1, ROUNDS + 1):
        rows = Counter()
        for phase, width, repeats, threads in (
            ('F', filler, 1, 32), ('H', 188, turns, 16 + 2 * r), ('L', 748, 47, 17 + 2 * r)
        ):
            for turn in range(repeats):
                for grid in range(1, width + 1):
                    row = device.readline(64)
                    if row != f'{r} {phase} {grid} {threads}\n'.encode():
                        raise ValueError(f'device mismatch at round {r}, {phase}, turn {turn+1}, grid {grid}')
                    rows[f'{phase}{r}'] += 1
        result.append(rows)
    require(not device.read(1), 'trailing device log')
    return result


def parse(case, data, result, turns=11):
    require(turns in (11,12), 'unexpected H turns')
    filler = 0 if case == 'nofill' else 932
    expected = device_counts(data['device.tsv'], filler, turns)
    output = io.BytesIO(data['stdout'])

    def line():
        item = output.readline(4096)
        require(item.endswith(b'\n') and b'\r' not in item, 'short or malformed stdout')
        return item[:-1].decode('ascii')

    def exact(s):
        require(line() == s, f'expected {s}')

    def match(pattern, s):
        m = re.fullmatch(pattern, s)
        require(m is not None, f'invalid stdout row {s[:160]!r}')
        return m.groups()

    exact(f'V 1 {case} 6 {filler} 188 {turns} 748 47')
    cuda, api, drops, lib = match(r'LIB (\d+) (\d+) ([01]) (.+)', line())
    require(re.fullmatch(r'libcupti\.so(?:\.\d+)*', Path(lib).name), 'unexpected provider basename')
    result['library'] = dict(cuda_headers=int(cuda), cupti_headers=int(api), get_dropped=drops == '1', path=lib)
    problems = result['diagnostics'] = []
    if drops == '0':
        problems.append('drop query unavailable')
    if data['stderr']:
        problems.append('nonempty stderr')
    windows = result['windows'] = []
    for r, counts in enumerate(expected, 1):
        exact(f'B {r}')
        table_start = output.tell()
        printed_sum, span, busy = match(
            r'GPU kernel time (\d+\.\d) ms (?:over a (\d+\.\d) ms span \((\d+)% busy\)|\(coverage unavailable\)):', line())
        if span is None:
            problems.append(f'no time span, round {r}')
        else:
            require(0 <= int(busy) <= 100, f'bad coverage in round {r}')
        printed = []
        while True:
            table_end = output.tell()
            row = line()
            if row.startswith('M '):
                break
            ms, percent, calls, name = match(r'  +([0-9]+\.\d\d) ms +([0-9]+\.\d)% +(\d+)  (.{1,90})', row)
            printed.append((name, int(calls), ms, percent))
            require(len(printed) <= 40, 'excess printed rows')
        number, timed, untimed, partial, ns = map(int, match(
            rf'M {r} (\d+) (\d+) (\d+) ([01]) (\d+)', row))
        require(number <= 40, 'cannot verify all byName entries against top 40')
        if untimed or partial:
            problems.append(f'profiler warnings in round {r}, partial={partial} untimed={untimed}')
        durations = {}
        observed = Counter()
        for _ in range(number):
            name, n, duration = match(rf'N {r} (.+) (\d+) (\d+)', line())
            require(name not in durations and int(n) > 0, 'duplicate or empty map row')
            durations[name] = int(duration)
            observed[name] = int(n)
        require(list(durations) == sorted(durations), 'map order differs from header')
        require(ns == sum(durations.values()) and ns < 2**53, 'wrong summed ns')
        require(timed + untimed == sum(observed.values()), 'interval count differs from map')
        require(f'{ns/1e6:.1f}' == printed_sum, 'printed total differs from map')
        require(len(printed) == number and {x[0] for x in printed} == set(durations),
                'printed names differ from map')
        last = ns
        for name, n, ms, percent in printed:
            duration = durations[name]
            require(duration <= last, 'printed rows out of order')
            last = duration
            pct = 100. * duration / ns if ns else 0.
            require((n, ms, percent) == (observed[name], f'{duration/1e6:.2f}', f'{pct:.1f}'),
                    f'printed count or time differs from map for {name}')
        exact(f'E {r} {sum(counts.values())}')
        if not number:
            problems.append(f'no reported names in round {r}')
        missing, extra = counts - observed, observed - counts
        old = sum(n for name, n in observed.items()
                  if re.fullmatch(r'[FHL][1-6]', name) and int(name[1]) < r)
        windows.append(dict(
            round=r, table_sha256=sha256(data['stdout'][table_start:table_end]).hexdigest(),
            expected=dict(counts), reported=dict(observed), reported_ns=durations,
            expected_total=sum(counts.values()), reported_total=sum(observed.values()),
            missing=dict(missing), extra=dict(extra), earlier_round_labels=old,
            same_total=sum(counts.values()) == sum(observed.values()), equal=counts == observed))
    exact(f'D 6 {sum(sum(c.values()) for c in expected)}')
    require(not output.read(1), 'trailing stdout')
    result['mismatch_rounds'] = [w['round'] for w in windows if not w['equal']]
    result['equal_total_mismatch_rounds'] = [w['round'] for w in windows if w['same_total'] and not w['equal']]
    result['status'] = 'flagged' if problems else ('mismatch' if result['mismatch_rounds'] else 'match')


def check(case, directory, turns=11):
    info = {}
    result = dict(case=case, raw=info, status='invalid')
    data = {}
    errors = []
    for name, limit in LIMITS.items():
        try:
            data[name] = raw(Path(directory)/name, limit, info)
        except (ValueError, OSError) as e:
            errors.append(str(e))
    if not errors:
        try:
            require(case in CASES, 'unrecognized case')
            parse(case, data, result, turns)
        except (ValueError, OSError) as e:
            errors.append(str(e))
    if errors:
        result['errors'] = errors
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--turns', type=int, choices=(11,12), default=11)
    args = parser.parse_args()
    result = check(args.case, args.directory, args.turns)
    print(json.dumps(result, sort_keys=True, indent=2))
    raise SystemExit(0 if result['status'] in ('match', 'mismatch') else 2)
