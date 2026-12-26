"""Check synthetic results and apply the 400-plane timing rule offline."""
from pathlib import Path
from decimal import Decimal as D
import statistics, re, sys
GPU = 'NVIDIA H100 80GB HBM3'
ORDERS = ((1,2,3), (3,2,1), (2,3,1), (1,3,2), (3,1,2), (2,1,3))
MODES = ('direct', 'fed')
ARMS = ('control', 'square200', 'rotated192', 'same-build')
SETUP = ((128,230456), (168,226368), (128,230448), (168,230448))
POISON = 'd8c770e67e6a1f25'  # FNV of 400*400*16 + 1024 untouched 0xffff words
THRESHOLD = D('7.21')
median = statistics.median


def schedule(pair):
    for r in range(12):
        flipped = bool(r % 2) != (r >= 6)
        for pos, test in enumerate(ORDERS[r % 6]):
            for slot in range(4):
                use = test if (slot in (1,2)) != flipped else 0
                prefix = f'TIME pair={pair} round={r} pos={pos} test={test} slot={slot} use={use} ms='
                yield prefix, (pair, test, r), use


def decode(text):
    lines = iter(text.split('\n'))

    def take():
        line = next(lines, None)
        assert line is not None, 'truncated output'
        return line

    header = take()
    assert re.fullmatch(r'SQUARE n=400 sms=132 l2=52428800 runtime=13000 driver=[1-9][0-9]{4}'
                        r' timing=1 rounds=12 reps=16 gpu=' + GPU, header), header
    for i, (reg, size) in enumerate(SETUP):
        assert take() == f'SETUP id={i} reg={reg} smem={size} local=0 resident=1', i
    hashes = {}
    for pair in range(2):
        for k in (2,3,0,1):
            for arm in range(3):
                pattern = f'DATA pair={pair} k={k} arm={arm}' + ''.join(
                    ' '+name+'=([a-f0-9]{16})' for name in 'ABPU')
                match = re.fullmatch(pattern, take())
                assert match and hashes.setdefault((pair,k), match.groups()) == match.groups(), (pair,k,arm)
    for col in range(3):
        assert len({v[col] for v in hashes.values()}) == 8, 'repeated case'
    assert {v[3] for (p,k),v in hashes.items() if not p or k in (1,2)} == {POISON}
    assert len({POISON, hashes[1,0][3], hashes[1,3][3]}) == 3
    quartets = {}
    for pair in range(2):
        for arm in range(4):
            assert take() == f'GRAPH pair={pair} arm={arm} nodes={16*(1+pair)} verified=2'
        for prefix, key, use in schedule(pair):
            line = take()
            assert line.startswith(prefix), (prefix,line)
            value = line[len(prefix):]
            assert re.fullmatch(r'(?:0|[1-9][0-9]{0,2})\.[0-9]{9}', value) and D(value) > 0
            quartets.setdefault(key, []).append((use, D(value)*1000/16))
    assert take() == 'PASS square cases=8 timings=288' and list(lines) == ['']
    assert len(quartets) == 72
    run = {}
    for key, q in quartets.items():
        control = [x for u,x in q if not u]
        test = [x for u,x in q if u]
        assert len(control) == len(test) == 2
        a, b = sum(control)/2, sum(test)/2
        run[key] = (a-b, a, b, 'BAAB' if q[0][0] else 'ABBA')
    return (header, hashes), run


def p95(values):
    ordered = sorted(abs(v) for v in values)
    assert len(ordered) == 48
    return ordered[45]  # ceil(.95 * 48) == 46


def analyze(runs, report=True):
    assert len(runs) == 4 and all(len(run) == 72 for run in runs)
    survivors = {1,2}
    savings = {}
    for mode, name in enumerate(MODES):
        noise = p95(run[mode,3,r][0] for run in runs for r in range(12))
        if report:
            print(name, 'µs per call, absolute same-build p95', noise, 'twice p95', 2*noise)
        for arm in (1,2,3):
            groups = [[run[mode,arm,r] for r in range(12)] for run in runs]
            per = [median(x[0] for x in g) for g in groups]
            pooled = sum(groups, [])
            strata = [[x[0] for x in pooled if x[3] == label] for label in ('ABBA','BAAB')]
            assert all(len(s) == 24 for s in strata)
            orders = list(map(median, strata))
            saved = savings[mode,arm] = median(per)
            passes = (sum(v > THRESHOLD for v in per) >= 3 and min(orders) > 0
                      and saved > THRESHOLD and saved > 2*noise)
            if not passes:
                survivors.discard(arm)
            if report:
                print(ARMS[arm], 'control/test medians', *(median(x[i] for x in pooled) for i in (1,2)),
                      'saved', saved, 'processes', *per, 'ABBA/BAAB', *orders,
                      'positive', sum(x[0] > 0 for x in pooled), '/ 48',
                      'CONTROL' if arm == 3 else ('PASS' if passes else 'CLOSE'))
    best = max((savings[1,k] for k in survivors), default=None)
    preferred = sorted(k for k in survivors if savings[1,k] == best)
    if report:
        print('Pass both', sorted(survivors), 'synthetic decision',
              'CLOSE' if not preferred else (ARMS[preferred[0]] if len(preferred)==1 else 'TIE'))
    return sorted(survivors), preferred



if __name__=='__main__':
    if not __debug__: raise SystemExit("Enable Python assertions")
    root=Path(__file__).resolve().parent/'raw'
    logs=[Path(x) for x in sys.argv[1:]] or [root/f'{k}.txt' for k in range(4)]
    assert len({q.resolve() for q in logs})==len(logs)==4
    rows=[f.read_text('ascii') for f in logs]
    assert len(set(rows))==4
    results=[decode(row) for row in rows]
    assert all(pre==results[0][0] for pre,_ in results)
    analyze([run for _,run in results])
