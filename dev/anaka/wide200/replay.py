"""Recompute synthetic timing gates from four independently started processes."""
from pathlib import Path
from fractions import Fraction as F
import statistics, re, sys
GPU = 'NVIDIA H100 80GB HBM3'
ORDERS = ((1,2,3), (3,2,1), (2,3,1), (1,3,2), (3,1,2), (2,1,3))
MODES = ('direct', 'fed')
ARMS = ('control', 'merged-W', 'packed-W+X', 'same-build')
THRESHOLD = F('0.710')
median = statistics.median


def schedule(pair):
    for r in range(12):
        flipped = bool(r % 2) != (r >= 6)
        for pos, test in enumerate(ORDERS[r % 6]):
            for slot in range(4):
                use = test if (slot in (1,2)) != flipped else 0
                prefix = f'TIME pair={pair} round={r} pos={pos} test={test} slot={slot} use={use} ms='
                yield prefix, (pair, test, r), use


def decode(text, expected_order=0):
    lines = iter(text.split('\n'))

    def take():
        line = next(lines, None)
        assert line is not None, 'truncated output'
        return line

    header = take()
    suffix = f' reversed={expected_order}'
    assert header.endswith(suffix)
    header=header[:-len(suffix)]
    assert re.fullmatch(r'WIDE n=200 sms=132 l2=52428800 runtime=13000 driver=[1-9][0-9]*'
                        r' timing=1 rounds=12 reps=24 gpu=' + GPU, header), header
    hashes = {}
    for k in range(4):
        for arm in (0,1,2,4):
            pattern = f'DATA k={k} arm={arm}' + ''.join(' '+key+'=([a-f0-9]{16})' for key in 'QOUD')
            match = re.fullmatch(pattern, take())
            assert match and hashes.setdefault(k, match.groups()) == match.groups(), (k,arm)
    for col in range(4):
        assert len({v[col] for v in hashes.values()}) == 4, 'repeated case'
    quartets = {}
    for pair in range(2):
        for arm in range(4):
            assert take() == f'GRAPH pair={pair} arm={arm} nodes={95+71*pair} verified=24'
        for prefix, key, use in schedule(pair):
            line = take()
            assert line.startswith(prefix), (prefix,line)
            value = line[len(prefix):]
            assert re.fullmatch(r'(?:0|[1-9][0-9]{0,2})\.[0-9]{9}', value) and F(value) > 0
            # A graph covers 24 units. Keep exact rationals through every
            # decision because 1000/24 cannot be represented as a decimal.
            quartets.setdefault(key, []).append((use, F(value)*1000/24))
    assert take() == 'PASS wide cases=4 timings=288' and list(lines) == ['']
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


def us(x):
    return f'{float(x):.10f}'


def analyze(runs, report=True):
    assert len(runs) == 4 and all(len(run) == 72 for run in runs)
    survivors = {1,2}
    savings = {}
    for mode, name in enumerate(MODES):
        noise = p95(run[mode,3,r][0] for run in runs for r in range(12))
        if report:
            print(name, 'µs per unit, absolute same-build p95', us(noise), 'twice p95', us(2*noise))
        for arm in (1,2,3):
            groups = [[run[mode,arm,r] for r in range(12)] for run in runs]
            per = [median(x[0] for x in g) for g in groups]
            pooled = sum(groups, [])
            strata = [[x[0] for x in pooled if x[3] == label] for label in ('ABBA','BAAB')]
            assert all(len(s) == 24 for s in strata)
            orders = list(map(median, strata))
            alloc = [median(x[0] for i in ids for x in groups[i]) for ids in ((0,3),(1,2))]
            saved = savings[mode,arm] = median(per)
            passes = (sum(v > THRESHOLD for v in per) >= 3 and min(orders) > 0 and min(alloc) > 0
                      and saved > THRESHOLD and saved > 2*noise)
            if not passes:
                survivors.discard(arm)
            if report:
                print(ARMS[arm], 'control/test medians', *(us(median(x[i] for x in pooled)) for i in (1,2)),
                      'saved', us(saved), 'processes', *map(us,per), 'ABBA/BAAB', *map(us,orders),
                      'buffers0/1', *map(us,alloc), 'positive', sum(x[0] > 0 for x in pooled), '/ 48',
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
    results=[decode(row,int(i in (1,2))) for i,row in enumerate(rows)]
    assert all(pre==results[0][0] for pre,_ in results)
    analyze([run for _,run in results])
