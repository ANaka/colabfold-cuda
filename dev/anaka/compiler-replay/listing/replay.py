"""CPU-only replay of independent warm listing comparisons."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ORDER = 'ABBABAAB'
TRIALS = ('o3', 'o4', 'o11', 'o12', 'o13', 'o14', 'o15')
DRIVER_PAIRS = '284bcd53178085fd4a56e48a835482903ab7cc00a5870985a415c50067539527'
EVIDENCE = '7f10d2239f8e05c8310a9b482ac8fb56561685b07d047dc606778245e25c0eb4'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()


def score(order, times):
    require(len(times) in (2, 8) and order == ORDER[:len(times)], 'bad order')
    require(all(type(t) is int and t > 0 for t in times), 'bad timing')
    stop = 100 * times[1] > 99 * times[0]
    require(stop == (len(times) == 2), 'first-pair rule violated')
    spans = {}
    if not stop:
        for arm in 'AB':
            samples = [t for a, t in zip(order, times) if a == arm]
            spans[arm] = max(samples) - min(samples)
    pairs = []
    for i in range(0, len(times), 2):
        ab = dict(zip(order[i:i+2], times[i:i+2]))
        delta = ab['A'] - ab['B']
        pairs.append(dict(A_ns=ab['A'], B_ns=ab['B'], saved_ns=delta,
                          pct=100 * delta / ab['A'], one_percent=100 * delta >= ab['A'],
                          above_ranges=None if stop else delta > max(spans.values())))
    passed = all(p['one_percent'] and p['above_ranges'] for p in pairs)
    decision = 'STOP' if stop else 'PASS' if passed else 'NO PROMOTION'
    return dict(decision=decision, ranges_ns=spans, pairs=pairs)


def replay(data):
    common, rows = data['sha256'], data['trials']
    require(tuple(t['trial'] for t in rows) == TRIALS, 'trial order')
    pairs = [[t['A'], t['B']] for t in rows]
    require(digest(pairs) == DRIVER_PAIRS, 'wrong driver comparison')
    require(pairs[4] == [pairs[1][0], pairs[2][1]] and pairs[5][0] == pairs[2][1],
            'direct or incremental baseline changed')
    require(len({r['timers'] for r in rows}) == len(rows), 'repeated timer record')
    require(len({r['direct'] for r in rows[:6]}) == 1 and rows[6]['direct'] != rows[2]['direct'],
            'unexpected direct listing revision')
    results = {}
    for row in rows:
        result = score(row['order'], row['wall_ns'])
        slot = common['slot']
        base = [slot, row['cache']]
        direct = base + [row['direct'], row['nm']]
        negative = base + [common['negative']]
        sweep = base + [common['sweep'], row['nm']]
        proof = [base, direct, direct, negative, negative] + [sweep] * len(row['order'])
        require(digest(proof) == row['checks'], 'inconsistent validation checksums')
        require(result['decision'] == row['decision'], 'decision mismatch')
        results[row['trial']] = result
    return results


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--json']):
        raise SystemExit('Usage: python3 -IB replay.py [--json]')
    try:
        raw = Path(__file__).with_name('evidence.json').read_bytes()
        require(sha256(raw).hexdigest() == EVIDENCE, 'evidence digest mismatch')
        results = replay(json.loads(raw))
    except (OSError, ValueError, TypeError, KeyError) as error:
        sys.exit(f'Invalid evidence: {error}')
    if sys.argv[1:]:
        print(json.dumps(results, indent=2))
    else:
        for trial, result in results.items():
            pairs = ' '.join(f"{p['pct']:+.4f}%" for p in result['pairs'])
            print(trial, result['decision'], 'pair savings', pairs)
