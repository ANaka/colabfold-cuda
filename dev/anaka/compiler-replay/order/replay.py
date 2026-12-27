"""Replay a single four-worker ABBA timing record. Python 3, standard library."""
import hashlib
import json
from pathlib import Path
import re

DRIVERS = {
    'A': '8dd78e02675f283d6e06254de390bc5af92c4ab6f53b5a5c0e066587eb890820',
    'B': '67f96fd22fbda69e08bdeeb46cee5280ac00d30c1286425856bdfaefb240351e',
}
SUBMIT = {'A': '01234', 'B': '12340'}
KEYS = {'fixed_inputs', 'seed', 'pins', 'assignments', 'host_object', 'device_image', 'elf_list'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(checks):
    require(set(checks)==KEYS and all(re.fullmatch('[0-9a-f]{64}', v) for v in checks.values()),
            'invalid verification fields')
    return hashlib.sha256(json.dumps(checks, sort_keys=True).encode()).hexdigest()


def score(evidence):
    proof = fingerprint(evidence['sha256'])
    rows = evidence['trials']
    require(len(rows)==4, 'expected four trials')
    for i, (row, arm) in enumerate(zip(rows, 'ABBA'), 1):
        require(row['trial']==f'q{i}' and row['arm']==arm, 'bad trial order')
        require(row['checks_sha256']==proof and row['driver_sha256']==DRIVERS[arm], 'digest mismatch')
        require(row['submitted']==SUBMIT[arm] and sorted(row['finished'])==list('01234'), 'bad queue')
        parts = row['part_ns']
        require(len(parts)==5 and all(type(t) is int and t>0 for t in [row['wall_ns'],*parts]),
                'invalid timings')
        require(max(parts)<=row['wall_ns'], 'partition exceeds wall time')
    a,b,c,d = (r['wall_ns'] for r in rows)
    spread = [abs(a-d), abs(b-c)]
    pairs = []
    for baseline,trial in ((a,b),(d,c)):
        delta = baseline-trial
        pairs.append(dict(saved_ns=delta, saved_pct=100*delta/baseline,
                          one_percent=100*trial<=99*baseline, clears_spreads=delta>max(spread)))
    return dict(spread_ns_AB=spread, forward=pairs[0], reverse=pairs[1],
                passed=all(p['one_percent'] and p['clears_spreads'] for p in pairs))


if __name__=='__main__':
    data = json.loads(Path(__file__).with_name('evidence.json').read_text())
    result = score(data)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
