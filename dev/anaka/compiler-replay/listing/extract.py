"""Optional reduction of previously verified receipt directories."""
import difflib
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay import TRIALS, digest, replay, require, score


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def reduce_trial(name, d):
    require((d/'complete').is_file(), 'incomplete receipt')
    source = (d/'timers.json').read_bytes()
    records = json.loads(source)
    timed = records[5:]
    order = ''.join(t['arm'] for t in timed)
    times = [t['ns'] for t in timed]
    result = score(order, times)
    names = ['cold', 'directA', 'directB', 'rejectA', 'rejectB']
    names += [f't{i}{a}' for i,a in enumerate(order)]
    require([t['name'] for t in records] == names, 'case inventory')
    drivers = {a:sha(d/f'quick-{a}.py') for a in 'AB'}
    cache = sha(d/'cold-cache.json')
    require(cache == sha(d/'final-cache.json'), 'cache changed')
    require(len(json.loads((d/'cold-cache.json').read_bytes())) == 44, 'cold cache size')
    slot = dict(line.split()[::-1] for line in (d/'matched.sha256').read_text().splitlines())
    require(len(slot) == 9, 'slot size')
    routes = sorted(json.loads((d/'signatures.json').read_bytes())['routes'])
    require(len(routes) == 23, 'route count')
    common = {}
    checks = []
    previous = 0
    for t, arm in zip(records, 'AABAB' + order):
        require(all(type(t[k]) is int for k in ('ns', 'start', 'end', 'rc')), 'bad timing record')
        k = t['name']
        require(t['arm'] == arm and t['driver'] == drivers[arm], 'driver mismatch')
        require(previous <= t['start'] < t['end'] and t['end'] - t['start'] == t['ns'], 'clock')
        previous = t['end']
        path = d/'cases'/k
        state = path.with_suffix('.slot.json')
        require(json.loads(state.read_bytes()) == slot, 'slot changed')
        common['slot'] = sha(state)
        checks.append([sha(state), sha(path.with_suffix('.cache.json'))])
        reject = k.startswith('reject')
        require(t['rc'] == int(reject), 'unexpected status')
        if k == 'cold':
            continue
        calls = path.with_suffix('.calls').read_text().splitlines()
        require(calls == ['--help','--version'] * (1 if reject else 23), 'warm compiler calls')
        log = path.with_suffix('.log')
        if reject:
            common['negative'] = sha(log)
            checks[-1].append(sha(log))
            continue
        nm = [line.split()[:2] for line in path.with_suffix('.nm').read_text().splitlines()]
        require(len(nm) == 74 and len({o for s,o in nm}) == 22, 'object inventory')
        if k.startswith('direct'):
            out = [json.loads(line) for line in log.read_bytes().splitlines()]
            require([r for r,rc,s in out if rc == 0] == routes and len(out) == 23, 'direct output')
            for row in out:
                row[2] = re.sub(r'((?:launcher|host object) )[0-9]+[.][0-9]{3} s,',r'\1TIME s,',row[2])
            output = direct = digest(out)
        else:
            output = common['sweep'] = sha(log)
        checks[-1].extend([output, digest(nm)])
    return common, dict(trial=name, **drivers, timers=sha256(source).hexdigest(), order=order,
                        wall_ns=times, cache=cache, direct=direct, nm=digest(nm), checks=digest(checks),
                        decision=result['decision'])


def changed_lines(folder):
    a,b = [(folder/f'quick-{k}.py').read_bytes().splitlines(True) for k in 'AB']
    diff = difflib.diff_bytes(difflib.unified_diff, a, b)
    edits = [line for line in diff if line.startswith((b'+', b'-'))][2:]
    return b''.join(edits)


def extract(dirs):
    require(len(TRIALS) == len(dirs) == len(set(d.resolve() for d in dirs)),
            'expected seven receipts')
    trials = [reduce_trial(name,d) for name,d in zip(TRIALS, dirs)]
    require(all(common == trials[0][0] for common,row in trials), 'shared digests differ')
    edits = changed_lines(dirs[2])
    require(edits and edits == changed_lines(dirs[6]), 'resource scan patch changed')
    shared = dict(trials[0][0], scan_edits=sha256(edits).hexdigest())
    data = dict(sha256=shared, trials=[row for common,row in trials])
    replay(data)
    return data


if __name__ == '__main__':
    print(json.dumps(extract([Path(d) for d in sys.argv[1:]]), indent=2))
