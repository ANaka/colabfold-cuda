"""Independent pairedstudy18 reduction. Only reads fixture metadata and guest logs."""
import argparse
import hashlib
import json
import re
from fractions import Fraction as F
from pathlib import Path
from statistics import median

D = lambda b: hashlib.sha256(b).hexdigest()
SOURCE = {
    'changed-pins.txt': 'd8756e808d7412a2710c22296e8049ad39137ebc1469f2f3ea75e9cf3a07a2e2',
    'measure.py': '7a082691b4cf12072c7f9b9df04922b9059904f82f8643b7bcaf41d886bed53e',
    'warp-pins.py': '4a48baae74d92779ac04e7a33f6b3dfe0389a01489d5f56d1fe71dbbbdfef890',
    'warp-split.py': '3ae2d05920f975213f221030181afd583f845d31ca77d1542958845a3ec6668b',
    'warp-stage.py': '65c35bc3fa7a54edb2227d8be9ce2c4e02fae796c2101941a30e29610104533f',
}
START = 'e182c4a08004157c8f2876c1b592bbdc5bbdc3f5c067af2491a81c4183d5f08b'
FIXTURE = '0368577db4f54c49f878bd419ead2a3f391942c735c70d6cb7c9c6cce88f0940'
REJECT = {
    'bad-pin': None, 'names': None, # diagnostic embeds a temporary path
    'report': 'f7992b9e9ea64c7bc5c4595d89dc8d237093fe72b3a8b0137b758de1cbdf6c2f',
    'digest': 'f7992b9e9ea64c7bc5c4595d89dc8d237093fe72b3a8b0137b758de1cbdf6c2f',
    'registration': '24bea413a3c4471972edb69b553e99636277f126c9bc8281db0da9aad1133bcb',
    'unsettled': '49e3825bd8f119396c3d446437ede8f6e28fddca78f2f62fa713edd2e99e3a2b',
}
CASES = 'full typed equal refs near churn unique integer small'.split()
CELLS = [(name, stage) for name in CASES for stage in ('front','final')]
LABELS = ('run10a','run11a','run11b')
ORDERS = ('ABBA','BAAB')
PLACEHOLDER = D(b'placeholder only' * 65536)


def require(test, context):
    if not test:
        raise ValueError(context)


def valid_digest(s):
    return type(s) == str and re.fullmatch('[0-9a-f]{64}', s)


def expect(n, stage):
    kept = (n+7)//8
    header = f'SHA256 {PLACEHOLDER} cf-af3-sp\n' if stage == 'final' else ''
    line = f'{stage} checked {n} front-end names, {n} template assignments, {kept} live pins in {kept} list entries, 24 side parts\n'
    return D((header+line).encode())


def guest(folder, fixtures):
    label = folder.name
    manifest = {**SOURCE, 'order.txt': D(label.encode()), 'start.sh': START}
    expected = ''.join(f'{v}  {k}\n' for k,v in sorted(manifest.items()))
    require((folder/'manifest.txt').read_text() == expected, label+' manifest')
    require((folder/'errors.log').read_bytes() == b'', label+' stderr')
    console = (folder/'console.log').read_text(errors='replace')
    end = ''.join(k+': OK\n' for k in sorted(manifest))
    require(console.count('QGUEST_FINISHED') == 1 and
            re.search(re.escape(end)+r'exit 0\n[a-f0-9]{64}  send.tar\n[1-9][0-9]* send.tar\nQGUEST_FINISHED\n?\Z', console), label+' exit')
    raw = (folder/'results.jsonl').read_bytes()
    lines = raw.splitlines()
    rows = [json.loads(line) for line in lines]
    require(raw.endswith(b'\n') and all(json.dumps(row).encode() == line for row,line in zip(rows,lines)), label+' records')
    return D(raw), validate(label, fixtures, rows)


def validate(label, fixtures, rows):
    def integer_fields(value):
        if isinstance(value, list):
            return all(map(integer_fields, value))
        if isinstance(value, dict):
            return all(map(integer_fields, value.values()))
        return type(value) in (int, str)
    require(integer_fields(rows), label+' record types')
    idx = 0
    def take(*header):
        nonlocal idx
        require(idx < len(rows) and rows[idx][:len(header)] == list(header), (label, idx+1, header))
        idx += 1
        return rows[idx-1][len(header):]
    def check_sample(record, arm, cell):
        who, wall, cpu, digest = record
        require(arm == who and all(type(t) is int and t > 0 for t in (wall,cpu)) and
                digest == outputs[cell], (label, idx, cell, arm))

    version, cpus, src, tool = take('env',label)
    require([version,cpus,src,tool] == ['3.12.3 (main, Dec 15 2026, 18:28:39) [GCC 13.3.0]',1,SOURCE,
                'GNU c++filt (GNU Binutils for Ubuntu) 2.42'], label+' environment')
    snapshots, outputs = {}, {}
    for name in CASES:
        n, tail, stub, size, snapshot, tree = take('input',name)
        require([n,tail,stub,size,tree] == fixtures[name] and valid_digest(snapshot), (label,name,'fixture'))
        snapshots[name] = snapshot
        for arm in 'AB':
            for stage in ('front','final'):
                cell = (name,stage)
                outputs[cell] = expect(n,stage)
                counts, = take('profile',name,arm,stage)
                require(counts == dict(audit=1, inventory=1, names=26, text=27 if stage=='front' else 52,
                                       entries=1, _parse_entries=1), (label,idx,'profile'))
                sample, = take('warm',name,stage)
                check_sample(sample,arm,cell)
    require(len(set(snapshots.values()))==len(CASES),label+' snapshots')
    diagnostics = set()
    for reason, fixed in REJECT.items():
        pair, = take('reject',reason)
        h = pair[0][1]
        require(valid_digest(h) and pair == [['A',h],['B',h]] and (fixed is None or fixed==h), (label,reason))
        diagnostics.add(h)
    require(len(diagnostics)==5, label+' diagnostics')
    data = {}
    if label != LABELS[0]:
        offset = int(label == LABELS[2])
        for r in range(4):
            order = ORDERS[(r+offset)%2]
            controls_first = (r in (0,3)) != bool(offset)
            for i in range(len(CELLS)):
                cell = CELLS[(i+r+offset)%len(CELLS)]
                for pair in (('AA','AB') if controls_first else ('AB','AA')):
                    quartet, = take('sample',*cell,r,pair,order)
                    require(len(quartet)==4, (label,idx,'quartet'))
                    for sample, arm in zip(quartet,'AAAA' if pair=='AA' else order):
                        check_sample(sample,arm,cell)
                    # A/A retains the same nominal positions as A/B.
                    stats = []
                    for field in (1,2):
                        a,b = [sum(v[field] for v,l in zip(quartet,order) if l==arm) for arm in 'AB']
                        stats.append((F(a,2000000), F(b,2000000), F(100*(a-b),a), F(100*(a-b),b)))
                    data[(cell,r,pair)] = (order, stats)
    for name in CASES:
        require(take('after',name) == [snapshots[name]], (label,name,'mutation'))
    require(not take('ok',label) and idx==len(rows), label+' end')
    return data


def reduce_cell(guests,cell,field,metric=2):
    trials = [(guest,order,pair,stats[field]) for guest,log in guests.items()
              for (key,r,pair),(order,stats) in log.items() if key == cell]
    values = [s for g,o,p,s in trials if p=='AB']
    controls = [abs(s[metric]) for g,o,p,s in trials if p=='AA']
    require(len(values)==len(controls)==8, 'replicates')
    gains = [s[metric] for s in values]
    groups = [median(s[metric] for g,o,p,s in trials if g==label and o==order and p=='AB')
              for label in LABELS[1:] for order in ORDERS]
    by_order = [median(s[metric] for g,o,p,s in trials if o==order and p=='AB') for order in ORDERS]
    noise = max(controls)
    wins = sum(x>0 for x in gains)
    limit = max(3,noise)
    primary = cell[0] in ('equal','refs','near')
    qualifies = wins>=7 and min(groups)>max(5,noise)
    return dict(a_ms=median(v[0] for v in values),b_ms=median(v[1] for v in values),
                median_pct=median(gains),wins=wins,worst_aa_pct=noise,groups_pct=groups,
                orders_pct=by_order,primary=primary,qualifies=qualifies,
                passed=qualifies if primary else max(by_order)>=-limit,
                guest_veto=[label for label,i in zip(LABELS[1:],(0,2)) if not primary and max(groups[i:i+2]) < -limit])


def replay(root):
    fixture_bytes = (root/'fixtures.json').read_bytes()
    require(D(fixture_bytes)==FIXTURE, 'fixture hash')
    fixtures = json.loads(fixture_bytes)
    logs = {k:guest(root/k,fixtures) for k in LABELS}
    guests = {k:v[1] for k,v in logs.items() if k != LABELS[0]}
    table = {}
    for cell in CELLS:
        wall = reduce_cell(guests,cell,0)
        cpu = reduce_cell(guests,cell,1)
        ratio = reduce_cell(guests,cell,0,3)
        table['/'.join(cell)] = dict(wall=wall, cpu={k:v for k,v in cpu.items() if k not in ('passed','guest_veto','primary','qualifies')},
                                     speedup_pct=ratio['median_pct'],speedup_pass=ratio['passed'])
    return dict(sha256={k:v[0] for k,v in logs.items()},groups=['a ABBA','a BAAB','b ABBA','b BAAB'],
                metric='100*(A-B)/A by paired sums, primary gates on elapsed savings only',
                wall_pass=all(v['wall']['passed'] for v in table.values()),
                speedup_pass=all(v['speedup_pass'] for v in table.values()),cells=table)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parents[2]/'pairedstudy18')
    result = replay(ap.parse_args().root)
    print(json.dumps(result, default=lambda x:round(float(x),4),separators=(',',':')))
    raise SystemExit(0 if result['wall_pass'] else 1)
