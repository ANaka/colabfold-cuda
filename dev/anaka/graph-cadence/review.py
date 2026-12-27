"""Independent PTTP replay of four raw timer captures. No CUDA or CUPTI dependency."""
import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

ROLES = ('P1', 'T1', 'T2', 'P2')
HEADER = re.compile(
    rb'CADENCE v=1 runtime=([1-9][0-9]{4}) driver=([1-9][0-9]{4}) '
    rb'cc=90 sms=132 groups=16 warm=4 iters=64 unroll=4 steps=256 gpu=NVIDIA H100 80GB HBM3')
INTEGER = re.compile(rb'(?:0|[1-9][0-9]{0,19})')
END = b'PASS launches=68 steps=17408 kernels=34816'
ORDER = 'FWWF' + 'FWWFWFFW'*8


def witnesses():
    x = 1
    for _ in range(256):
        a = (x*1664525 + 1013904223) & 0xffffffff
        x = (a*1664525 + 1013904223) & 0xffffffff
        yield str(a).encode(), str(x).encode()


EXPECTED = tuple(witnesses())


def uint(field, label):
    if not INTEGER.fullmatch(field) or int(field) >= (1 << 64)-1:
        raise ValueError(f'invalid unsigned field at {label}')
    return int(field)


def launches(raw):
    data = raw.split(b'\n')
    if len(data) != 17479 or data[-2:] != [END, b'']:
        raise ValueError('invalid line count, footer or final newline')
    header = HEADER.fullmatch(data[0])
    if not header:
        raise ValueError('wrong device, layout or metadata')
    runs = []
    cursor = 1
    for number, arm in enumerate(ORDER):
        group = number//4 - 1
        prefix = f'RUN id={number} group={group} pos={number%4} arm={arm} event_ns='.encode()
        line = data[cursor]
        cursor += 1
        if not line.startswith(prefix):
            raise ValueError(f'wrong run order at {number}')
        event = uint(line[len(prefix):], f'event {number}')
        if not event:
            raise ValueError(f'zero event at {number}')
        end = pre = 0
        gaps, braces = [], []
        for i, pair in enumerate(EXPECTED):
            fields = data[cursor].split(b' ')
            cursor += 1
            where = f'run {number} step {i}'
            if len(fields)!=7 or fields[:2] != [b'D', str(i).encode()] or tuple(fields[-2:]) != pair:
                raise ValueError('bad step or output at '+where)
            start, before, stop = (uint(f, where) for f in fields[2:5])
            if not (end <= start <= before <= stop) or (i == 0 and start):
                raise ValueError('bad timestamp at '+where)
            if i%4 != 3 and before != stop:
                raise ValueError('unexpected bracket at '+where)
            if i:
                gaps.append(start - end)
                if i%4 == 0:
                    braces.append(end - pre)
            pre, end = before, stop
        if not end:
            raise ValueError(f'no elapsed time at {number}')
        if group >= 0:
            # gaps[j] separates steps j and j+1. Centers are j=3,7,...,251.
            centers = gaps[3::4]
            twice = [2*c-l-r for l,c,r in zip(gaps[2:-1:4], centers, gaps[4::4], strict=True)]
            inclusive = [v+2*b for v,b in zip(twice, braces, strict=True)]
            runs.append(dict(arm=arm, event=event, boundary=sum(centers),
                             inside=sum(gaps)-sum(centers), primary=median(twice),
                             inclusive=median(inclusive), bracket=2*median(braces)))
    return tuple(s.decode() for s in header.groups()), runs


def contrast(runs, item):
    # The launch metrics are integer doubled nanoseconds. Each quartet has two of each arm.
    signed = [r[item] if r['arm']=='W' else -r[item] for r in runs]
    d = [Q(sum(signed[i:i+4]), 4) for i in range(0,64,4)]
    centers = [(d[i]+d[i+1])/2 for i in range(0,16,2)]
    pos = sum(d[i]>0 and d[i+1]>0 for i in range(0,16,2))
    neg = sum(d[i]<0 and d[i+1]<0 for i in range(0,16,2))
    verdict = 'positive' if pos>=7 else 'negative' if neg>=7 else 'inconclusive'
    return dict(quartets_ns=d, mirrored_ns=centers, estimate_ns=median(centers),
                by_order_median_ns={'FWWF':median(d[::2]), 'WFFW':median(d[1::2])},
                middle_half_ns=[median(sorted(centers)[:4]),median(sorted(centers)[4:])],
                both_positive=pos, both_negative=neg, mixed_or_tied=8-pos-neg, direction=verdict)


def score(raw, rc):
    if type(rc) is not int or rc != 0:
        raise ValueError(f'failed or missing exit status {rc!r}')
    if not isinstance(raw, bytes):
        raise ValueError('raw stdout must be bytes')
    versions, runs = launches(raw)
    arms = {}
    totals = {}
    for arm in 'FW':
        keep = [r for r in runs if r['arm']==arm]
        post = sorted(Q(r['primary'],2) for r in keep)
        totals[arm] = [sum(r['event'] for r in keep[i:i+2]) for i in range(0,32,2)]
        arms[arm] = dict(n=len(keep), post_median_ns=median(post), post_p10_ns=post[3],
                         boundary_mean_ns=Q(sum(r['boundary'] for r in keep), 32*63),
                         interior_mean_ns=Q(sum(r['inside'] for r in keep), 32*192),
                         event_mean_ns=Q(sum(totals[arm]),32),
                         bracket_median_ns=median(Q(r['bracket'],2) for r in keep))
    ratios = {key: Q(sum(totals['W'][s]),sum(totals['F'][s]))
              for key,s in [('all',slice(None)),('FWWF',slice(None,None,2)),('WFFW',slice(1,None,2))]}
    return dict(sha256=sha256(raw).hexdigest(), card='h100', versions=versions, process_rc=rc,
                warmups=4, measured=64, arms=arms, event_W_over_F=ratios,
                **{key: contrast(runs,key) for key in ('primary','inclusive','bracket')})


def check(captures, *, device_ok):
    """Input in verified capture order as (role, raw stdout bytes, integer rc)."""
    records = list(captures)
    if tuple(role for role,raw,rc in records) != ROLES:
        raise ValueError('expected P1 T1 T2 P2 in capture order')
    if device_ok is not True:
        raise ValueError('caller has not verified one physical H100 at 700 W')
    rows = {}
    for role,raw,rc in records:
        try:
            rows[role] = score(raw, rc)
        except ValueError as error:
            rows[role] = {'error': str(error)}
    valid = [r for r in rows.values() if 'error' not in r]
    issues = []
    if len({r['versions'] for r in valid}) > 1:
        issues.append('mixed runtime or driver')
    if len({r['sha256'] for r in valid}) != len(valid):
        issues.append('duplicate stdout cannot confirm separate processes')

    def repeat(a,b):
        if issues or 'error' in rows[a] or 'error' in rows[b]:
            return 'invalid'
        left,right = [rows[k]['primary']['direction'] for k in (a,b)]
        return left if left == right else 'inconclusive'

    above = None
    if not issues and len(valid)==4:
        p1,t1,t2,p2 = [r['primary']['estimate_ns'] for r in valid]
        above = min(t1,t2)>max(p1,p2)
    return dict(processes=rows, issues=issues, plain=repeat('P1','P2'), traced=repeat('T1','T2'),
                both_traced_above_both_plain=above)


def table(report):
    lines = ['PTTP     primary ns    +/−/other    direction     inclusive ns    bracket ns    event W/F']
    for key,row in report['processes'].items():
        if 'error' in row:
            lines.append(f"{key}       invalid    {row['error']}")
            continue
        p = row['primary']
        signs = f"{p['both_positive']}/{p['both_negative']}/{p['mixed_or_tied']}"
        lines.append(f"{key}  {float(p['estimate_ns']):15.4f}    {signs:9}  {p['direction']:12}"
                     f"{float(row['inclusive']['estimate_ns']):14.4f}  "
                     f"{float(row['bracket']['estimate_ns']):12.4f}  {float(row['event_W_over_F']['all']):11.6f}")
    lines.extend(report['issues'])
    lines.append(f"Repeatability   plain {report['plain']}   traced {report['traced']}")
    above = {True:'yes',False:'no',None:'unavailable'}[report['both_traced_above_both_plain']]
    lines.append('Both traced estimates exceed both plain estimates (descriptive)   '+above)
    return '\n'.join(lines)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--device-ok', action='store_true', required=True,
                     help='external checks passed for one 700 W H100, PTTP order, modes and binary')
    cli.add_argument('--capture', nargs=3, action='append', required=True, metavar=('ROLE','FILE','RC'))
    cli.add_argument('--json', action='store_true')
    args = cli.parse_args()
    try:
        records = [(key,Path(name).read_bytes(),int(code)) for key,name,code in args.capture]
        result = check(records,device_ok=args.device_ok)
    except (OSError,ValueError) as exc:
        cli.error(str(exc))
    print(json.dumps(result,default=float,indent=2) if args.json else table(result))
    if result['issues'] or any('error' in row for row in result['processes'].values()):
        raise SystemExit(2)
