"""Offline replay. Pass run04a/results.jsonl then run04b/results.jsonl."""
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import sys

CASES = ['small','uniform','uneven']
DIGEST = re.compile(r"[0-9a-f]{64}")


def guest(path):
    rows = iter(json.loads(x) for x in path.read_text().splitlines())
    label = path.parent.name
    reverse = label == 'run04b'
    env = next(rows)
    assert env[0] == 'env' and env[2] == 8
    for name in ('measure.py','slots.py'):
        assert env[3][name] == sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    tools = [next(rows) for _ in range(7)]
    assert [t[1] for t in tools] == ['nvcc','cuobjdump','nvdisasm','readelf','ar','nm','g++']
    common = [env,tools]
    for case in ['short',*CASES]:
        source = next(rows)
        assert source[:2] == ['source',case] and DIGEST.fullmatch(source[2])
        slot = next(rows)
        if case == 'short':
            assert slot[0] == 'initial' and slot[-1][4][0] == 40
            signature = slot[-1][-2]
        else:
            assert slot[:2] == ['slot',case] and DIGEST.fullmatch(slot[3])
            assert (slot[2] >= 2**21) == (case != 'small')
            assert slot[-1][2:4] == [0,4] and slot[-1][4][0] == 96
            assert (slot[-1][5][0]*16 >= 2**21) == (case != 'small')
            if case == 'small':
                assert slot[-1][-2] == signature
        assert all(DIGEST.fullmatch(h) for h in slot[-1][-2:])
        common.append([source,slot[2:4],slot[-1][2:]])
    samples = {}
    for case in CASES[::-1] if reverse else CASES:
        before = next(rows)
        assert before[:2] == ['before',case] and DIGEST.fullmatch(before[2])
        digests = {}
        def verify(row, mode, expected, rss=False):
            arm, wall, cpu, peak, out, err = row
            assert arm == expected and min(wall,cpu)>0 and peak>=0 and bool(peak)==rss
            assert all(DIGEST.fullmatch(h) for h in [out,err])
            assert digests.setdefault(mode,[out,err]) == [out,err]
        for mode in ('report','hints'):
            for arm in ('A','default',1,2,3,4,5,6,7,8):
                tag,name,item,row = next(rows)
                assert [tag,name,item] == ['check',case,mode]
                verify(row,mode,arm)
        common.append([case,[digests[k][0] for k in ('report','hints')]])
        peaks = {}
        for plan in ([8,4] if reverse else [4,8]):
            tag,name,item,row = next(rows)
            assert [tag,name,item] == ['rss',case,'report']
            verify(row,item,plan,True)
            peaks[plan] = row[3]/2**20
        print(label,case,'sum RSS sample peaks MiB',round(peaks[4],1),round(peaks[8],1))
        quartets = []
        seen = set()
        for _ in range(0 if case=='small' else 12):
            tag,name,r,mode,pair,order,calls = next(rows)
            assert tag=='timed' and name==case and r in range(4) and len(calls)==4
            assert mode in ('report','hints') and pair in (['AA','AB'] if r in (0,3) else ['AB'])
            assert (r,mode,pair) not in seen
            seen.add((r,mode,pair))
            assert order == ('BAAB' if (r%2) ^ (mode=='hints') ^ reverse else 'ABBA')
            for pos,row in zip(order,calls):
                verify(row,mode,8 if pair=='AB' and pos=='B' else 4)
            means = [[sum(row[k] for pos,row in zip(order,calls) if pos==j)/2e9 for j in 'AB']
                     for k in (1,2)]
            quartets.append((pair,[label,mode,order],*means))
        samples[case] = quartets
        assert next(rows)==['after',case,before[-1]]
    suite = next(rows)
    assert suite[0]=='suite' and suite[-1].strip().endswith('host-only relink and replay passed.')
    print(label,'compiler suite passed',round(suite[1]/1e9,2))
    assert next(rows)==['ok',label] and next(rows,None) is None
    return common[:6]+sorted(common[6:]), samples


def main(paths):
    assert [p.parent.name for p in paths]==['run04a','run04b']
    (first,a),(second,b) = map(guest,paths)
    assert first==second
    print('All signatures match. Per input per guest 20 checks, two RSS calls. 48 timed commands on each non-small input.')
    for case in CASES[1:]:
        for index,metric in ((2,'elapsed'),(3,'cpu')):
            controls, real = [], []
            for r in a[case]+b[case]:
                x,y = r[index]
                pct = 100*(1-y/x)
                if r[0]=='AA':
                    controls.append(abs(pct))
                else:
                    real.append((r[1],x,y,pct))
            assert len(controls)==8 and len(real)==16
            pct = [q[-1] for q in real]
            wins = sum(s>0 for s in pct)
            groups = ['run04a','run04b','report','hints','ABBA','BAAB']
            splits = [median(q[-1] for q in real if g in q[0]) for g in groups]
            success = wins>=14 and min(median(pct),*splits)>max(5,*controls)
            print(case,metric, 'A B s, paired %, min, max, peak absolute A/A, guest a/b, report/hints, ABBA/BAAB, wins',
                  *(f'{t:.4f}' for t in [median(q[1] for q in real),median(q[2] for q in real),
                     median(pct),min(pct),max(pct),max(controls),*splits]),wins,
                  ('pass' if success else 'unclear') if metric=='elapsed' else 'descriptive')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(list(map(Path,sys.argv[1:])))
