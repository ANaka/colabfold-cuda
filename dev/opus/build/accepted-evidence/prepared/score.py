"""Replay fresh-build measurements without a compiler. Keep assertions on."""
from collections import defaultdict
import hashlib,json,re,sys
from pathlib import Path
from statistics import median

CASES={'three':(3,96),'seven':(7,96),'balanced':(3,32)}
HASH=re.compile('[0-9a-f]{64}')


def read(path):
    rows=iter(map(json.loads,path.read_text().splitlines()))
    name=path.parent.name
    flip=name=='run01b'
    env=next(rows)
    assert env[0]=='env' and env[2]==4
    assert env[-1]['original.py']=='0528563f0716e08c50a1d523d4546faaf6c370b6f962bf015303e07e1fe3569d'
    assert env[-1]['warp-split.py']=='cf852c932207b2dd521f685b2a5e9f6604ae55da159ef47589e8bec159ecee79'
    for k in ('measure.py','slots.py'):
        assert env[-1][k]==hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
    tools=[next(rows) for _ in range(5)]
    assert [r[1] for r in tools]==['nvcc','cuobjdump','ar','nm','g++']
    source=next(rows)
    assert source[0]=='source' and HASH.fullmatch(source[1])
    initial=next(rows)
    assert initial[0]=='initial' and initial[1][3]==1 and initial[1][5][0]==32
    digest=initial[1][7]
    refs={}

    def confirm(data,case,retry=False):
        parts,kept=CASES[case]
        wall,cpu,replay,count,compiled,sizes,ops,code,owners,gl=data
        assert min(wall,cpu,replay)>0 and count==int(retry)
        assert len(sizes)==len(ops)==parts+1
        assert compiled>parts+1 if retry else compiled==parts+1
        assert sum(sizes)==128 and sizes[0]==kept and min(sizes)>0
        assert all(n*96<t for t,n in zip(ops,sizes)) and sum(ops)==sum(initial[1][6])
        assert code==digest and all(HASH.fullmatch(h) for h in (code,owners,gl))
        assert refs.setdefault(case,data[5:])==data[5:]
        return wall/1e9,cpu/1e9

    cases=list(CASES)
    for case in cases[::-1] if flip else cases:
        for arm in ('BA' if flip else 'AB'):
            tag,k,(method,*data)=next(rows)
            assert [tag,k,method]==['check',case,arm]
            confirm(data,case)
    assert refs['balanced']==initial[1][5:]
    retry=[]
    for arm in ('BA' if flip else 'AB'):
        tag,method,data=next(rows)
        assert [tag,method]==['retry',arm]
        confirm(data,'balanced',True)
        retry.append(data[3:])
    assert retry[0]==retry[1]
    trials=[]
    for r in range(4):
        start=(r+int(flip))%3
        for case in cases[start:]+cases[:start]:
            for pair in (['AA','AB'] if r in (0,3) else ['AB','AA']):
                tag,k,i,p,order,records=next(rows)
                assert (tag,k,i,p,len(records))==('timed',case,r,pair,4)
                assert order==('BAAB' if (r%2)^flip else 'ABBA')
                means=defaultdict(list)
                for pos,(method,*data) in zip(order,records):
                    assert method==pair[pos=='B']
                    means[pos].append(confirm(data,case))
                pairmeans=[[sum(q)/2 for q in zip(*means[x])] for x in 'AB']
                trials.append([case,pair,name,order,*pairmeans])
    stamp,uis=next(rows)
    assert stamp=='prepared' and set(uis)=={'previousthree','previousseven','previousbalanced','older'}
    assert all(len(v)==4 and all(HASH.fullmatch(h) for h in v) for v in uis.values())
    suite=next(rows)
    assert suite[0]=='suite' and suite[2].strip().endswith('host-only relink and replay passed.')
    assert next(rows)==['ok',name] and next(rows,None) is None
    print(name,'96 timed builds, matching inspection and owner signatures. Retry compiled',retry[0][1],
          'parts. Suite s',round(suite[1]/1e9,2))
    return (env,tools,source,refs,retry,uis),trials


def summarize(paths):
    assert [p.parent.name for p in paths]==['run01a','run01b']
    (info1,a),(info2,b)=map(read,paths)
    assert info1==info2
    print('Input, metric, median A B s, paired %, min/max, worst absolute A/A %, a/ABBA a/BAAB b/ABBA b/BAAB %, wins')
    for case in CASES:
        for index,metric in enumerate(['elapsed','cpu']):
            def summarize_pair(pair):
                for k,p,guest,order,base,new in a+b:
                    if k==case and p==pair:
                        x,y=base[index],new[index]
                        yield guest,order,x,y,100*(1-y/x)
            noise=max(abs(t[-1]) for t in summarize_pair('AA'))
            pairs=list(summarize_pair('AB'))
            savings=[t[-1] for t in pairs]
            assert len(savings)==8
            cells=[median(t[-1] for t in pairs if t[:2]==(guest,order))
                   for guest in ['run01a','run01b'] for order in ['ABBA','BAAB']]
            stats=[median(t[2] for t in pairs),median(t[3] for t in pairs),
                   median(savings),min(savings),max(savings),noise,*cells]
            wins=sum(q>0 for q in savings)
            ok=min(cells)>max(1,noise) and wins>=7
            print(case,metric,*(f'{v:.4f}' for v in stats),wins,
                  ('pass' if ok else 'unclear') if metric=='elapsed' else 'descriptive')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    summarize(list(map(Path,sys.argv[1:])))
