"""Replay the raw arithmetic-only host refresh study. Run with assertions enabled."""
from collections import defaultdict
import hashlib,json,re,sys
from pathlib import Path
from statistics import median

CASES={'mid':(128,96),'wide':(512,32),'small':(32,8)}
HASH=re.compile('[0-9a-f]{64}')
def sha(data):return hashlib.sha256(data).hexdigest()

def read(path):
    raw=path.read_bytes()
    rows=iter(map(json.loads,raw.splitlines()))
    name=path.parent.name
    assert name in ('run01a','run01b','run00a','run00b')
    flip=name.endswith('b')
    pilot=name.startswith('run00')
    env=next(rows)
    assert env[0]=='env' and env[2]==4 and len(env[-1])==9
    assert env[-1]['original.py']=='0528563f0716e08c50a1d523d4546faaf6c370b6f962bf015303e07e1fe3569d'
    assert env[-1]['warp-split.py']=='cb5e4b9c265b57eb68e5f94061be8af2c2cf3059561e4afbd926909278e26b0a'
    for k in ('measure.py','slots.py'):
        assert env[-1][k]==sha(Path(__file__).with_name(k).read_bytes())
    tools=[next(rows) for _ in range(5)]
    assert [r[1] for r in tools]==['nvcc','cuobjdump','ar','nm','g++']
    refs={}
    fixed={}
    rejects=[]
    cases=list(CASES)
    for case,(n,steps) in CASES.items():
        tag,k,m,u,base_ns,replay_ns,initial,changed,data=next(rows)
        assert (tag,k,m,u)==('base',case,n,steps)
        assert min(base_ns,replay_ns)>0 and initial!=changed
        sizes,ops,code,owners,gl,parts,obj,digests=data
        assert len(sizes)==4 and sizes[0]==n//4 and sum(sizes)==n and min(sizes)>0
        assert ops>n*steps and len(obj)==3 and len(digests)==4
        assert all(HASH.fullmatch(h) for h in [initial,changed,code,owners,gl,parts,*obj,*digests])
        refs[k]=sha(json.dumps(data,sort_keys=True).encode())
        # Raw object and digest bytes may contain local identifiers, compare them within boot only.
        fixed[k]=[initial,changed,*data[:6]]
        if k=='mid':
            for stage in ('Device','Part 0'):
                for arm in 'AB':
                    row=next(rows)
                    assert row[:3]==['reject',stage,arm] and row[3].startswith('Split stopped. '+stage)
                    rejects.append(row)

    def confirm(case,record,expected):
        arm,wall,cpu,replay,sig=record
        assert arm==expected and min(wall,cpu,replay)>0 and sig==refs[case]
        return wall/1e9,cpu/1e9
    for case in cases[::-1] if flip else cases:
        for arm in ('BA' if flip else 'AB'):
            tag,k,data=next(rows)
            assert [tag,k]==['check',case]
            confirm(k,data,arm)
    trials=[]
    if not pilot:
        for r in range(4):
            start=(r+int(flip))%3
            for case in cases[start:]+cases[:start]:
                for pair in (['AA','AB'] if r in (0,3) else ['AB','AA']):
                    tag,k,i,p,order,records=next(rows)
                    assert (tag,k,i,p,len(records))==('timed',case,r,pair,4)
                    assert order==('BAAB' if (r%2)^flip else 'ABBA')
                    means=defaultdict(list)
                    for pos,row in zip(order,records):
                        means[pos].append(confirm(k,row,pair[pos=='B']))
                    pairmeans=[[sum(q)/2 for q in zip(*means[x])] for x in 'AB']
                    trials.append([case,pair,name,order,*pairmeans])
    for k in CASES:
        row=next(rows)
        assert row[:2]==['unchanged',k] and len(row)==4 and all(HASH.fullmatch(h) for h in row[2:])
    suite=next(rows)
    assert suite[0]=='suite' and suite[2].strip().endswith('host-only relink and replay passed.')
    assert next(rows)==['ok',name] and next(rows,None) is None
    print(name,len(trials)*4,'timed commands, 6 initial checks, 4 changed-source refusals, matching parents and full suite',round(suite[1]/1e9,2),'s')
    return (env,tools,fixed,rejects),trials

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
            ok=min(cells)>max(3,noise) and wins>=7
            print(case,metric,*(f'{v:.4f}' for v in stats),wins,
                  ('pass' if ok else 'unclear') if metric=='elapsed' else 'descriptive')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    paths=list(map(Path,sys.argv[1:]))
    if len(paths)==1:read(paths[0])
    else:summarize(paths)
