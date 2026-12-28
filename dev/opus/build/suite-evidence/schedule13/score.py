"""Verify full regression suite completion, order and inputs, then score paired trials."""
from pathlib import Path
from statistics import median
import hashlib,json,re,sys

def sha(data):return hashlib.sha256(data).hexdigest()

def read(path,ref):
    label=path.parent.name
    assert re.fullmatch('run[012][01][ab]',label)
    raw=iter(map(json.loads,path.read_bytes().splitlines()))
    env=next(raw)
    assert env[:2]==['env',label] and env[3]==(8 if label[3]=='2' else 4)
    inputs=env[4]
    assert inputs['original.py']=='398cb2023c2603456c17b7347eb1c470045d4ff30797b9f6a5646c99bbb23c17'
    assert inputs['verify-split.py']=='729de0a6b6d9b6f4e109b8a70509f8966ec0f2fd1a9b8b40d92be3bffdd8751f'
    assert inputs['measure.py']==sha(Path(__file__).with_name('measure.py').read_bytes())
    tools=[next(raw) for _ in range(6)]
    assert [t[1] for t in tools]==['g++','nvcc','cuobjdump','ar','objcopy','nm']
    assert ref.setdefault('toolchain',[env[2],inputs,tools])==[env[2],inputs,tools]
    def verify(ans):
        key,wall,cpu,status,out,err,sig,counts=ans
        assert status==0 and min(wall,cpu)>0
        assert len(sig)==8 and len(counts)==6 and all(re.fullmatch('[a-f0-9]{64}',d) for d in [out,err,*sig])
        assert ref.setdefault('check',[sig,counts])==[sig,counts]
        return wall/1e9,cpu/1e9
    if label[3]=='0':
        for key in 'BSA' if label.endswith('b') else 'ASB':
            tag,k,out,err,samples=next(raw)
            assert [tag,k]==['pilot',key] and len(samples)>250 and all(s[4]==0 for s in samples)
            t,data=next(raw)
            assert [t,data[0]]==['check',key] and data[4:6]==[sha(out.encode()),sha(err.encode())]
            assert all(s[1]>=s[2]>=0 and s[3]==len(s[5]) for s in samples)
            print(label,key,'elapsed/CPU s, samples, max PSS/RSS MiB, max processes',
                  *(round(x,3) for x in [*verify(data),len(samples),*(max(s[i] for s in samples)/1024 for i in (2,1)),max(s[3] for s in samples)]))
        assert next(raw)==['ok',3] and next(raw,None) is None
        print('Matched summary hashes and command counts',ref['check'][1])
        return
    pairs=[]
    reverse=label.endswith('b')
    order='BAAB' if reverse else 'ABBA'
    for key in (['AB','AA'] if reverse^(label[4]=='1') else ['AA','AB']):
        means={'A':[],'B':[]}
        for i,pos in enumerate(order):
            tag,g,o,n,ans=next(raw)
            assert [tag,g,o,n,ans[0]]==['call',key,order,i,key[pos=='B']]
            means[pos].append(verify(ans))
        ab=[[sum(v)/2 for v in zip(*means[pos])] for pos in 'AB']
        pairs.append((label,order,key,*ab))
    assert next(raw)==['ok',8] and next(raw,None) is None
    return pairs

def score(paths):
    ref={}
    pilot=Path(__file__).with_name('run00a')/'results.jsonl'
    read(pilot,ref)
    if not paths:return
    pattern=paths[0].parent.name[:4]
    assert pattern in ('run1','run2')
    names=[p.parent.name for p in paths]
    assert names in [[pattern+'0a',pattern+'0b'],[pattern+r for r in ('0a','0b','1a','1b')]]
    rows=[r for p in paths for r in read(p,ref)]
    for j,m in enumerate(['wall','cpu']):
        aa=[]; ab=[]
        for name,o,g,x,y in rows:
            pct=100*(1-y[j]/x[j])
            print(m,name,g,o,round(x[j],4),round(y[j],4),round(pct,3))
            if g=='AA':aa.append(abs(pct))
            else:ab.append([o,x[j],y[j],pct])
        worst=max(aa)
        win=sum(v[-1]>0 for v in ab)
        cells=[median(v[-1] for v in ab if v[0]==o) for o in ('ABBA','BAAB')]
        result=[median(v[i] for v in ab) for i in (1,2,3)]+[worst,*cells]
        good=win==4 and min(cells)>max(5,worst)
        print('summary',m,'A/B s, median %, worst |AA|, ABBA/BAAB %, wins',
              *(round(t,4) for t in result),win,'descriptive' if j else 'pass' if good else 'continue' if len(paths)==2 and win else 'unclear')
if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    score(list(map(Path,sys.argv[1:])))
