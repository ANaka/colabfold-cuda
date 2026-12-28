"""Validate trial schedules, input manifests, reports, controls and paired comparisons."""
import json,sys,hashlib
from statistics import median,mean
from pathlib import Path
p=Path(__file__).resolve().parent
H=lambda b:hashlib.sha256(b).hexdigest()
def digest(obj):return H(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()+b'\n')
expected={'mixed':256,'wide':1024,'tiny':24,'medium':96,'large':20}
trusted={'A.py':'65c35bc3fa7a54edb2227d8be9ce2c4e02fae796c2101941a30e29610104533f',
         'B.py':'789389727d3b3506eff858d2bb55e12dc6c38e189700f3fa79fd73f5e5e057c8',
         **{f:H((p/f).read_bytes())for f in ('measure.py','start.sh')}}
ref={}
def parse(label):
    d=p/label
    assert not (d/'errors.log').read_bytes()
    names=sorted({**trusted,'order.txt':H(label.encode())}.items())
    assert (d/'manifest.txt').read_text()==''.join(f'{h}  {k}\n' for k,h in names)
    raw=iter(map(json.loads,(d/'results.jsonl').read_bytes().splitlines()))
    env=next(raw)
    assert env[:2]==['env',label] and env[3]==1 and ref.setdefault('py',env[2])==env[2]
    assert env[4]=={k:v for k,v in trusted.items() if k.endswith('.py')}
    rev=label[-1]=='b'
    records=[]
    def check(row,name,arm,probe=False):
        r,wall,cpu,mem,a,b=row
        assert r==arm and all(type(t)==int and t>0 for t in (wall,cpu))
        assert (type(mem)==int and mem>0)if probe else mem is None
        assert [a,b]==[digest(ref[name][-2]),ref[name][-1]]
        return wall/1e6,cpu/1e6,mem
    for k,n in expected.items():
        row=next(raw)
        assert row[:3]==['input',k,n] and row[3]>0 and row[-2]['sources']==n
        assert row[-2]['changed']==['af3/src/fp8pair.cu'] and row==ref.setdefault(k,row)
        for a in 'BA' if rev else 'AB':
            tag,key,values=next(raw)
            assert [tag,key]==['warm',k]
            check(values,k,a)
    for cause in ('extra','outside','empty','host'):
        row=next(raw)
        assert row[:2]==['reject',cause] and [a for a,_ in row[2]]==['A','B']
        assert row[2][0][1]==row[2][1][1] and len(row[2][0][1])==64
        assert ref.setdefault(cause,row)==row
    if label=='run10a':
        for k in expected:
            stats=[]
            for a in 'AB':
                tag,key,values=next(raw)
                assert [tag,key]==['probe',k]
                stats.append(check(values,k,a,True)[2]/2**20)
            print('traced peak MiB',k,*[round(t,3) for t in stats])
    else:
        names=list(expected)
        for i in range(4):
            pos=(i+rev)%len(names)
            seq=('ABBA','BAAB')[(i+rev)%2]
            for k in names[pos:]+names[:pos]:
                for pair in (['AB','AA']if(i in (1,2))^rev else['AA','AB']):
                    row=next(raw)
                    assert row[:-1]==['trial',i,k,pair,seq]and len(row[-1])==4
                    trials=[check(v,k,pair[int(ch=='B')])for v,ch in zip(row[-1],seq)]
                    for j in (0,1):
                        a,b=[mean(v[j]for v,ch in zip(trials,seq)if ch==arm)for arm in 'AB']
                        records.append((k,j,pair,label,seq,a,b,100*(1-b/a)))
    for k in expected:assert next(raw)==['after',k,ref[k][4]]
    assert next(raw)==['done',label]and next(raw,None)is None
    return records

def score(records):
    assert len(records)==160
    gate=True
    for k in expected:
        for j in (0,1):
            aa,ab=[[r for r in records if r[:3]==(k,j,pair)] for pair in ('AA','AB')]
            assert len(aa)==len(ab)==8
            worst=max(abs(r[-1]) for r in aa)
            groups=[median(r[-1]for r in ab if r[3:5]==(guest,seq))for guest in ('run11a','run11b')for seq in ('ABBA','BAAB')]
            orders=[median(r[-1]for r in ab if r[4]==seq)for seq in ('ABBA','BAAB')]
            wins=sum(r[-1]>0 for r in ab)
            target=k in ('mixed','wide')
            good=(min(groups)>max(5,worst) and wins>=7) if target else max(orders)>=-max(3,worst)
            if not target:
                med=median(r[-1] for r in ab)
                if med < -3 or (med < -1 and sum(r[-1]<0 for r in ab)>=7):good=False
            if j==0:gate=gate and good
            data=[median(r[i]for r in ab)for i in (5,6,7)]+[worst]+groups+orders
            print(k,['wall','cpu'][j],*(round(v,4)for v in data),wins,'descriptive' if j else 'pass' if good else 'miss')
    print('overall','pass'if gate else 'miss')
if __name__=='__main__':
    if not __debug__:raise ValueError('Need assertions')
    assert parse('run10a')==[]
    if sys.argv[1:]!=['pilot']:
        print('time A B ms, paired % saved, max absolute same-build %, four guest/order medians, two order medians, wins')
        score(parse('run11a')+parse('run11b'))
