"""Verify both complete command outputs and compare one-vCPU guests in opposite orders."""
from pathlib import Path
from statistics import median
from hashlib import sha256
import json,sys
D=Path(__file__).parent
def sha(b):return sha256(b).hexdigest()
fixtures=json.loads((D/'fixtures.json').read_bytes())
inputs=[(k,s)for k in fixtures for s in ('front','final')]
def output(k,s):
    n=fixtures[k][0]
    count=(n+7)//8
    label=f'{s} checked {n} front-end names, {n} template assignments, {count} live pins in {count} list entries, 24 side parts\n'
    if s=='final':label='SHA256 '+sha(b'placeholder only'*65536)+' cf-af3-sp\n'+label
    return sha(label.encode())

def load(name,ref):
    guest=D/name
    assert not (guest/'errors.log').read_bytes()
    rev=name[-1]=='b'
    raw=iter(map(json.loads,(guest/'results.jsonl').read_bytes().splitlines()))
    env=next(raw)
    assert env[:2]==['env',name] and env[3]==1
    assert env[4]=={'warp-pins.py':'4a48baae74d92779ac04e7a33f6b3dfe0389a01489d5f56d1fe71dbbbdfef890',
                    'warp-split.py':'3ae2d05920f975213f221030181afd583f845d31ca77d1542958845a3ec6668b',
                    'warp-stage.py':'65c35bc3fa7a54edb2227d8be9ce2c4e02fae796c2101941a30e29610104533f',
                    'changed-pins.txt':'d8756e808d7412a2710c22296e8049ad39137ebc1469f2f3ea75e9cf3a07a2e2',
                    'measure.py':sha((D/'measure.py').read_bytes())}
    assert env[2:]==ref.setdefault('env',env[2:])
    def validate(key,s,row,arm):
        a,x,y,d=row
        assert a==arm and x>0 and y>0 and d==output(key,s)
    trees={}
    for key,spec in fixtures.items():
        tag,k,n,d,stub,size,snap,tree=next(raw)
        assert [tag,k,n,d,stub,size,tree]==['input',key,*spec]
        assert len(snap)==64
        trees[key]=snap
        for arm in 'AB':
            for s in ('front','final'):
                counts=dict(entries=1,_parse_entries=1,audit=1,inventory=1,names=26,text=27 if s=='front' else 52)
                assert next(raw)==['profile',key,arm,s,counts]
                tag,k,stage,row=next(raw)
                assert [tag,k,stage]==['warm',key,s]
                validate(key,s,row,arm)
    for failure in ['bad-pin','names','report','digest','registration','unsettled']:
        tag,k,rows=next(raw)
        assert [tag,k]==['reject',failure] and len(rows)==2
        assert rows[0][0]=='A' and rows[1]==['B',rows[0][1]] and len(rows[0][1])==64
    records=[]
    for i in range(4 if name[4]=='1' else 0):
        off=(i+int(rev))%len(inputs)
        order='BAAB' if bool(i%2)^rev else 'ABBA'
        for key,s in inputs[off:]+inputs[:off]:
            for group in (['AA','AB'] if (i in (0,3))^rev else ['AB','AA']):
                tag,k,stage,r,g,seq,samples=next(raw)
                assert [tag,k,stage,r,g,seq,len(samples)]==['sample',key,s,i,group,order,4]
                for ch,row in zip(order,samples):validate(k,s,row,group[ch=='B'])
                for col,metric in enumerate(('wall','cpu'),1):
                    a,b=[sum(row[col] for ch,row in zip(order,samples) if ch==arm)/2e6 for arm in 'AB']
                    records.append((key,s,metric,group,name,order,a,b,100*(1-b/a)))
    for k in fixtures:assert next(raw)==['after',k,trees[k]]
    assert next(raw)==['ok',name] and next(raw,None) is None
    return records

def report(names):
    ref={}
    records=[r for name in names for r in load(name,ref)]
    if not records:
        print('pilot verified')
        return
    print('ms A/B, saved %, worst |AA|, four order medians, wins')
    passed=True
    for k,s in inputs:
        for metric in ['wall','cpu']:
            allrows=[r for r in records if r[:3]==(k,s,metric)]
            worst=max(abs(r[-1]) for r in allrows if r[3]=='AA')
            rows=[r for r in allrows if r[3]=='AB']
            wins=sum(r[-1]>0 for r in rows)
            cells=[median(r[-1] for r in rows if r[4:6]==(name,order)) for name in names for order in ('ABBA','BAAB')]
            orders=[median(r[-1] for r in rows if r[5]==order) for order in ('ABBA','BAAB')]
            good=wins>=7 and min(cells)>max(5,worst)
            bad=max(orders)<-max(3,worst)
            if metric=='wall' and ((k in ('equal','refs','near') and not good) or bad):passed=False
            stats=[median(t)for t in list(zip(*rows))[-3:]]+[worst,*cells]
            print(k,s,metric,*(round(t,3)for t in stats),wins,'pass' if good else 'loss' if bad else 'unclear')
    print('primary gate',passed)
if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['run10a'],['run11a','run11b']):raise ValueError('specify pilot or guests')
    report(sys.argv[1:])
