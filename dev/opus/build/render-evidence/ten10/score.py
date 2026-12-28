"""Offline replay of the paired metadata trial. Use run11a/results.jsonl run11b/results.jsonl."""
from hashlib import sha256
import json,sys
from pathlib import Path
from statistics import median

here=Path(__file__).resolve().parent
fixtures=json.loads((here/'fixtures.json').read_text())


def load(path):
    label=path.parent.name
    rev=label.endswith('b')
    rows=iter(map(json.loads,path.read_text().splitlines()))
    env=next(rows)
    assert env[:2]==['env',label] and env[3]==1
    assert env[4]['measure.py']==sha256((here/'measure.py').read_bytes()).hexdigest()
    assert env[4]['warp-split.py']=='3ae2d05920f975213f221030181afd583f845d31ca77d1542958845a3ec6668b'
    assert env[4]['changed-split.txt']=='4537f4add65f55d5c269b8d3da0082334ad7d29e701557eb02c5eb968ca6d3d2'
    assert env[4]['warp-pins.py']=='4a48baae74d92779ac04e7a33f6b3dfe0389a01489d5f56d1fe71dbbbdfef890'
    names=list(fixtures)
    outputs={}
    snaps={}
    def timing(name,row,k):
        a,wall,cpu,output=row
        assert a==k and min(wall,cpu)>0 and len(output)==64
        assert output==outputs.setdefault(name,output)
        return wall,cpu

    for name,spec in fixtures.items():
        tag,n,count,missing,source,size,snap,tree=next(rows)
        assert tag=='input' and n==name and len(snap)==64
        assert [count,missing,source,size,tree]==spec
        snaps[name]=snap
        for arm in 'AB':
            counts=dict(entries=3,stub=3,inventory=2,audit=1)
            counts['_parse_entries']=1
            unique={'full':1,'typed':64,'tail':64,'unique':11585,'small':1}[name]
            if arm=='B':counts['parameters']=unique
            counts['split_args']=2*(count if arm=='A' else unique)
            assert next(rows)==['profile',name,arm,counts]
            kind,k,row=next(rows)
            assert kind=='warm' and k==name
            timing(name,row,arm)
    errors=[]
    for kind in ['include','names','report','digest','registration','unsettled']:
        tag,k,calls=next(rows)
        assert [tag,k]==['reject',kind] and [r[0] for r in calls]==['A','B']
        assert len(calls[0][1])==64 and calls[0][1]==calls[1][1]
        errors.append(calls[0][1])
    trials=[]
    for r in range(4 if label[4]=='1' else 0):
        start=(r+int(rev))%len(names)
        order='BAAB' if bool(r%2)^rev else 'ABBA'
        for name in names[start:]+names[:start]:
            for pair in (['AA','AB'] if (r in [0,3])^rev else ['AB','AA']):
                tag,k,i,p,o,rows4=next(rows)
                assert [tag,k,i,p,o,len(rows4)]==['sample',name,r,pair,order,4]
                vals=[timing(name,row,pair[pos=='B']) for row,pos in zip(rows4,order)]
                for j,metric in enumerate(['wall','cpu']):
                    a,b=[sum(v[j] for v,pos in zip(vals,order) if pos==x)/2e6 for x in 'AB']
                    trials.append((name,metric,pair,label,order,a,b,100*(1-b/a)))
    for k in names:assert next(rows)==['after',k,snaps[k]]
    assert next(rows)==['ok',label] and next(rows,None) is None
    return (env[2:],outputs,errors),trials


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    files=list(map(Path,sys.argv[1:]))
    if len(files)==1:
        info,blocks=load(files[0])
        print(files[0],len(blocks),'scored rows. Snapshots, signature splitting, expected files, outputs and rejection controls passed.')
        sys.exit(0)
    labels=[p.parent.name for p in files]
    assert labels in [['run11a','run11b'],['run21a','run21b']]
    (a,x),(b,y)=map(load,files)
    assert a==b
    print('ms A/B, paired saving %, range, max absolute A/A, four guest-by-order medians, wins of eight')
    for case in fixtures:
        for metric in ['wall','cpu']:
            group=[q for q in x+y if q[:2]==(case,metric)]
            paired=[q for q in group if q[2]=='AB']
            control=max(abs(q[-1]) for q in group if q[2]=='AA')
            deltas=[q[-1] for q in paired]
            cells=[median(q[-1] for q in paired if q[3:5]==(guest,order))
                   for guest in labels for order in ['ABBA','BAAB']]
            wins=sum(d>0 for d in deltas)
            stats=[median(q[5] for q in paired),median(q[6] for q in paired),
                   median(deltas),min(deltas),max(deltas),control,*cells]
            print(case,metric,*(f'{n:.3f}' for n in stats),wins,
                  'pass' if min(cells)>max(control,5) and wins>=7 else 'unclear')

            if case=='unique':
                by_order=[median(q[-1] for q in paired if q[4]==order) for order in ('ABBA','BAAB')]
                print('unique',metric,'by order',by_order,'regression',max(by_order)<-max(3,control))
