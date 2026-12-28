"""No timed observations are required or read."""
from pathlib import Path
from copy import deepcopy
import runpy,json
H=Path(__file__).resolve().parent
S=runpy.run_path(str(H/'replay.py'))
import sys
if sys.argv[1:]==['--dry']:
    # Schema exercise only. Use older pilot text and fabricated 23 hashes.
    raw=list(map(json.loads,(S['D'].parent/'schedule13/run00a/results.jsonl').read_bytes().splitlines()))
    raw[0][4]={k:v for k,v in S['files']('run00a').items() if k.endswith('.py')}
    pilot=S['verify'](raw,'run00a')
    print('DRY TEST ONLY with prior pilot text. No look23 result.')
elif not sys.argv[1:]:
    pilot=S['read']('run00a')
    raw=list(map(json.loads,(S['D']/'run00a/results.jsonl').read_bytes().splitlines()))
else:
    raise SystemExit('Use python3 -IBS test_text.py [--dry]')
count=0
def reject(data,label):
    global count
    try:S['verify'](data,label,pilot)
    except (ValueError,AssertionError,KeyError,IndexError):count+=1;return
    raise AssertionError('accepted alteration')
def change(d,path,v):
    y=deepcopy(d)
    p=y
    for k in path[:-1]:p=p[k]
    p[path[-1]]=v
    reject(y,y[0][1])

for path,v in [((7,2),raw[7][2].replace('Compiled part ','Compiled unexpected ')),
               ((8,1,4),'0'*64),((9,4,20,4),1),((9,1),'B'),((11,4,20,0),0),
               ((8,1,6,0),'1'*64),((8,1,7,2),12),((7,3),raw[7][3]+'C7512')]:
    change(raw,path,v)
alter=deepcopy(raw)
alter[11][2]=alter[11][2].replace('template assignments','other assignments',1)
alter[12][1][4]=S['sha'](alter[11][2].encode())
reject(alter,'run00a')

def fake(k):
    x=deepcopy(raw[:7])
    x[0][1]=k;x[0][3]=int(k[3])*4
    rev=k.endswith('b')
    order='BAAB' if rev else 'ABBA'
    for pair in (['AB','AA'] if rev^(k[4]=='1') else ['AA','AB']):
        for j,pos in enumerate(order):
            arm=pair[pos=='B']
            command=deepcopy(raw[8 if arm=='A' else 12][1])
            command[1]=100 if arm=='A' else 91
            command[2]=100 if arm=='A' else 103
            x.append(['call',pair,order,j,command])
    x.append(['ok',8])
    return x
for cpu in '12':
    group=[]
    for key in ['0a','0b','1a','1b']:
        label='run'+cpu+key
        rows=fake(label)
        group.append(S['verify'](rows,label,pilot))
        for path,v in [((0,3),1),((0,4,'original.py'),'x'*64),((1,2,0),'wrong tool'),
                       ((7,3),1),((7,4,0),'S'),((7,4,1),0),((7,4,2),False),((8,4,3),2),
                       ((7,4,4),'wrong'),((8,4,5),'wrong'),((10,4,6,7),'0'*64),((12,4,7,2),42)]:
            change(rows,path,v)
        reject(rows[:-1],label)
        reject(rows+[rows[-1]],label)
        rows[7:11],rows[11:15]=rows[11:15],rows[7:11]
        reject(rows,label)
    out=S['combine'](group)
    assert out['elapsed_pass'] and out['wall']['pct']==9 and out['cpu']['pct']==-3
    group[0]['quartets']['AA']['wall']['pct']=-9
    assert not S['combine'](group)['elapsed_pass']
    group[0]['quartets']['AA']['wall']['pct']=0
    group[0]['quartets']['AB']['wall']['pct']=1
    assert not S['combine'](group)['elapsed_pass']
    for g in group[:2]:g['quartets']['AB']['wall']['pct']=-1
    early=S['combine'](group[:2])
    assert early['stop_after_first_pair'] and 'elapsed_pass' not in early
print('PASS pilot, both CPU levels and all timed placements, normalizations, strict ties, early stop and',count,'mutations')
