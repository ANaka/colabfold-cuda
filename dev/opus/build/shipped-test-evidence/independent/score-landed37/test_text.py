"""Validate the replay on pilot transcripts and deliberately corrupted records."""
from copy import deepcopy
from pathlib import Path
import argparse,json,runpy

here=Path(__file__).resolve().parent
s=runpy.run_path(str(here/'replay.py'))
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--root',type=Path,default=s['D'])
args=ap.parse_args()
root=args.root
s['report']('pilot',root)
raw={label:[json.loads(line) for line in (root/label/'results.jsonl').read_bytes().splitlines()]
     for label in s['PILOT_ORDERS']}

count=0
def reject(rows):
    global count
    try:s['verify'](rows,rows[0][1],pilot,root)
    except (ValueError,AssertionError,KeyError,IndexError):
        count+=1
        return
    raise RuntimeError('accepted damaged record')


def mutate(rows,path,value):
    changed=deepcopy(rows)
    node=changed
    for key in path[:-1]:
        node=node[key]
    node[path[-1]]=value
    reject(changed)


for label,rows in raw.items():
    pilot=s['verify'](rows,label,root=root)
    for path,value in [
        ((7,2),rows[7][2].replace('Compiled part ','Unexpected ')), ((8,1,4),'0'*64),
        ((7,4,20,4),1),((9,1),'S'),((9,4,20,0),0),((7,4,20,2),-1),
        ((7,4,20,3),500),((8,1,6,0),'1'*64),((8,1,7,2),12),((7,3),rows[7][3]+'C7512'),
        ((0,4,'original.py'),'0'*64),((9,4),rows[9][4][:250])]:
        mutate(rows,path,value)
    # Recompute the raw digest to test the full normalized check.
    changed=deepcopy(rows)
    for i in (7,9):
        changed[i][2]=changed[i][2].replace('template assignments','unrelated assignments',1)
        changed[i+1][1][4]=s['sha'](changed[i][2].encode())
    reject(changed)
    reject(rows[:7]+rows[9:11]+rows[7:9]+rows[11:])

source=raw['run00a']
def fake(label):
    x=deepcopy(source[:7])
    x[0][1]=label
    x[0][3]={'1':4,'2':8,'3':2}[label[3]]
    rev=label.endswith('b')
    order='BAAB' if rev else 'ABBA'
    for pair in (['AB','AA'] if rev^(label[4]=='1') else ['AA','AB']):
        for j,pos in enumerate(order):
            arm=pair[pos=='B']
            command=deepcopy(source[8 if arm=='A' else 10][1])
            command[1]=100 if arm=='A' else 91
            command[2]=100 if arm=='A' else 103
            x.append(['call',pair,order,j,command])
    return x+[['ok',8]]


for cpu in '123':
    group=[]
    for suffix in ['0a','0b','1a','1b']:
        label='run'+cpu+suffix
        rows=fake(label)
        group.append(s['verify'](rows,label,pilot,root))
        for path,value in [
            ((0,3),4 if cpu!='1' else 2),((0,4,'verify-split.py'),'0'*64),
            ((0,4,'warp-indexed.py'),'0'*64),((0,4,'warp-stage.py'),'0'*64),((0,4,'warp-pins.py'),'0'*64),((1,2,0),'wrong tool'),
            ((7,3),1),((7,4,0),'S'),((7,4,1),0),((7,4,2),False),((8,4,3),2),
            ((7,4,4),'wrong'),((8,4,5),'wrong'),((10,4,6,7),'0'*64),((12,4,7,2),42)]:
            mutate(rows,path,value)
        reject(rows[:-1])
        reject(rows+[rows[-1]])
        reject(rows[:7]+rows[11:15]+rows[7:11]+rows[15:])
    out=s['combine'](group)
    assert out['elapsed_pass'] and out['wall']['pct']==9 and out['cpu']['pct']==-3
    group[0]['quartets']['AA']['wall']['pct']=-9
    assert not s['combine'](group)['elapsed_pass']
    group[0]['quartets']['AA']['wall']['pct']=0
    group[0]['quartets']['AB']['wall']['pct']=1
    assert not s['combine'](group)['elapsed_pass']
    for g in group[:2]:g['quartets']['AB']['wall']['pct']=-1
    early=s['combine'](group[:2])
    assert early['stop_after_first_pair'] and 'elapsed_pass' not in early
print('Passed both pilot orders, synthetic timed placements at 4, 8 and 2 vCPUs, ties, early stop and',count,'mutations')
