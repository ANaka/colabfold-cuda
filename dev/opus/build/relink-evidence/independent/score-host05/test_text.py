"""Only the baseline pilot and fabricated timings are read. No compiler work."""
from pathlib import Path
from copy import deepcopy
from fractions import Fraction
import json,runpy
H=Path(__file__).resolve().parent
S=runpy.run_path(str(H/'replay.py'))
pilot=S['read']('run00a')
data=list(map(json.loads,(S['D']/'run00a/results.jsonl').read_bytes().splitlines()))
def fabricated(label):
    raw=deepcopy(data)
    rev=label.endswith('b')
    if rev:raw[13:19]=raw[13:19][::-1]
    raw[-1][-1]=label
    blocks=[]
    cases=['mid','wide','small']
    for i in range(4):
        start=(i+int(rev))%3
        for k in cases[start:]+cases[:start]:
            order='BAAB' if bool(i%2)^rev else 'ABBA'
            for pair in (['AA','AB'] if i in (0,3) else ['AB','AA']):
                trials=[]
                for j,c in enumerate(order):
                    x='A' if pair=='AA' else c
                    wall=100 if x=='A' else 94
                    if pair=='AA' and j in (1,2):wall=99
                    trials.append([x,wall,100 if x=='A' else 97,5,pilot['baselines'][k]['signature']])
                blocks.append(['timed',k,i,pair,order,trials])
    return raw[:19]+blocks+raw[19:]
count=0
def bad(d):
    global count
    try:S['verify'](d,d[-1][1])
    except (AssertionError,ValueError,TypeError,IndexError,StopIteration):
        count+=1
        return
    raise AssertionError('accepted mutation')
def change(d,path,replacement):
    d=deepcopy(d);cur=d
    for k in path[:-1]:cur=cur[k]
    cur[path[-1]]=replacement
    bad(d)
for path,v in [((0,2),8),((0,3,'original.py'),'0'*64),((6,6),'a'*64),((6,7),'b'*64),
               ((6,8,0,2),30),((6,8,1),40191),((6,8,2),'c'*64),((11,8,3),'e'*64),
               ((12,8,4),'a'*64),((12,8,5),'e'*64),((6,8,6,2),'1'*64),((6,8,7,2),'3'*64),
               ((7,3),'wrong rejection'),((9,1),'Device'),((13,2,4),'c'*64),((14,2,3),0),
               ((19,2),'bad hash'),((19,3),data[20][2]),((-2,2),'wrong suite'),((-1,1),'run01a')]:
    change(data,path,v)
guests=[]
for label in ('run01a','run01b'):
    rows=fabricated(label)
    guests.append(S['verify'](rows,label))
    for k,v in [(1,'wide' if rows[19][1]!='wide' else 'mid'),(2,2),(3,'AB'),(4,'invalid')]:change(rows,(19,k),v)
    for i in range(5):change(rows,(20,5,0,i),0)
    swap=deepcopy(rows)
    swap[19],swap[20]=swap[20],swap[19]
    bad(swap)
    bad(rows[:19]+rows[20:])
    bad(rows[:19]+[rows[19]]+rows[19:])
joint=S['aggregate'](pilot,*guests)
assert joint['primary_wall'] and not joint['cross_guest_changes']
for r in joint['cases'].values():
    assert not r['cpu']['clears_same_rule'] and r['cpu']['AB']['pct']==3
    assert r['wall']['noise']==Fraction(100,99) and r['wall']['AB']['pct']==6
    assert r['replay']['AB']['pct']==0 and r['replay']['clears_same_rule'] is None
g=deepcopy(guests)
for q in g[0]['blocks']:
    if q['rnd']==0 and q['pair']=='AA' and q['case']=='wide':q['wall']['pct']=-6
    if q['rnd']==1 and q['pair']=='AB' and q['case']=='mid':q['wall']['pct']=0
r=S['aggregate'](pilot,*g)
assert not r['primary_wall']
assert not r['cases']['wide']['wall']['clears_same_rule']
assert not r['cases']['mid']['wall']['clears_same_rule']
assert r['cases']['mid']['wall']['AB']['wins']==7 and r['cases']['mid']['wall']['AB']['pct']==6
g[0]['baselines']['small']['raw'][6][1]='0'*64
assert list(S['aggregate'](pilot,*g)['cross_guest_changes'])==['small_object_bytes']
print('PASS pilot, rejected',count,'corruptions, both placements, strict 3% and A/A ties, 7-win weak cell, object drift')
