"""Spot-check the reducer against mutations, never running a benchmark."""
from pathlib import Path
import copy
import json
import runpy

r = runpy.run_path(str(Path(__file__).with_name('replay.py')))
root = Path(__file__).resolve().parents[2] / 'pairedstudy18'
fixtures = json.loads((root/'fixtures.json').read_bytes())
a,b = r['LABELS'][1:]
# Exercise both schedules using fabricated nanoseconds and pilot validation records.
r['guest'](root/'run10a',fixtures)
pilot = [json.loads(line) for line in (root/'run10a'/'results.jsonl').read_bytes().splitlines()]
outputs = {(x[1],x[2]):x[3][3] for x in pilot if x[0]=='warm'}
def synthetic(label, orderlist, sequence, offset):
    rows = copy.deepcopy(pilot)
    rows[0][1] = rows[-1][1] = label
    timed = []
    keys = list(outputs)
    for i,order in enumerate(orderlist):
        start = offset+i
        for name,stage in keys[start:]+keys[:start]:
            for pair in sequence[i].split():
                samples = [[arm,100 if arm=='A' else 90,80,outputs[name,stage]]
                           for arm in ('AAAA' if pair=='AA' else order)]
                timed.append(['sample',name,stage,i,pair,order,samples])
    return rows[:88]+timed+rows[88:]
rows = synthetic(a,['ABBA','BAAB']*2,['AA AB','AB AA','AB AA','AA AB'],0)
other = synthetic(b,['BAAB','ABBA']*2,['AB AA','AA AB','AA AB','AB AA'],1)
logs = {g:r['validate'](g,fixtures,fixture_rows) for g,fixture_rows in [(a,rows),(b,other)]}
for cell in outputs:
    check = r['reduce_cell'](logs,cell,0)
    if not check['qualifies'] or check['median_pct']!=10 or check['worst_aa_pct']!=0:
        raise RuntimeError(cell)

r['validate'](a,fixtures,rows)
for i,path,bad in [
    (0,[3],True),(0,[4,'measure.py'],'0'*64),
    (1,[4],'0'*64),(1,[7],'0'*64),(2,[4,'text'],26),
    (3,[3,3],'0'*64),(82,[2,1,1],'1'*64),
    (88,[3],1),(88,[4],'AB'),(88,[5],'BAAB'),(88,[6,2,0],'B'),
    (89,[6,2,1],0),(89,[6,1,2],-1),(89,[6,0,3],'2'*64),
    (-2,[2],'0'*64),(-1,[1],b),
]:
    test = copy.deepcopy(rows)
    node = test[i]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = bad
    try:
        r['validate'](a,fixtures,test)
    except ValueError:
        continue
    raise RuntimeError((i,path))
for test in (rows[:-1], rows+rows[-1:], rows[:89]+rows[90:91]+rows[89:90]+rows[91:]):
    try:
        r['validate'](a,fixtures,test)
    except ValueError:
        continue
    raise RuntimeError('record omission, duplication or reorder')
for case,ab,aa,passed in [('near',5,1,False),('equal',6,6,False),('near',6,5,True),
                          ('unique',-3,1,True),('unique',-4,1,False),('unique',-4,4,True)]:
    cell = (case,'front')
    logs = {g:{(cell,i,pair):(r['ORDERS'][i%2],[(0,0,gain)]) for i in range(4)
              for pair,gain in [('AB',ab),('AA',aa)]} for g in (a,b)}
    if r['reduce_cell'](logs,cell,0)['passed'] != passed:
        raise RuntimeError((case,ab,aa))
print('Passed 19 record mutation checks and 6 threshold checks')
