"""Verify an incomplete 2-CPU timing series and offline diagnostic history. No score for this group."""
from pathlib import Path
from collections import Counter
import hashlib,json,runpy

root=Path(__file__).resolve().parent
assert __debug__, 'keep checks enabled'
tools=runpy.run_path(str(root/'independent/score-landed37/replay.py'))
sha=lambda data:hashlib.sha256(data).hexdigest()
folder=root/'landed37'
record=json.loads((root/'notes/verified1041.json').read_bytes())
tools['check_record'](root/'notes/verified1041.json')
# Both guests completed before the stop. Keep these observations separate.
group=tools['report']('first2',folder)
assert len(group['guests'])==2 and all(len(t['calls'])==8 for t in group['guests'])
assert all(t['cores']==2 for t in group['guests'])
label='run31a'
third=folder/label
assert not (folder/'run31b').exists()
manifest=tools['files'](label,folder)
assert (third/'manifest.txt').read_text()==''.join(f'{v}  {k}\n' for k,v in sorted(manifest.items()))
data=(third/'results.jsonl').read_bytes()
assert sha(data)=='264beac096958adb1945cb2564b6c9960fc3a45ef94ee265c49b84e1254f8fb4'
rows=list(map(json.loads,data.splitlines()))
assert len(rows)==8
assert rows[0][:4]==['env',label,tools['PYTHON'],2]
assert rows[0][4]=={k:v for k,v in manifest.items() if k.endswith('.py')}
assert sha(json.dumps(rows[1:7],sort_keys=True).encode())==tools['TOOLS']
assert rows[7][:4]==['call','AB','ABBA',0] and rows[7][-1][0]=='A' and rows[7][-1][3]==0
assert rows[7][-1][-2:]==[tools['EXPECTED_SUMMARY'],tools['COUNTS']]
error=(third/'errors.log').read_bytes()
assert sha(error)=='7bd1f5d54a08a28522de1049169cddbefc8982f6fc08306c4f55863cb6858299'
assert all(token in error for token in (b'check_overlap_names',b'finish_check(rename',b'independent/cast',b'Unexpected result from',b'RuntimeError: 1'))
print('STOP 2 vCPUs, 17 successful invocations then a parallel failure in the generated cast build.')
print('The command status and diagnostic preceding the retained .log suffix are unavailable. No timing verdict.')
def diagnostic(name,label):
    study=root/name
    folder=study/label
    sums={**record['scripts'],'order.txt':sha(label.encode()),'start.sh':sha((study/'start.sh').read_bytes()),'measure.py':sha((study/'measure.py').read_bytes())}
    assert (folder/'manifest.txt').read_text()==''.join(f'{v}  {k}\n' for k,v in sorted(sums.items()))
    assert not (folder/'errors.log').read_bytes()
    records=list(map(json.loads,(folder/'results.jsonl').read_bytes().splitlines()))
    assert records[0]==['env',label,2,{k:v for k,v in sums.items()if k.endswith('.py')}]
    return records[1:]
for test,batches in (('run30a',2),('run30b',128)):
    history=diagnostic('diagnose39',test)
    assert len(history)==batches+3
    assert history[0]==['check','Ordinary kernel rename and include-only change checks passed.']
    assert history[1][:2]==['before',3]
    assert history[-1]==['done',batches,0]
    counts=Counter()
    for i,(tag,j,pair) in enumerate(history[2:-1]):
        assert tag=='batch' and j==i and len(pair)==2
        for files in pair:
            assert set(files)<=set(f'p{k}.{suffix}' for k in (0,1) for suffix in ('csv','log','raw.o'))
            counts[tuple(files)]+=1
    print('Isolated cast checks',test,2*batches,'passed. Provisional files discarded',dict(counts))
for test,n in (('run30a',1),('run30b',20)):
    history=diagnostic('diag40',test)
    assert history[-1]==['done',n,0] and len(history)==n+1
    for i,row in enumerate(history[:-1]):
        assert row[:3]==['result',i,0] and row[-2:]==[54,13] and len(row)==7
        assert all(tools['valid'](s) for s in row[3:5])
    print('Diagnostic suites',test,n,'passed, excluded from timing.')
print('The diagnostic commands cannot identify the original failure or confirm that it is fixed.')
