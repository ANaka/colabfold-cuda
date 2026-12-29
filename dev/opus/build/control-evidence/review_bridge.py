"""Validate eight opt-in and two serial compiler checks against the normalized original report."""
from pathlib import Path
import hashlib,itertools,json,runpy
root=Path(__file__).resolve().parent
p=root/"bridge35"
def sha(b):return hashlib.sha256(b).hexdigest()
trial=p/'run00a'
assert __debug__ and not (trial/'errors.log').read_bytes()
tools=runpy.run_path(str(root/'independent/score-lab35/replay.py'))
pilot=tools['read']('run00a')
sums={k:h for h,k in (s.split('  ') for s in (trial/'manifest.txt').read_text().splitlines())}
meta=json.loads((p/'orders.json').read_bytes())
expected={'order.txt':sha(b'run00a'), **{f:sha((p/f).read_bytes()) for f in ('measure.py','orders.json')}}
expected['start.sh']=sha((root/'lab35/start.sh').read_bytes())
assert expected['orders.json']=='496649d8388f7b39158c231ce0c340d7a641e7c7eb3e55dd4510f804cb553000'
assert expected['measure.py']=='3a6ef8a9bc09537d0843330fe2ccea97132cf91098bc88e0116afe2cee43c6e2'
assert meta['base']=='abf2e9b10fa672d28e10d03324e9c0649b9adf9a'
assert meta['files']['C-verify-split.py']==tools['PACKED']['verify-split.py']
assert meta['files']['base-verify-split.py']==tools['PACKED']['original.py']
assert sums=={**meta['files'],**expected}
assert len(sums)==len((trial/'manifest.txt').read_text().splitlines())
assert len(meta['cases'])==8
labels=[''.join(group)or 'stock' for i in range(4) for group in itertools.combinations('DPC',i)]
for i,key in enumerate(labels):
    atom=''if key=='stock' else key
    trees=meta['cases'][key]['orders']
    assert {''.join(x)or 'stock' for x in itertools.permutations(atom)}==set(trees)
    assert len(set(trees.values()))==1
rows=iter(map(json.loads,(trial/'results.jsonl').read_text().splitlines()))
env=next(rows)
assert env[0]=='env' and env[2]==4
assert [next(rows)[1] for _ in range(6)]==['g++','nvcc','cuobjdump','ar','objcopy','nm']
for parallel,keys in [(True,labels),(False,['stock','DPC'])]:
    for key in keys:
        name=key+('-parallel' if parallel else '-serial')
        tag,k,inputs,option,code,out,err=next(rows)
        assert [tag,k,option,code]==['suite',name,parallel,0]
        belongs={'verify-split.py':'DC','warp-indexed.py':'D','warp-pins.py':'P','warp-split.py':'','export-family.py':'',
                 'warp-quick.py':'','warp-stage.py':''}
        assert inputs=={f:sums[(''.join(c for c in changes if c in key)or 'base')+'-'+f]for f,changes in belongs.items()}
        assert len(out.splitlines())==310
        outinfo,normal=tools['pilot_output'](out,err)
        assert normal==pilot['normalized'],(name,normal)
        print(name,len(out.splitlines()),outinfo[-1],*normal)
assert next(rows)==['ok',10] and next(rows,None)is None
print('All 10 checks matched.')
