"""Compile and inspect arithmetic-only relinks. Never run the generated outputs."""
from pathlib import Path
import hashlib, json, os, re, resource, runpy, subprocess as sp, sys, tempfile
api = runpy.run_path('slots.py')
emit, sha, call, source, inspect, snapshots, fingerprint = (api[k] for k in ('emit','sha','call','source','inspect','snapshots','fingerprint'))
py=[sys.executable,'-IBS']
tools={'A':'original.py','B':'warp-split.py'}
cases={'mid':(128,96),'wide':(512,32),'small':(32,8)}
def cpu():
    z=resource.getrusage(resource.RUSAGE_CHILDREN)
    return round((z.ru_utime+z.ru_stime)*1e9)

def check(p, n, driver, *, fresh):
    folder=p/'.sp'
    meta=['p0.ptx.sha256','p0.gpu.sha256','af3.complete.gpu.sha256','af3.complete.ptx.sha256']
    stamps=[(folder/name).read_text().strip() for name in meta]
    assert all(re.fullmatch(r'[0-9a-f]{64}',d) for d in stamps)
    inventory=[set((folder/f'part{k}.syms').read_text().split()) for k in range(4)]
    rows=inspect(p,n)
    assert all(inventory) and set.union(*inventory)==set(rows) and sum(map(len,inventory))==n
    assert set((p/'.sp-pin').read_text().split())==inventory[0]
    assert {rows[k][0] for k in inventory[0]}==set(range(n//4))
    gl=[(folder/f'p{i}.gl').read_text().splitlines() for i in range(1,4)]
    assert all(lines==[f'#functions {len(o)}','#owners-sha256 '+sha('\n'.join(sorted(o)).encode())] for lines,o in zip(gl,inventory[1:]))
    obj=[sha((folder/f'p{i}.o').read_bytes()) for i in range(1,4)]
    assignments=[sha((folder/f'part{k}.{e}').read_bytes()) for k in range(4) for e in ('inc','syms')]
    nm,_=call('nm',p/'cf-af3-sp')
    assert len(re.findall(r'(?m)^[\da-f]+ T after_host_edit$',nm))==int(fresh)
    assert all((folder/name).stat().st_size for name in ['stub.c','p0.stub.c'])
    if fresh:
        assert (folder/'host_relink').is_dir() and not (folder/'host_relink/tmp').exists()
        assert all((folder/f'host_{k}.log').is_file() for k in ('pre_host','cudafe_host','cicc','gxx'))
    out,replay_ns=call(*py,driver,'--replay',p)
    assert f'{n} template declarations' in out and '8 partition files match' in out
    result=[list(map(len,inventory)),sum(r[1] for r in rows.values()),fingerprint(rows),fingerprint([sorted(q) for q in inventory]),fingerprint(gl),fingerprint(assignments),obj,stamps]
    return result,replay_ns


def sections(path):
    raw=path.read_bytes()
    items={}
    for match in re.finditer(r'^\s*\[\s*(\d+)\]\s+(\S+)\s+(\S+)\s+[A-Fa-f0-9]+\s+([A-Fa-f0-9]+)\s+([A-Fa-f0-9]+)\s',call('readelf','-SW',path)[0],re.M):
        index,name,kind,offset,size=match.groups()
        if kind=='NOBITS' or not int(index):continue
        start=int(offset,16)
        end=start+int(size,16)
        items[name]=[start,end,sha(raw[start:end])]
    assert '.text' in items and '.nv_fatbin' in items and '.strtab' in items,items
    return raw,items

def compare(a,b):
    x,u=a
    y,v=b
    mismatch=[key for key in sorted(u.keys()|v.keys()) if u.get(key)!=v.get(key)]
    diffs=[i for i,(l,r) in enumerate(zip(x,y)) if l!=r]
    details=[]
    last=-20
    for pos in diffs:
        if pos-last<20:continue
        keys=[s for s,(p,q,_) in u.items() if p<=pos<q]
        details.append([pos,keys,repr(x[max(0,pos-16):pos+26]),repr(y[max(0,pos-16):pos+26])])
        if len(details)>=4:break
        last=pos
    return [len(x),len(y),sha(x)==sha(y),len(diffs),mismatch,details]

def work(label,root):
    for k,(n,steps) in cases.items():
        obj=[]
        refs=[]
        for i,dirname in enumerate(['alpha','alpha','bravo']):
            folder=root/dirname
            folder.mkdir()
            try:
                src=folder/(k+'src')
                base=folder/(k+'base')
                code_hash=source(src,n//4,str(steps),n)
                status,t=call(*py,tools['A'],'--src',src,'--slot',base,'--prepare-host-only','--jobs','4','--parts','3','--nvcc-threads','1','--split-compile','1')
                assert status.count('Repeating with')==1
                ref,replay_ns=check(base,n,tools['A'],fresh=False)
                refs.append(ref)
                emit('base',k,i,code_hash,ref)
                obj.append([sections(base/'.sp'/f'p{j}.o') for j in range(1,4)])
            finally:
                import shutil
                shutil.rmtree(folder)
        assert all(ref[:6]==refs[0][:6] and ref[7]==refs[0][7] for ref in refs)
        for j in (1,2):
            for number,(a,b) in enumerate(zip(obj[0],obj[j]),1):
                emit('compare',k,j,number,compare(a,b))
    emit('ok',label)

if __name__=='__main__':
    assert __debug__ and os.cpu_count()==4
    assert sha(Path('original.py').read_bytes())=='0528563f0716e08c50a1d523d4546faaf6c370b6f962bf015303e07e1fe3569d'
    assert sha(Path('warp-split.py').read_bytes())=='cb5e4b9c265b57eb68e5f94061be8af2c2cf3059561e4afbd926909278e26b0a'
    emit('env',sys.version,os.cpu_count(),{p.name:sha(p.read_bytes()) for p in sorted(Path.cwd().glob('*.py'))})
    for tool in ('nvcc','cuobjdump','ar','nm','g++'):
        emit('tool',tool,call(tool,'--version')[0].splitlines()[:4])
    with tempfile.TemporaryDirectory() as td:
        for lib in ('cublas','cublasLt'):
            p=Path(td)/('lib'+lib+'.a')
            sp.run(['ar','rcs',str(p)],check=True)
            assert p.stat().st_size==8 and not sp.check_output(['ar','t',str(p)])
        os.environ['LIBRARY_PATH']=td+':'+os.environ.get('LIBRARY_PATH','')
        work(Path('order.txt').read_text(),Path(td))
