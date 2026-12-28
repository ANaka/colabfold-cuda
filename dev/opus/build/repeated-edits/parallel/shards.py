"""Three arithmetic layouts on four workers with the same 151 public identities."""
from pathlib import Path
import contextlib,json,os,runpy,tempfile
from concurrent.futures import ThreadPoolExecutor
globals().update(runpy.run_path("audit.py"))
clock=time.perf_counter_ns
ids=list(range(151))
slots=[(i,0) for i in ids]
cases={'pair':{i for i in ids if i%6 in (4,5)},'single':{41},'cold':{42},'original':set()}

def groups(mode):
    assert mode in ('M','G','Q')
    blocks={f'part{x:02}':list(range(6*x,6*x+(6 if mode=='M' else 4))) for x in range(25)}
    if mode=='G':
        blocks['together']=sorted(cases['pair'])
    elif mode=='Q':
        for lo,hi in ((0,7),(7,13),(13,19),(19,25)):
            blocks[f'set{lo:02}']=sorted(i for i in cases['pair'] if lo<=i//6<hi)
    blocks['anchor']=[150]
    assert sorted(k for group in blocks.values() for k in group)==ids
    return blocks

def cuda(keys,edit):
    # Same primary definition everywhere. Each specialization has a single owner.
    source='template<int> struct Delta;\n'
    for i in keys:
        n=0
        if i in cases[edit]:
            n={4:1000,5:2000}[i%6] if edit=='pair' else 3000
        source+=f'template<> struct Delta<{i}> {{ static constexpr int n = {n}; }};\n'
    source+='template<int I, int R> __global__ void add_one(float *p) {\n'
    source+='    p[0] += float(I+1+Delta<I>::n);\n}\n'
    source+=''.join(f'extern "C" const void *{getter(i,0)}() {{ return reinterpret_cast<const void *>(add_one<{i},0>); }}\n' for i in keys)
    return source

def source_set(mode,edit):
    return {k:cuda(v,edit).encode() for k,v in groups(mode).items()}

def summary(signatures):
    return sha(json.dumps(signatures,sort_keys=True).encode())

def stage(fn,items,peaks):
    def timed(item):
        start=clock()
        result=fn(item)
        return result,start,clock()
    if len(items)==1:
        calls=[timed(items[0])]
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            calls=list(pool.map(timed,items))
    events=sorted(event for _,a,b in calls for event in ((a,1),(b,-1)))
    peak=active=0
    for _,delta in events:
        active+=delta
        peak=max(active,peak)
    assert active==0 and 0<peak<=4
    peaks.append(peak)
    return dict(zip(items,[c[0] for c in calls]))

def images(file,cache,expected,priming,peaks):
    combined={}
    trace=[]
    path=Path(file).resolve()
    with tempfile.TemporaryDirectory() as d:
        sp=subprocess.run(['cuobjdump','-xelf','all',str(path)],cwd=d,check=True,
                          capture_output=True,stdin=subprocess.DEVNULL,timeout=60)
        blobs=sorted(Path(d).iterdir())
        assert len(blobs)==expected and all(x.suffix=='.cubin' for x in blobs)
        content={p:p.read_bytes() for p in blobs}
        uncached=[p for p in blobs if content[p] not in cache]
        uncached.sort(key=lambda p:(-len(content[p]),p.name))
        found=stage(lambda p:disassemble(str(p)),uncached,peaks)
        for p,data in content.items():
            assert data
            hit=data in cache
            if hit:
                words=cache[data]
            else:
                words=found[p]
                if priming:cache[data]=words
            assert not combined.keys()&words.keys()
            combined.update(words)
            trace.append([len(data),sha(data),hit,len(words)])
    return combined,trace

class SourceBuild:
    def __init__(self, mode):
        self.mode=mode
        self.dir=Path(mode).resolve()
        self.dir.mkdir()
        self.base=source_set(mode,'original')
        self.count=len(self.base)+1
        self.cache={}
        self.files={}

    def compile(self,case,reference=None):
        original=case=='original'
        desired=source_set(self.mode,case)
        keys=groups(self.mode)
        with contextlib.chdir(self.dir):
            clocks=[clock()]
            if original:
                Path('drive.cpp').write_text(driver(slots))
                compile_host('drive')
                self.host=digest('drive.host.o')
            else:assert digest('drive.host.o')==self.host
            changed=[]
            parts=[]
            for unit,data in desired.items():
                if original:
                    Path(unit+'.cu').write_bytes(data)
                else:
                    assert Path(unit+'.cu').read_bytes()==self.base[unit]
                    assert digest(unit+'.o')==self.files[unit]
                if original or data!=self.base[unit]:
                    src=unit if original else 'edit_'+unit
                    if not original:Path(src+'.cu').write_bytes(data)
                    changed.append(src)
                else:
                    src=unit
                parts.append(src)
            dirty=[u for u,group in keys.items() if cases[case].intersection(group)]
            assert changed==(list(keys) if original else ['edit_'+u for u in dirty])
            clocks.append(clock())
            peaks=[]
            changed.sort(key=lambda u:(-len(keys[u.removeprefix('edit_')]),u))
            stage(compile_cuda,changed,peaks)
            clocks.append(clock())
            if original:self.files={u:digest(u+'.o') for u in self.base}
            link('output','drive',*parts)
            clocks.append(clock())
            signatures,stats,trace=audit('output',slots,slots,'drive',
                lambda path:images(path,self.cache,self.count,original,peaks),list(keys.values()))
            if reference is not None:assert signatures==reference
            if not original:
                assert all(digest(k+'.o')==v for k,v in self.files.items())
            clocks.append(clock())
            misses=sum(not item[2] for item in trace)
            assert misses==len(changed)+(1 if original else 0), (case,self.mode,misses,changed)
            if not original:
                modified={k for k,v in signatures.items() if self.signatures[k]!=v}
                assert modified=={kernel(i,0) for i in cases[case]}, (case,len(modified))
                assert all(self.signatures[k][1]==v[1] for k,v in signatures.items())
            else:self.signatures=signatures
            costs=[b-a for a,b in zip(clocks,clocks[1:])]+[clocks[-1]-clocks[0]]
            metrics=[self.mode,case,len(changed),misses,sum(t[0] for t in trace),sum(t[0] for t in trace if t[2]),stats,summary(signatures),costs]
            assert len(peaks)==2
            return signatures,metrics+[peaks],trace

    def direct(self,expected):
        words=disassemble(str(self.dir/'output.elf'))
        assert words=={k:v[0] for k,v in expected.items()}
        return summary(words)

