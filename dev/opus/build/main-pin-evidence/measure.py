"""Read-only pin review on synthetic integer compiler fixtures. Never run outputs."""
from pathlib import Path
import hashlib,json,os,re,shutil,subprocess as sp,sys,tempfile,time

def emit(*args):
    print(json.dumps(args),flush=True)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def call(*args):
    t=time.monotonic_ns()
    result=sp.run(args,stdin=sp.DEVNULL,capture_output=True,text=True,timeout=130)
    elapsed=time.monotonic_ns()-t
    if result.returncode:
        print(args,result.stdout[-1350:],result.stderr[-1350:],file=sys.stderr)
        result.check_returncode()
    assert 'C7512' not in result.stderr
    return result.stdout,elapsed

def snapshots(root):
    return {str(p.relative_to(root)):(p.stat().st_mtime_ns,sha(p.read_bytes()))
            for p in root.rglob('*') if p.is_file()}

def source(root,readers):
    # Use the empty scaffolding required by the upstream compiler smoke test.
    for name in ('af3/src','cpp/featurise','ef2/src','af2/src','plm'):
        d=root/name
        d.mkdir(parents=True,exist_ok=True)
        (d/'empty.h').write_text('#pragma once\n')
    (root/'cpp/featurise/standalone.cpp').write_text('int host_value(int a){return a+1;}\n')
    p=root/'af3/src'
    (p/'fp8_extra.cuh').write_text('#pragma once\n')
    (p/'fp8pair.cu').write_text('#include "fp8_extra.cuh"\nint unused_peer(int i){return i*5;}\n')
    code="""#include <cuda_runtime.h>
__device__ int counter;
struct Param { unsigned* p; };
template<int C>
__global__ void demo(const __grid_constant__ Param a) {
    if constexpr(C < READERS) atomicAdd(&counter,1);
    unsigned x = a.p[threadIdx.x] ^ C;
    #pragma unroll
    for(int i=0;i<96;++i) x=(x^(x>>11))*1664525u+C+1;
    a.p[threadIdx.x]=x;
}
void launch(Param a) {
""".replace('READERS',str(readers))
    code+=''.join(f'  demo<{k}><<<1,32>>>(a);\n' for k in range(128))
    code+='}\nint main(){return 0;}\n'
    (p/'af3.cu').write_text(code)
    return sha(code.encode())

def inspect(root):
    exe=str(root/'cf-af3-sp')
    usage=call('cuobjdump','-res-usage',exe)[0]
    resources=re.findall(r'Function ([^:\s]+):\s+([^\n]+)',usage)
    assert len(resources)==len(dict(resources))==128
    rows={}
    for block in call('cuobjdump','-sass',exe)[0].split('Function : ')[1:]:
        key=block.splitlines()[0].strip()
        words=re.findall(r'/\* 0x([0-9a-f]{16}) \*/',block)
        assert words and len(words)%2==0 and key not in rows
        i=int(re.search(r'demoILi(\d+)E',key)[1])
        rows[key]=(i,len(words)//2,sha(''.join(words).encode()),dict(resources)[key])
    assert len(rows)==128 and {r[0] for r in rows.values()}==set(range(128))
    return rows

def fingerprint(records):
    return sha(json.dumps(records,sort_keys=True).encode())

def notation(symbols):
    return ''.join(s+'\n' for s in sorted(symbols))

py=[sys.executable,'-IBS']
def build(src,dest,seed):
    opts=['--src',src,'--slot',dest,'--parts','3','--jobs','4','--nvcc-threads','1','--split-compile','1']
    if seed is not None:opts+=['--pin-hints',seed]
    status,elapsed=call(*py,'warp-split.py',*opts)
    replay,replay_ns=call(*py,'warp-split.py','--replay',dest)
    assert '128 template declarations' in replay
    rows=inspect(dest)
    owners=[set((dest/f'.sp/part{k}.syms').read_text().split()) for k in range(4)]
    assert set.union(*owners)==set(rows) and sum(map(len,owners))==128
    assert set((dest/'.sp-pin').read_text().split())==owners[0]
    tally=[sum(rows[k][1] for k in group) for group in owners]
    data=[elapsed,replay_ns,status.count('Repeating with'),status.count('Compiled part '),
          list(map(len,owners)),tally,fingerprint(rows),fingerprint([sorted(o) for o in owners])]
    return data,rows,owners[0]

def work(label,folder):
    src=folder/'src'
    emit('source',40,source(src,40))
    initial=folder/'reference'
    init,ref,active=build(src,initial,None)
    names={v[0]:k for k,v in ref.items()}
    use=lambda n:{names[i] for i in range(n)}
    emit('initial',init)
    assert active==use(40)
    broad=folder/'prior'
    a=folder/'seed-a'
    b=folder/'seed-b'
    a.write_text(notation(use(56)))
    pre,pre_ref,main=build(src,broad,a)
    assert main==use(56) and pre_ref==ref
    # A name for an older entry that has disappeared from the current inventory.
    retired={'_Z7retiredv'}
    a.write_text(notation(main|retired))
    (broad/'.sp-pin').write_bytes(a.read_bytes())
    before=snapshots(broad)
    opt=[*py,'warp-pins.py',broad,'--review-main']
    text,t_report=call(*opt,'report')
    report=json.loads(text)
    assert report==dict(active=56,direct=40,unmatched=1,no_direct_marker=sorted(use(56)-use(40)))
    hints,t_hints=call(*opt,'hints')
    assert hints==notation(use(40)|retired) and snapshots(broad)==before
    b.write_text(hints)
    emit('report',pre,report,t_report,t_hints,fingerprint(before))
    seeds={'A':a,'B':b}
    targets={}
    def test(readers,arm):
        with tempfile.TemporaryDirectory(dir=folder) as t:
            slot=Path(t)/'fresh'
            meta,rows,main=build(src,slot,seeds[arm])
            assert main==use(56 if arm=='A' else readers)
            assert meta[2]==int(readers==56 and arm=='B')
            if readers==40:assert rows==ref
            assert targets.setdefault(readers,rows)==rows
            return meta
    rev=label.endswith('b')
    for n in (40,56):
        emit('source',n,source(src,n))
        for arm in ('BA' if rev else 'AB'):
            emit('reference',n,arm,test(n,arm))
    assert {name for name in ref if targets[56][name]!=ref[name]}==use(56)-use(40)
    if not label.startswith('run00'):
        for r in range(4):
            order='BAAB' if (r%2)^rev else 'ABBA'
            for n in ([56,40] if (r%2)^rev else [40,56]):
                source(src,n)
                pairs=['AB','AA'] if (r in (0,3))^rev else ['AA','AB']
                for pair in pairs:
                    emit('timed',n,r,pair,order,[test(n,pair[mark=='B']) for mark in order])
    assert snapshots(broad)==before
    emit('ok',label)

if __name__=='__main__':
    assert __debug__ and os.cpu_count()==4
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
