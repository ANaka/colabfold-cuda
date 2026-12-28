"""Compare barrier and work-conserving schedules on fresh arithmetic objects."""
from pathlib import Path
import hashlib,json,os,re,resource,runpy,subprocess as sp,sys,tempfile,time
schedule=runpy.run_path('schedule.py')['schedule']
fixture=runpy.run_path('fixture.py')
clock=time.monotonic_ns
def emit(*row):
    print(json.dumps(row),flush=True)
def sha(data):
    return hashlib.sha256(data).hexdigest()
def cpu():
    return sum(x.ru_utime+x.ru_stime for x in (resource.getrusage(resource.RUSAGE_SELF),
                                              resource.getrusage(resource.RUSAGE_CHILDREN)))
def inspect(path,shape):
    n,repeats=shape
    def dump(mode):
        p=sp.run(['cuobjdump',mode,path],stdin=sp.DEVNULL,capture_output=True,timeout=90)
        p.check_returncode()
        assert not p.stderr,p.stderr[:120]
        return p.stdout
    text=dump('-sass')
    resources=re.findall(rb'Function ([^:\s]+):\s+([^\n]+)',dump('-res-usage'))
    records=dict(resources)
    assert len(resources)==len(records)==n
    output={}
    for block in text.split(b'Function : ')[1:]:
        symbol=block.partition(b'\n')[0].strip()
        match=re.fullmatch(rb'_Z5benchILi(\d+)EEvPf',symbol)
        assert match
        i=int(match[1])
        assert 0<=i<n and i not in output
        words=re.findall(rb'/\* 0x([0-9a-fA-F]{16}) \*/',block)
        counts=(block.count(b'FFMA'),block.count(b'c[0x3]'),block.count(b'c[0x4]'))
        assert counts==(repeats,int(i%3==0),int(i%3==1)) and words and not len(words)%2
        output[i]=(len(words)//2,sha(b''.join(words)),records[symbol].decode(),*counts)
    assert len(output)==n
    return [len(output),sum(x[0] for x in output.values()),sha(json.dumps(output,sort_keys=True).encode())]

layouts={'four':[(96,512)]+[(32,512)]*3,
         'eight':[(144,672)]+[(24,384)]*7,
         'flat':[(32,512)]*4,
         'late':[(32,512)]*3+[(96,512)]}
def validate(events,n,overlap):
    assert len(events)==2*n-1 and sorted((p,i) for p,i,*_ in events)==[(0,i) for i in range(n)]+[(1,i) for i in range(1,n)]
    assert all(0<=sent<=start<end for p,i,sent,start,end in events)
    builds=events[:n]
    scans=events[n:]
    assert [e[2] for e in builds]==sorted(e[2] for e in builds)
    assert all(s[2]>=builds[s[1]][4] and s[2]>=builds[-1][2] for s in scans)
    active=peak=0
    for _,change in sorted(t for e in events for t in ((e[3],1),(e[4],-1))):
        active+=change
        peak=max(peak,active)
    assert 0<peak<=4 and not active
    if not overlap:
        assert min(s[2] for s in scans)>=max(x[4] for x in builds)

def run_trial(case,arm):
    shapes=layouts[case]
    files=sources[case]
    with tempfile.TemporaryDirectory() as work:
        paths=[Path(work)/f'unit{i}.o' for i in range(len(files))]
        def compile_one(i):
            fixture['build'](files[i],paths[i])
        def inspect_one(i):
            return inspect(paths[i],shapes[i])
        before=cpu()
        t=clock()
        results,events=schedule(len(paths),4,arm=='B',compile_one,inspect_one)
        elapsed=clock()-t
        cpu_ns=round((cpu()-before)*1e9)
        main=inspect_one(0)
        total=clock()-t
        whole_cpu_ns=round((cpu()-before)*1e9)
        checks=[main,*results]
        assert refs.setdefault(case,checks)==checks
        events=[[p,i,s-t,a-t,b-t] for p,i,s,a,b in events]
        validate(events,len(paths),arm=='B')
        return [arm,elapsed,cpu_ns,total,whole_cpu_ns,sha(json.dumps(checks).encode()),events]

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Leave assertions enabled')
    assert os.cpu_count()==len(os.sched_getaffinity(0))==4
    name=Path('order.txt').read_text().strip()
    rev=name.endswith('b')
    emit('env',name,os.cpu_count(),sys.version,{f:sha(Path(f).read_bytes()) for f in ('fixture.py','measure.py','schedule.py')})
    for tool in ('nvcc','cuobjdump','g++'):
        emit('tool',tool,sp.check_output([tool,'--version'],text=True).splitlines()[:4])
    sources={}
    refs={}
    for case,shapes in layouts.items():
        srcs=[Path(f'{case}_{i}.cu').resolve() for i in range(len(shapes))]
        stamps=[fixture['fixture'](path,n,d) for path,(n,d) in zip(srcs,shapes)]
        emit('source',case,shapes,stamps)
        sources[case]=srcs
    cases=list(layouts)
    for case in (cases[::-1] if rev else cases):
        calls=[run_trial(case,arm) for arm in ('BA' if rev else 'AB')]
        emit('ready',case,refs[case],calls)
    if not name.startswith('run00'):
        for r in range(4):
            order='BAAB' if (r%2)^rev else 'ABBA'
            start=(r+rev)%4
            for case in cases[start:]+cases[:start]:
                for pair in (['AB','AA'] if (r in (0,3))^rev else ['AA','AB']):
                    emit('timed',r,case,pair,order,[run_trial(case,pair[k=='B']) for k in order])
        emit('done',128)
    else:emit('checked',4)
