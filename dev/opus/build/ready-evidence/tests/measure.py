"""Independent untimed callback traces for standalone arithmetic test builds."""
from pathlib import Path
import collections, json,os,runpy,subprocess as sp,sys,tempfile
api=runpy.run_path('slots.py')
emit,sha,call,source,build,notation,inspect,fingerprint=(api[k] for k in
    ('emit','sha','call','source','build','notation','inspect','fingerprint'))
py=[sys.executable,'-IBS']


def verify(events,arm,jobs,n,case):
    busy={}
    ready=set()
    reads=collections.Counter()
    compiles=collections.Counter()
    high=0
    overlap=0
    for t,func,edge,i,probe,tid in events:
        key=(i,probe)
        if edge=='call':
            assert tid not in busy
            if func=='compile_part':
                assert all(k!=key for f,k in busy.values())
                ready.discard(key)
                compiles[key]+=1
            else:
                assert 1<=i<=n and key in ready
                reads[key]+=1
                if any(f=='compile_part' for f,k in busy.values()):
                    overlap+=1
            busy[tid]=(func,key)
            high=max(high,len(busy))
        else:
            assert busy.pop(tid)==(func,key)
            if func=='compile_part':
                ready.add(key)
    assert not busy and 0<high<=jobs
    assert reads[(0,False)]==0
    repeats=2 if case=='retry' else 1
    assert reads==collections.Counter({(i,False):repeats for i in range(1,n+1)} |
        ({(i,True):1 for i in range(1,n+1)} if case=='discovery' else {}))
    assert all(compiles[(i,False)]>=1 for i in range(n+1))
    if case=='retry':
        assert 0<sum(1 for i in range(1,n+1) if compiles[(i,False)]==1)<n
    else:
        assert all(times==1 for times in compiles.values())
    if arm=='A' or jobs==1 or case=='ready':
        assert not overlap
    elif case in ('three','seven'):
        assert overlap>0
    return [high,overlap,sum(compiles.values()),sum(reads.values())]


def work(label,folder):
    src=folder/'src'
    emit('source',source(src,32,'96'))
    original=folder/'init'
    _,rows,active=build(src,original,None,'A',3)
    names={v[0]:k for k,v in rows.items()}
    use=lambda n:{names[i] for i in range(n)}
    for n in [31,96]:
        (folder/f'list{n}').write_text(notation(use(n)))
    for case in ['three','seven','serial','retry','discovery','ready']:
        n=7 if case=='seven' else 3
        jobs=1 if case=='serial' else 4
        options=['--pin-hints',folder/'list96']
        if case=='retry':options=['--pin-hints',folder/'list31']
        if case=='discovery':options=['--discover-pins']
        if case=='ready':options=['--previous',original,'--overlap-front-end']
        for arm,file in [('A','original.py'),('B','warp-split.py')]:
            path=folder/(case+arm)
            trace=folder/(case+arm+'.json')
            summary,_=call(*py,'observe.py',file,trace,'--src',src,'--slot',path,
                           '--parts',str(n),'--jobs',str(jobs),'--nvcc-threads','1',
                           '--split-compile','1',*options)
            events=json.loads(trace.read_text())
            emit('trace',case,arm,n,jobs,events)
            scores=verify(events,arm,jobs,n,case)
            assert summary.count('Repeating with')==int(case=='retry')
            assert inspect(path)==rows
            assert set((path/'.sp-pin').read_text().split())==use(
                96 if case in ('three','seven','serial') else 32)
            assert '128 template declarations' in call(*py,file,'--replay',path)[0]
            emit('check',case,arm,scores,fingerprint(rows))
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
