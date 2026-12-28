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
    elif case!='discard':
        assert all(times==1 for times in compiles.values())
    if arm=='A' or jobs==1 or case=='ready':
        assert not overlap
    elif case in ('three','seven'):
        assert overlap>0
    return [high,overlap,sum(compiles.values()),sum(reads.values())]


def prove(records,t0,events,case,n):
    # Profile hooks run inside each callback, but outside the timed scan.
    assert len(records)==1+int(case=='retry')
    comp=collections.defaultdict(list)
    read=collections.defaultdict(list)
    for t,fn,edge,i,probe,tid in events:
        if not probe:
            group=comp if fn=='compile_part' else read
            group[str(i)].append(t0+t)
    assert set(comp)==set(map(str,range(n+1)))
    assert set(read)==set(map(str,range(1,n+1)))
    if case=='discard':
        assert any(len(seq)>2 for seq in comp.values())
        comp={i:seq[-2:] for i,seq in comp.items()}
    for a,r in enumerate(records):
        assert r['attempt']==a+1 and r['ready']==(case=='ready')
        assert r['new_pins']==int(case=='retry' and a==0)
        assert set(r['scan_ns'])==set(read)
        assert set(r['compile_ns'])=={i for i,seq in comp.items() if len(seq)>2*a}
        for i,(s,e) in r['scan_ns'].items():
            start,stop=read[i][2*a:2*a+2]
            assert s<=start<=stop<=e<=r['joined_ns']
        for i,(s,e) in r['compile_ns'].items():
            start,stop=comp[i][2*a:2*a+2]
            assert start<=s<=e<=stop<=r['joined_ns']


def work(label,folder):
    src=folder/'src'
    emit('source',source(src,32,'96'))
    original=folder/'init'
    _,rows,active=build(src,original,None,'A',3)
    if not label.startswith('run01'):
        data,control,owners=build(src,folder/'control',None,'B',3)
        assert rows==control and active==owners
        emit('disabled',len(owners),fingerprint(rows))
    names={v[0]:k for k,v in rows.items()}
    use=lambda n:{names[i] for i in range(n)}
    for n in [31,32,96]:
        (folder/f'list{n}').write_text(notation(use(n)))
    os.environ['WARP_SCAN_TAIL']='1'
    if label.startswith('run01'):
        cases={'three':(3,96),'seven':(7,96),'balanced':(3,32)}
        for r in range(2):
            rev=bool(r)^label.endswith('b')
            order='BAAB' if rev else 'ABBA'
            for case in (reversed(cases) if rev else cases):
                n,count=cases[case]
                for pos,arm in enumerate(order):
                    file='original.py' if arm=='A' else 'warp-split.py'
                    path=folder/f'{case}{r}{pos}'
                    summary,elapsed=call(*py,file,'--src',src,'--slot',path,
                                '--parts',str(n),'--jobs','4','--nvcc-threads','1',
                                '--split-compile','1','--pin-hints',folder/f'list{count}')
                    records=[json.loads(s.split(' ',1)[1]) for s in summary.splitlines()
                             if s.startswith('WARP_SCAN_TAIL ')]
                    assert len(records)==1 and not records[0]['new_pins']
                    assert 'Repeating with' not in summary
                    assert inspect(path)==rows
                    assert set((path/'.sp-pin').read_text().split())==use(count)
                    assert '128 template declarations' in call(*py,file,'--replay',path)[0]
                    emit('sample',case,r,pos,arm,n,elapsed,records[0],fingerprint(rows))
        emit('ok',label)
        return
    for case in ['three','seven','serial','retry','discovery','ready','discard']:
        n=7 if case=='seven' else 3
        jobs=1 if case=='serial' else 4
        options=['--pin-hints',folder/'list96']
        if case=='retry':options=['--pin-hints',folder/'list31']
        if case=='discovery':options=['--discover-pins']
        if case in ('ready','discard'):options=['--previous',original,'--overlap-front-end']
        if case=='discard':
            p=src/'af3/src/af3.cu'
            p.write_text(p.read_text().replace('demo<127>', 'demo<128>'))
        edited=None
        for arm,file in [('A','original.py'),('B','warp-split.py')]:
            path=folder/(case+arm)
            trace=folder/(case+arm+'.json')
            summary,_=call(*py,'observe.py',file,trace,'--src',src,'--slot',path,
                           '--parts',str(n),'--jobs',str(jobs),'--nvcc-threads','1',
                           '--split-compile','1',*options)
            t0,events=json.loads(trace.read_text())
            emit('trace',case,arm,n,jobs,t0,events)
            records=[json.loads(s.split(' ',1)[1]) for s in summary.splitlines()
                     if s.startswith('WARP_SCAN_TAIL ')]
            emit('report',case,arm,records)
            prove(records,t0,events,case,n)
            scores=verify(events,arm,jobs,n,case)
            assert summary.count('Repeating with')==int(case=='retry')
            assert ('discarding provisional objects' in summary)==(case=='discard')
            if case=='discard':
                test=inspect(path,[*range(127),128])
                assert all(test[k]==v for k,v in rows.items() if v[0]<127)
                if edited is None:edited=test
                assert edited==test
            else:
                test=inspect(path)
                assert test==rows
            expected=use(96 if case in ('three','seven','serial') else 32)
            if case=='discard':
                # The new registration must be conservatively pinned.
                expected=expected|{k for k,v in test.items() if v[0]==128}
                assert len(expected)==33
            assert set((path/'.sp-pin').read_text().split())==expected
            assert '128 template declarations' in call(*py,file,'--replay',path)[0]
            emit('check',case,arm,scores,fingerprint(test))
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
