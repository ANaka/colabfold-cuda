"""Check failure paths with real tools on isolated, generated arithmetic inputs only."""
from pathlib import Path
from contextlib import redirect_stderr
import io,json,os,runpy,shutil,subprocess as sp,sys,tempfile
api=runpy.run_path("slots.py")
emit,sha,call,source,build,notation,snapshots=(api[k] for k in ("emit","sha","call","source","build","notation","snapshots"))
fixture=runpy.run_path('fixture.py')['fixture']
review=runpy.run_path('warp-pins.py')['review_references']


def check_images(folder):
    obj,names,_=fixture("uniform")
    selected=set(list(names)[1:-2])
    direct={name for i,name in enumerate(names) if i%3 in (0,1)} & selected
    for case,targets in [("one",[]),("older",[80]),("multi",[80,"90a"])]:
        if targets:
            obj=folder/(case+'.o')
            flags=[f'-gencode=arch=compute_{cc},code=sm_{cc}' for cc in targets]
            call('nvcc','-std=c++17','-O2',*flags,'-static-global-template-stub=false',
                 '-c','uniform.cu','-o',obj)
        table=call('cuobjdump','-lelf',obj)[0].splitlines()
        assert sum(1 for line in table if line.startswith("ELF file"))==max(1,len(targets))
        assert obj.stat().st_size > 2**21
        results=[]
        for jobs in (1,4):
            with tempfile.TemporaryDirectory() as td:
                scratch=Path(td)
                shutil.copyfile(obj,scratch/'p0.raw.o')
                (scratch/'part0.syms').write_text(notation(selected))
                with redirect_stderr(io.StringIO()) as output:
                    found=review(scratch,selected,jobs)
                assert found==direct
                msg=output.getvalue().strip()
                if jobs==1:assert not msg
                elif case=="one":assert msg.startswith("Indexed main review with 4 readers.")
                else:assert msg.endswith("Retrying with cuobjdump.")
                results.append([jobs,msg,len(found),sha(notation(found).encode())])
        emit('images',case,table,results)


def check_cli(folder):
    src=folder/'src'
    source(src,40,'96')
    _,rows,_=build(src,folder/'initial',None)
    seed=folder/'seed'
    keep={key for key,row in rows.items() if row[0]<96}
    expect=notation({key for key,row in rows.items() if row[0]<40}).encode()
    seed.write_text(notation(keep))
    source(src,40,'512')
    slot=folder/'test'
    meta,records,main=build(src,slot,seed)
    assert not meta[2] and main==keep and set(records)==set(rows)
    original=snapshots(slot)
    wrappers=folder/'wrappers'
    wrappers.mkdir()
    scratch=folder/'empty'
    scratch.mkdir()
    # Run actual CUDA tool binaries. Exercise a late unsuccessful exit, rejected output,
    # and a separate failing direct scan. Only the test process receives these wrappers.
    nvdisasm=shutil.which('nvdisasm')
    cuobjdump=shutil.which('cuobjdump')
    assert nvdisasm and cuobjdump
    for command,script in [('nvdisasm',f'''#!/bin/bash
set -eu
if [ "$1" != "-c" ]; then exec "{nvdisasm}" "$@"; fi
echo begin >>"$TRACE"
case "$FAULT" in
    early) printf 'unexpected format\\n'; exit 1 ;;
    empty) exit 0 ;;
esac
"{nvdisasm}" "$@"
echo done >>"$TRACE"
case "$FAULT" in
    status|both) exit 7 ;;
    stderr) printf 'test warning\\n' >&2 ;;
    stdout) printf 'test warning\\n' ;;
esac
'''),('cuobjdump',f'''#!/bin/bash
set -eu
if [ "$1" = "-sass" ]; then
    echo direct >>"$TRACE"
    if [ "$FAULT" = "both" ]; then exit 9; fi
fi
exec "{cuobjdump}" "$@"
''')]:
        path=wrappers/command
        path.write_text(script)
        path.chmod(0o700)
    for fault in ('ok','early','empty','stderr','stdout','status','both'):
        trace=folder/(fault+'.trace')
        config=dict(os.environ,TMPDIR=str(scratch),PATH=str(wrappers)+':'+os.environ['PATH'],
                    FAULT=fault,TRACE=str(trace))
        cmd=[sys.executable,'-IBS','warp-pins.py',slot,'--review-main','hints','--review-jobs','4']
        p=sp.run(cmd,stdin=sp.DEVNULL,capture_output=True,env=config,timeout=90)
        timeline=trace.read_text().splitlines()
        assert timeline.count('begin')==4, (fault,timeline,p.stderr[-300:])
        if fault not in ('early','empty'):assert timeline.count('done')==4
        if fault=='ok':
            assert 'direct' not in timeline and b'Indexed main review' in p.stderr
        else:
            assert timeline[-1]=='direct' and timeline.count('direct')==1
            assert b'Retrying with cuobjdump.' in p.stderr
        if fault=='both':
            assert p.returncode==1 and not p.stdout and b'Split check failed.' in p.stderr
        else:
            assert p.returncode==0 and p.stdout==expect
        assert not list(scratch.iterdir()) and snapshots(slot)==original
        emit('case',fault,p.returncode,timeline,sha(p.stdout),len(p.stdout))


def work(label,folder):
    check_images(folder)
    check_cli(folder)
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
