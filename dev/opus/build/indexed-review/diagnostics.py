"""Separate diagnostic checks, using the same inputs as the timing run."""
from pathlib import Path
import os,runpy,subprocess as sp,sys,tempfile
kit=runpy.run_path('slots.py')
emit,sha,call=(kit[k] for k in ('emit','sha','call'))

def work(label,folder):
    slots=list(kit['prepare'](folder))
    for case,slot,active,direct in slots:
        exe=sha((slot/'cf-af3-sp').read_bytes())
        expected='SHA256 '+exe+' cf-af3-sp\n'
        rows=[]
        for mode in ('report','hints'):
            for tool,extra in [('original.py',[]),('warp-pins.py',['--review-jobs','4'])]:
                p=sp.run([sys.executable,'-IBS',tool,slot,'--review-main',mode,*extra],
                         capture_output=True,check=True,timeout=120)
                lines=p.stderr.decode().splitlines(keepends=True)
                if extra:
                    status=lines.pop(2)
                    assert status.startswith('Indexed ')
                assert lines[0]==expected and len(lines)==3
                rows.append(''.join(lines))
        assert len(set(rows))==1
        emit('diagnostic',case,exe,sha(rows[0].encode()),sha(rows[0].removeprefix(expected).encode()),rows[0])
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
