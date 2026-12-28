"""Whole synthetic split builds, including final link and assignment audit. Outputs never run."""
from pathlib import Path
import hashlib,json,os,runpy,subprocess as sp,sys,tempfile
api=runpy.run_path('slots.py')
emit,sha,call,source,build,notation=(api[k] for k in ('emit','sha','call','source','build','notation'))


def work(label,folder):
    reverse=label.endswith('b')
    src=folder/'src'
    emit('source',source(src,32,'96'))
    initial=folder/'initial'
    init,rows,active=build(src,initial,None,'A',3)
    emit('initial',init)
    names={v[0]:k for k,v in rows.items()}
    use=lambda n:{names[i] for i in range(n)}
    assert active==use(32) and init[3]==1
    cases={'three':(3,96),'seven':(7,96),'balanced':(3,32)}
    reference={}
    for n in (96,32):
        (folder/f'seed{n}').write_text(notation(use(n)))

    def trial(case,arm):
        parts,n=cases[case]
        with tempfile.TemporaryDirectory(dir=folder) as d:
            result,records,owners=build(src,Path(d)/'slot',folder/f'seed{n}',arm,parts)
            assert records==rows and owners==use(n)
            assert result[3]==0 and result[4]==parts+1
            assert reference.setdefault(case,result[3:])==result[3:]
            return [arm,*result]

    case='balanced'
    for arm in ('BA' if reverse else 'AB'):
        emit('check',case,trial(case,arm))
    for r in range(8):
        order='BAAB' if bool(r%2)^reverse else 'ABBA'
        for pair in (['AA','AB'] if bool(r%4 in (0,3))^reverse else ['AB','AA']):
            emit('timed',case,r,pair,order,[trial(case,pair[idx=='B']) for idx in order])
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
