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
    previous={}
    for case,(parts,n) in cases.items():
        previous[case]=folder/('previous'+case)
        data,records,owners=build(src,previous[case],folder/f'seed{n}','A',parts)
        assert records==rows and owners==use(n) and data[3]==0
        reference[case]=data[3:]
    prior={case:api['snapshots'](p) for case,p in previous.items()}

    def trial(case,arm):
        parts,n=cases[case]
        with tempfile.TemporaryDirectory(dir=folder) as d:
            result,records,owners=build(src,Path(d)/'slot',None,arm,parts,previous[case])
            assert records==rows and owners==use(n)
            assert result[3]==0 and result[4]==parts+1
            assert reference.setdefault(case,result[3:])==result[3:]
            return [arm,*result]

    layouts=list(cases)
    for case in layouts[::-1] if reverse else layouts:
        for arm in ('BA' if reverse else 'AB'):
            emit('check',case,trial(case,arm))
    # Same assignment, new counter user. Require a retry after adoption.
    changed=folder/'different'
    source(changed,31,'96')
    (folder/'partial').write_text(notation(use(31)))
    _,_,seedowners=build(changed,folder/'older',folder/'partial','A',3)
    assert seedowners==use(31)
    earlier=api['snapshots'](folder/'older')
    for arm in ('BA' if reverse else 'AB'):
        data,records,owners=build(src,folder/('retry'+arm),None,arm,3,folder/'older')
        assert records==rows and owners==use(32) and data[3]==1
        assert earlier==api['snapshots'](folder/'older')
        emit('retry',arm,data)
    if not label.startswith('run00'):
        for r in range(4):
            start=(r+int(reverse))%3
            for case in layouts[start:]+layouts[:start]:
                order='BAAB' if (r%2)^reverse else 'ABBA'
                for pair in (['AA','AB'] if r in (0,3) else ['AB','AA']):
                    emit('timed',case,r,pair,order,[trial(case,pair[idx=='B']) for idx in order])
    assert prior=={case:api['snapshots'](p) for case,p in previous.items()}
    assert set(api['prepared'])=={'previousthree','previousseven','previousbalanced','older'}
    emit('prepared',api['prepared'])
    output,ns=call(sys.executable,'-IBS','verify-split.py')
    assert output.strip().endswith('host-only relink and replay passed.')
    emit('suite',ns,output[-210:])
    emit('ok',label)


if __name__=='__main__':
    assert __debug__ and os.cpu_count()==4
    assert sha(Path('original.py').read_bytes())=='0528563f0716e08c50a1d523d4546faaf6c370b6f962bf015303e07e1fe3569d'
    assert sha(Path('warp-split.py').read_bytes())=='cf852c932207b2dd521f685b2a5e9f6604ae55da159ef47589e8bec159ecee79'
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
