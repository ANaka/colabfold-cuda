"""Compile, link and statically check the arithmetic-only benchmark."""
import runpy
globals().update(runpy.run_path("audit.py"))
clock=time.perf_counter_ns
base=plan(False)
want=plan(True)
superset=base+[(pick,1)]
reverse=Path('order.txt').read_text().strip().endswith('b')

def snapshot(signatures):
    return sha(json.dumps(signatures,sort_keys=True).encode())

def warmup():
    for tool in ['g++','nvcc','nm','readelf','cuobjdump']:
        version=run(tool,'--version').splitlines()
        emit('version',tool,version[0],version[-2] if tool in ('nvcc','cuobjdump') else '')
    emit('inputs',n,pick,reverse,os.cpu_count(),{k:digest(k) for k in ['bench.py','audit.py','measure.py']})
    prepare()
    emit('sources',{str(k):digest(k) for k in sorted(Path('.').glob('*')) if k.suffix in ('.cu','.cpp')})
    start=clock()
    compile_cuda('base')
    cached=digest('base.o')
    emit('cache',clock()-start,Path('base.o').stat().st_size,cached)
    compile_host('base')
    link('base','base','base')
    original,stats=audit('base',base,base,'base')
    emit('base',stats,snapshot(original))
    begin=clock()
    baseline=read_images('base.elf',2,prime=True)
    assert baseline=={k:v[0] for k,v in original.items()}
    emit('prime',clock()-begin)
    compile_cuda('full')
    compile_host('full')
    link('full','full','full')
    final,stats=audit('full',want,want,'full')
    emit('full',stats,snapshot(final))
    assert audit('full',want,want,'full',cached=True)[0]==final
    assert {k for k in final.keys()&original.keys() if final[k]!=original[k]}==set()
    assert len(final.keys()&original.keys())==n-1
    assert original[kernel(pick,0)][0]!=final[kernel(pick,1)][0]
    compile_cuda('add')
    for order in (('base','add'),('add','base')):
        link('reuse','full',*order)
        extra,info=audit('reuse',want,superset,'full')
        assert extra==original|final and digest('base.o')==cached
        emit('reuse',order,info,snapshot(extra))
        assert audit('reuse',want,superset,'full',cached=True)[0]==extra
    link('stale','base','base','add')
    try:audit('stale',want,superset,'base')
    except AssertionError as ex:
        assert str(ex)=='wrong table',ex
        emit('caught','stale',str(ex))
    else: raise AssertionError('stale table accepted')
    for variant,api in [('setup','cudaFuncSetAttribute'),('launch','cudaLaunchKernel')]:
        src=driver(want).replace(api+'(entry,',api+'(entries[0](),')
        assert src!=driver(want)
        Path(variant+'.cpp').write_text(src)
        compile_host(variant)
        try:same_entry(Path(variant+'.tree').read_text())
        except AssertionError as ex:
            assert str(ex)=='entry mismatch', ex
            emit('caught',variant,str(ex))
        else: raise AssertionError('wrong entry accepted')
    return final,extra,cached

def once(arm,final,extra,cached):
    inc=arm=='B'
    order=(('add','base') if reverse else ('base','add')) if inc else ('full',)
    begin=clock()
    compile_cuda('add' if inc else 'full')
    device=clock()
    compile_host('full')
    host=clock()
    link('measured','full',*order)
    linked=clock()
    signatures,info=audit('measured',want,superset if inc else want,'full',cached=True)
    assert signatures==(extra if inc else final)
    if inc:assert digest('base.o')==cached
    end=clock()
    return [device-begin,host-device,linked-host,end-linked,end-begin,info[-1],snapshot(signatures)]

def main():
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    state=warmup()
    if Path('order.txt').read_text().startswith('run00'):
        emit('smoke')
        return
    for r in range(4):
        order='BAAB' if (r%2)^reverse else 'ABBA'
        for tag,keys,expect in [('full',want,state[0]),('reuse',superset,state[1])][::-1 if reverse else 1]:
            for pair in (('AA','AB') if (r%4 in (0,3))^reverse else ('AB','AA')):
                durations=[]
                for slot in order:
                    start=clock()
                    out,_=audit(tag,want,keys,'full',cached=(slot=='B' and pair=='AB'))
                    durations.append(clock()-start)
                    assert out==expect
                emit('validation',r,tag,pair,order,durations)
    for r in range(8):
        order='BAAB' if (r%2)^reverse else 'ABBA'
        for pair in (('AA','AB') if (r%4 in (0,3))^reverse else ('AB','AA')):
            data=[once(pair[int(tag=='B')],*state) for tag in order]
            emit('sample',r,pair,order,data)
    emit('verified',64)

main()
