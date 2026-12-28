"""Compile-only fixture. Execute only trusted compiler tools, no target binaries."""
import runpy
globals().update(runpy.run_path('shards.py'))
if not __debug__:raise RuntimeError('Keep assertions enabled')
name=Path('order.txt').read_text().strip()
rev=name.endswith('b')
for tool in ('g++','nvcc','nm','readelf','cuobjdump'):
    v=run(tool,'--version').splitlines()
    emit('tool',tool,v[0],v[-2] if tool in ('cuobjdump','nvcc') else '')
emit('env',os.cpu_count(),name,{tag:digest(tag) for tag in ('measure.py','shards.py','bench.py','audit.py')})
order='GM' if rev else 'MG'
builds={m:SourceBuild(m) for m in order}
labels=['original','pair','single','cold']
reference={}
for case in labels:
    for m in order:
        build=builds[m]
        result,stats,trace=build.compile(case)
        assert reference.setdefault(case,result)==result
        check=build.direct(result)
        emit('prepared',case,m,stats,trace,check)
emit('checked',len(reference))
if not name.startswith('run00'):
    tests=['pair','cold','single']
    for r in range(4):
        plan='BAAB' if (r%2)^rev else 'ABBA'
        offset=(r+rev)%3
        for case in tests[offset:]+tests[:offset]:
            for pair in (('MM','MG') if (r%4 in (0,3))^rev else ('MG','MM')):
                rows=[]
                for mark in plan:
                    layout=pair[int(mark=='B')]
                    _,metrics,trace=builds[layout].compile(case,reference[case])
                    rows.append(metrics)
                emit('timed',case,r,pair,plan,rows)
    emit('done',96)
