"""Only trusted compiler tools run. No compiled program is executed."""
import runpy
globals().update(runpy.run_path('shards.py'))
if not __debug__:raise RuntimeError('Keep assertions enabled')
name=Path('order.txt').read_text().strip()
rev=name.endswith('b')
for tool in ('g++','nvcc','nm','readelf','cuobjdump'):
    v=run(tool,'--version').splitlines()
    emit('tool',tool,v[0],v[-2] if tool in ('cuobjdump','nvcc') else '')
assert os.cpu_count()==len(os.sched_getaffinity(0))==4
quota=Path('/sys/fs/cgroup/cpu.max')
emit('env',4,name,{tag:digest(tag) for tag in ('measure.py','shards.py','bench.py','audit.py')},
     quota.read_text().strip() if quota.exists() else 'no cpu.max')
order='QGM' if rev else 'MGQ'
builds={m:SourceBuild(m) for m in order}
reference={}
for case in ('original','pair','single','cold'):
    for m in order:
        build=builds[m]
        result,stats,trace=build.compile(case)
        assert reference.setdefault(case,result)==result
        check=build.direct(result)
        emit('prepared',case,m,stats,trace,check)
emit('checked',len(reference))
def trial(layout,case):
    _,metrics,_=builds[layout].compile(case,reference[case])
    return metrics
def controls(index):
    plan='BAAB' if index^rev else 'ABBA'
    for case in ('pair','single','cold'):
        emit('noise',index,case,plan,[trial('M',case) for _ in plan])
if not name.startswith('run00'):
    controls(0)
    schedule=['MGQ','GQM','QMG','QGM','MQG','GMQ']
    cases_order=['pair','single','cold']
    tasks=[]
    for index,plan in enumerate(schedule):
        offset=index%3
        for case in cases_order[offset:]+cases_order[:offset]:
            tasks.append((index,case,plan))
    if rev:tasks=[(index,case,plan[::-1]) for index,case,plan in reversed(tasks)]
    for index,case,plan in tasks:
        emit('timed',index,case,plan,[trial(layout,case) for layout in plan])
    controls(1)
    emit('done',78)
