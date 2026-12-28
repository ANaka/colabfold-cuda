"""Full advisory command on three genuine compiler slots containing only generated integer code."""
from pathlib import Path
import json, os, re, resource, runpy, subprocess as sp, sys, tempfile, time
kit = runpy.run_path("slots.py")
emit, sha, call, snapshots = (kit[k] for k in ("emit", "sha", "call", "snapshots"))


def cpu():
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return int((u.ru_utime+u.ru_stime)*1e9)


def rss(pid):
    # Approximate peak sum of RSS, including all threads' children, once per process.
    work = [pid]
    seen = set()
    total = 0
    while work:
        key = work.pop()
        if key in seen:
            continue
        seen.add(key)
        p = Path(f'/proc/{key}')
        try:
            fields = (p/'statm').read_text().split()
            if fields:
                total += int(fields[1])
            for entry in (p/'task').iterdir():
                try:
                    work.extend((entry/'children').read_text().split())
                except (FileNotFoundError, ProcessLookupError):
                    pass
        except (FileNotFoundError, ProcessLookupError):
            pass
    return total*os.sysconf('SC_PAGE_SIZE')


def check(case, slot, mode, active, direct, plan, memory=False):
    command = [sys.executable, '-IBS', 'original.py' if plan == 'A' else 'warp-pins.py',
               slot, '--review-main', mode]
    if plan not in ('A','default'):
        command += ['--review-jobs', str(plan)]
    peak = 0
    c = cpu()
    start = time.monotonic_ns()
    with sp.Popen(command, stdout=sp.PIPE, stderr=sp.PIPE, stdin=sp.DEVNULL) as p:
        if memory:
            while p.poll() is None:
                assert time.monotonic_ns()-start < 75_000_000_000
                peak = max(peak, rss(str(p.pid)))
                time.sleep(.01)
        out, err = p.communicate(timeout=90)
    elapsed = time.monotonic_ns() - start
    cost = cpu() - c
    assert p.returncode == 0 and 'C7512' not in err.decode(), (command, err[-550:])
    label = None
    if plan in (2,3,4,5,6,7,8):
        label = ('Indexed review unavailable (small object). Retrying with cuobjdump.\n'
                 if case == 'small' else f'Indexed main review with {plan} readers.\n').encode()
        assert err.count(label)==1, (command,err[-550:])
        err = err.replace(label,b'')
    if mode == 'report':
        assert json.loads(out) == dict(active=len(active),direct=len(direct),unmatched=0,
                                      no_direct_marker=sorted(active-direct))
    else:
        assert out == kit['notation'](direct).encode()
    assert b'56 main pins without a direct marker' in err and b'Indexed' not in err
    return [plan, elapsed, cost, peak, sha(out), sha(err)]


def work(label,folder):
    flip = label.endswith('b')
    cases=list(kit['prepare'](folder))
    for case,slot,active,direct in cases[::-1] if flip else cases:
        before = snapshots(slot)
        emit('before',case,kit['fingerprint'](before))
        hashes = {}

        def trial(mode, plan, memory=False):
            row = check(case,slot,mode,active,direct,plan,memory)
            assert row[4:]==hashes.setdefault(mode,row[4:])
            return row

        for mode in ('report','hints'):
            for plan in ('A','default',1,2,3,4,5,6,7,8):
                emit('check',case,mode,trial(mode,plan))
        for plan in ([8,4] if flip else [4,8]):
            emit('rss',case,'report',trial('report',plan,True))
        for r in range(0 if case=='small' else 4):
            modes = ['report','hints']
            if (r//2) ^ flip:
                modes.reverse()
            for mode in modes:
                order = 'BAAB' if (r%2) ^ (mode=='hints') ^ flip else 'ABBA'
                variants = ['AB']
                if r in (0,3):
                    variants.insert(int((mode=='hints') ^ (r==3)), 'AA')
                for pair in variants:
                    rows = [trial(mode,8 if pair=='AB' and idx=='B' else 4) for idx in order]
                    emit('timed',case,r,mode,pair,order,rows)
        assert before == snapshots(slot)
        emit('after',case,kit['fingerprint'](snapshots(slot)))
    output,ns = call(sys.executable,'-IBS','verify-split.py')
    assert output.strip().endswith('host-only relink and replay passed.')
    emit('suite',ns,output[-200:])
    emit('ok',label)


if __name__=='__main__':
    assert __debug__ and os.cpu_count()==8
    emit('env',sys.version,os.cpu_count(),{p.name:sha(p.read_bytes()) for p in sorted(Path.cwd().glob('*.py'))})
    for tool in ('nvcc','cuobjdump','nvdisasm','readelf','ar','nm','g++'):
        emit('tool',tool,call(tool,'--version')[0].splitlines()[:4])
    with tempfile.TemporaryDirectory() as td:
        for lib in ('cublas','cublasLt'):
            p=Path(td)/('lib'+lib+'.a')
            sp.run(['ar','rcs',str(p)],check=True)
            assert p.stat().st_size==8 and not sp.check_output(['ar','t',str(p)])
        os.environ['LIBRARY_PATH']=td+':'+os.environ.get('LIBRARY_PATH','')
        work(Path('order.txt').read_text(),Path(td))
