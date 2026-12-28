"""Run the upstream generated compiler tests. No compiled target is executed."""
from pathlib import Path
import contextlib,hashlib,io,json,os,runpy,shutil,subprocess as sp,sys,tempfile,time
from unittest.mock import patch
def emit(*row):
    print(json.dumps(row),file=sys.__stdout__,flush=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest(p.read_bytes())
def run(*args):
    return sp.check_output(args,text=True,stdin=sp.DEVNULL,timeout=45)
emit('env',sys.version,os.cpu_count(),shutil.disk_usage('/tmp').free)
for cmd in ['g++','nvcc','cuobjdump','ar','objcopy','nm']:
    emit('tool',cmd,run(cmd,'--version').splitlines()[:4])
with tempfile.TemporaryDirectory() as td:
    root=Path(td)
    for lib in ('cublas','cublasLt'):
        dest=root/('lib'+lib+'.a')
        run('ar','rcs',str(dest))
        assert not run('ar','t',str(dest))
        emit('empty',lib,dest.stat().st_size)
    os.environ['LIBRARY_PATH']=str(root)+':'+os.environ.get('LIBRARY_PATH','')
    import ast,re
    suite=runpy.run_path('original.py')
    def get_func(script):
        tree=ast.parse(Path(script).read_text())
        body,=[node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=='instructions']
        ns=dict(sp=sp,tmp=root,tempfile=tempfile,Path=Path,re=re,listings={})
        exec(compile(ast.Module([body],type_ignores=[]),script,'exec'),ns)
        return ns['instructions']
    cached=get_func('candidate.py')
    assert Path('candidate.py').read_bytes()==Path('verify-split.py').read_bytes()
    direct=sp.check_output
    samples=[]
    cache={}
    def observe(args,*a,**kw):
        if args[:2]!=['cuobjdump','-sass'] or Path(args[2]).name!='cf-af3-sp':
            return direct(args,*a,**kw)
        file=Path(args[2])
        start=time.monotonic_ns()
        out=direct(args,*a,**kw)
        duration=time.monotonic_ns()-start
        parts=out.split('Function : ')[1:]
        expected={part.splitlines()[0].strip():tuple(re.findall(r'/\* 0x([0-9a-f]{16}) \*/',part)) for part in parts}
        assert len(expected)==len(parts) and len(expected) in (12,13)
        now=time.monotonic_ns()
        actual=cached(file.parent,len(expected))
        elapsed=time.monotonic_ns()-now
        assert actual==expected
        emit('equal',file.parent.name,len(actual),len(cached.__globals__['listings']),duration,elapsed,digest(json.dumps(expected,sort_keys=True).encode()))
        h=sha(file)
        if h not in cache:
            cache[h]=root/f'fixture{len(cache)}.elf'
            shutil.copyfile(file,cache[h])
            assert sha(cache[h])==h
        samples.append([file.parent.name,h,duration,len(out),out.count("Function :")])
        return out
    start=time.monotonic_ns()
    transcript=io.StringIO()
    with patch.object(sp,'check_output',observe):
        try:
            with contextlib.redirect_stdout(transcript):
                suite['test']()
        finally:
            emit('suite',time.monotonic_ns()-start,transcript.getvalue()[-1700:])
            emit('calls',samples)
    for h,f in cache.items():
        with tempfile.TemporaryDirectory() as temp:
            out=sp.check_output(['cuobjdump','-xelf','all',str(f)],cwd=temp,text=True,timeout=45)
            parts=sorted(Path(temp).iterdir())
            emit('pieces',h,f.stat().st_size,[[p.stat().st_size,sha(p)] for p in parts])
    emit('ok',len(samples),len(cache))
