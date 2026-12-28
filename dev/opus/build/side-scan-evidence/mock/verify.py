"""Replay the parser only. No external commands or CUDA objects."""
import io, time, statistics, json, sys, platform, random, hashlib
from pathlib import Path
from contextlib import nullcontext

ROOT=Path(__file__).resolve().parent
class Memory:
    PIPE=None
    def __truediv__(self, path):
        self.path=path
        return self
    def __str__(self):return self.path
    def open(self, mode):return io.BytesIO()
    def write_text(self, report):self.report=report
    def Popen(self,cmd,**kw):
        self.cmd=cmd
        return nullcontext(self)
    def wait(self):return self.rc

def ensure(condition,reason):
    if not condition:raise ValueError(reason)

def load(path):
    stub=Memory()
    pins={'names':lambda _:stub.owners,'owner_tag':lambda owners:'#owners '+str(len(owners))}
    namespace={'sp':stub,'ensure':ensure,'pins':pins}
    text=(ROOT/path).read_text()
    exec(compile(text,path,'exec'),namespace)
    def call(data,owners,rc=0,probe=False):
        stub.stdout=io.BytesIO(data)
        stub.owners,stub.rc,stub.report=owners,rc,None
        try:answer=sorted(namespace['scan'](stub,1,probe))
        except Exception as exc:answer=(type(exc).__name__,str(exc))
        return answer,stub.report,stub.cmd
    return call

f={'A':load('scan_original.txt'),'B':load('scan_candidate.txt')}
def check():
    h=b'Function : alpha\n'
    g=b'  Function : beta:\n'
    x=b'c[0x3]\n'
    y=b'c[0x4]\n'
    cases=[
        (b'',set()),(h,set()),(x+h,{'alpha'}),(h+x+g+y,{'alpha','beta'}),
        (h+x+g+y,{'alpha'}),(g+x+h+y,{'alpha','beta','omega'}),
        (h+x+b'Function : gamma\n'+y,{'alpha','beta'}),
        (h+x+g+y+h+g+x,{'alpha','beta'}),(b'Function : alpha c[0x3]',{'alpha'}),
        (b'Function : alpha: c[0x4]\r\n',{'alpha'}),(h+b'c[0x3',{'alpha'}),
        (h+b'c[0x4]',{'alpha'}),(h+b'c[0x40]',{'alpha'}),(h+b'CC[0x4]',{'alpha'}),
        (h+b'c[0x04]',{'alpha'}),(b'Function :\n',set()),(b'Function : \xff\n',set()),
        (b'prefix Function : gamma\n',set()),(h+b'\xff\x00'+x,{'alpha'}),
        (b'Function : '+b'x'*70000+b'\n'+b'_'*130000+y,{'x'*70000}),
    ]
    rng=random.Random(281228)
    atoms=[x,y,h,g,b' c[0x3\n',b'0x4]',b'\x00',b'\xff',b'Function : alpha:',b'\r',b'\n',b'[',b':',b'/*x*/']
    for _ in range(512):
        data=b''.join(rng.choices(atoms,k=rng.randint(1,35)))
        cases.append((data,rng.choice([set(),{'alpha'},{'beta'},{'alpha','beta'}])))
    count=0
    for sample,owners in cases:
        for probe in [False,True]:
            for rc in [0,1]:
                a,b=[fun(sample,owners,rc,probe) for fun in f.values()]
                assert a==b, (str(sample)[:80],a,b)
                count+=1
    assert f['B'](h+x+g+y,{'alpha','beta'})[:2]==(['alpha','beta'],'#functions 2\n#owners 2\nalpha\nbeta\n')
    return count

def synth(mode):
    names=[f'_Z5test_{i}' for i in range(192)]
    if mode=='headers':
        return b'Function : A\n'*98304, {'A'}
    words=[b"FADD R8, R9, R10 ;",b"MOV R9, c[0x0][0x28] ;",b"MOV R9, c[0x3][0x28] ;",b"MOV R9, c[0x4][0x28] ;",b"[: unused"]
    encoded=[]
    for w in words:
        suffix=b'/* 0x0123456789abcdef */\n'
        line=b'  /*0040*/  '+w
        pad=b'[:' if w==words[4] else b''
        encoded.append(line.ljust(122)+suffix+pad.ljust(122)+suffix)
    buf=io.BytesIO()
    for i,name in enumerate(names):
        buf.write(b'    Function : '+name.encode()+b'\n')
        for j in range(256):
            if mode=='sparse':token=2+(i//2)%2 if j==0 and i%2==0 else int(j%8==0)
            elif mode=='constant':token=1
            elif mode=='dense':token=2+(j%2)
            elif mode=='delimiters':token=4
            else:raise ValueError(mode)
            buf.write(encoded[token])
    return buf.getvalue(), set(names)

def summary(rows,field):
    sets={k:[r[field] for r in rows if r['variant']==k] for k in f}
    a,b=[statistics.median(v) for v in sets.values()]
    return {'before':a,'after':b,'reduction_pct':100*(1-b/a),
            'separated':max(sets['B'])<min(sets['A'])}
def bench(mode):
    data,owners=synth(mode)
    expected=f['A'](data,owners)
    assert isinstance(expected[0],list) and expected==f['B'](data,owners)
    rows=[]
    for variant in 'ABBABAAB':
        clock=time.perf_counter()
        cpu=time.process_time()
        result=f[variant](data,owners)
        used=time.process_time()-cpu
        wall=time.perf_counter()-clock
        assert result==expected
        rows.append(dict(variant=variant,cpu=used,wall=wall))
    return dict(mode=mode,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                report_sha256=hashlib.sha256(expected[1].encode()).hexdigest(),
                rows=rows,cpu=summary(rows,'cpu'),wall=summary(rows,'wall'))

if __name__=='__main__':
    assert __debug__
    print(json.dumps(dict(version=platform.python_version(),machine=platform.machine(),
        os=platform.system(),cases=check(),
        results=[bench(mode) for mode in ('sparse','constant','dense','delimiters','headers')]),indent=2))
