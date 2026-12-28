"""In-process text-only assignment. No compiler, process launcher, or application inputs."""
import ast,sys
from functools import lru_cache
import gc
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import re
import time
import tracemalloc
from types import SimpleNamespace
import weakref
import zlib


HERE=Path(__file__).resolve().parent
PINS={
    'render10':'4537f4add65f55d5c269b8d3da0082334ad7d29e701557eb02c5eb968ca6d3d2',
    'tip08':'3ae2d05920f975213f221030181afd583f845d31ca77d1542958845a3ec6668b',
}
# name, declaration count, type pairs, sides (plus main), extra nested arguments
CASES=[
    ('small',32,4,3,0),
    ('repeated',1024,16,3,0),
    ('unique',1024,1024,3,0),
    ('many',1024,16,25,0),
    ('wide',1024,16,100,0),
    ('thrash',1024,257,25,0),
    ('long',320,320,3,6),
    ('large',4096,16,25,0),
]


def source(name,pin):
    text=Path(sys.argv[1 if name=='tip08' else 2]).read_bytes()
    assert sha256(text).hexdigest()==pin
    fns=[x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef)
         and x.name in ('split_args','assign','template_rows')]
    assert len(fns)==(3 if name=='render10' else 2)
    return compile(ast.Module(body=fns,type_ignores=[]),'local-text','exec')


def ensure(ok,reason):
    if not ok:raise ValueError(reason)


def fixture(n,keys,extra):
    rows=[]
    descriptions=[]
    for i in range(n):
        parts=[f'bench::Bundle<bench::Vec<float, {i%keys:04d}>, bench::Shape<16, 8>>']
        parts += [f'bench::View<bench::Tuple<int, {j:04d}>, bench::Ratio<1, 8>> const*' for j in range(extra)]
        parts.extend(['unsigned long','void (*)(int, int)'])
        ty=', '.join(parts)
        rows.append(('const '+ty,None,f'_Zmock{i:06d}'))
        descriptions.append(f'void toy::sum<{i:06d}>({ty})')
    desc=SimpleNamespace(stdout='\n'.join(descriptions)+'\n')
    stdin=''.join(row[2]+'\n' for row in rows)
    def fake(cmd,**kw):
        assert kw['input']==stdin
        return desc
    env=dict(sp=SimpleNamespace(run=fake),pins={'entries':lambda _: (rows,[])})
    return env,{v[2] for v in rows[::8]},len(ty)


class Raw(io.RawIOBase):
    """Digest the actual encoded bytes without retaining the previous part."""
    def __init__(self,out):self.out=out
    def writable(self):return True
    def write(self,chunk):
        out=self.out
        out.h.update(chunk)
        out.byte_count+=len(chunk)
        out.live_write=max(out.live_write,tracemalloc.get_traced_memory()[0])
        return len(chunk)


class Outputs:
    def __init__(self):
        self.h=sha256()
        self.files=0
        self.byte_count=0
        self.ref=None
        self.lru=None
        self.live_write=0

    def cache(self,*,maxsize):
        assert maxsize==256
        def wrapped(fn):
            wrapper=lru_cache(maxsize=maxsize)(fn)
            self.ref=weakref.ref(wrapper)
            return wrapper
        return wrapped

    def __truediv__(self,name):
        if self.files==0:
            self.live=tracemalloc.get_traced_memory()[0]
            if self.ref is not None and self.ref() is not None:
                info=self.ref().cache_info()
                self.lru=[info.hits,info.misses,info.currsize]
        self.h.update(name.encode()+b'\0')
        return self

    def write_text(self,text):
        self.files+=1
        self.h.update(len(text).to_bytes(8,'big'))
        with io.TextIOWrapper(io.BufferedWriter(Raw(self)),encoding='utf-8',newline='\n') as f:
            return f.write(text)


def run(code,fake,keep,sides):
    sink=Outputs()
    env=dict(fake,print=lambda *a,**k:None,ensure=ensure,re=re,zlib=zlib,lru_cache=sink.cache)
    exec(code,env)
    gc.collect()
    tracemalloc.start()
    try:
        env['assign'](None,sink,sides,keep)
        after,peak=tracemalloc.get_traced_memory()
        if sink.ref is not None:assert sink.ref() is None
        gc.collect()
        collected=tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert sink.files==2*(sides+1)
    assert peak>=max(sink.live,sink.live_write,after)
    return dict(live=sink.live,live_write=sink.live_write,peak=peak,after=after,
                collected=collected,lru=sink.lru,outputs=[sink.files,sink.byte_count,sink.h.hexdigest()])


def main():
    if not __debug__:raise SystemExit('Keep assertions enabled')
    codes={k:source(k,p) for k,p in PINS.items()}
    print(json.dumps(['env',platform.python_implementation(),platform.python_version(),PINS]))
    # Warm the regexes, text streams and Python function machinery before sampling.
    sample,keep,_=fixture(16,2,0)
    for code in codes.values():run(code,sample,keep,2)
    for case,n,k,sides,extra in CASES:
        fake,keep,width=fixture(n,k,extra)
        measurements={}
        for arm,code in codes.items():
            row=run(code,fake,keep,sides)
            measurements[arm]=row
            if arm=='render10':assert row['lru'] is None
            time.sleep(.025)
        assert len(set(tuple(v['outputs']) for v in measurements.values()))==1
        print(json.dumps(['case',case,n,k,sides,width,measurements]),flush=True)
    print(json.dumps(['complete']))


if __name__=='__main__':main()
