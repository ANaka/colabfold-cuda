"""Standalone synthetic throughput probe. Compile before scheduling the GPU checks."""
from pathlib import Path
import argparse, hashlib, json, math, os, re, subprocess, tempfile, time

HERE=Path(__file__).resolve().parent
SOURCES={'A':(HERE/'control.cu').read_text(),
         'B':(HERE.parent/'sol.cu').read_text(),
         'check':(HERE/'checked.cu').read_text()}

def run(*cmd):
    p=subprocess.run(cmd,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=85)
    if p.stderr: print(p.stderr[:48000])
    if p.returncode: print(p.stdout[-1800:])
    p.check_returncode()
    return p.stdout

def audit(arm, dump):
    hashes={}
    for name,body in re.findall(r'Function : (\w+)\s*(.*?)(?=\s*Function :|\Z)',dump,re.S):
        if not re.search('tensor(?:Walk)?KILi',name): continue
        dims=tuple(map(int,re.findall(r'Li(\d+)E',name)))
        mode,wgs=(2,*dims) if 'Walk' in name else dims
        lines=[re.sub(r'\s+',' ',x.split('/* 0x')[0]).strip() for x in body.splitlines()
               if re.search(r'/\*[0-9a-f]+\*/',x)]
        image='\n'.join(lines)
        h=hashlib.sha256(image.encode()).hexdigest()
        op='HGMMA.64x128x16' if mode==0 else 'QGMMA.64x128x32'
        bars=[x.split('gsb0,')[-1].strip() for x in lines if 'WARPGROUP.DEPBAR.LE' in x]
        n=image.count(op)
        print('image',arm,mode,wgs,name,h,n,len(bars))
        print('body',arm,mode,wgs)
        print(image)
        assert n and n%16==0 and image.count('GMMA.')==n
        assert 'FENCE.VIEW.ASYNC.S' in image and 'WARPGROUP.ARRIVE' in image
        assert not re.search(r'\b(?:STL|LDL)\b',image)
        changed=arm=='B' and wgs==1
        expect=[int(changed)]*(n//16)+([0] if changed else [])
        assert [int(x.split(';')[0],0) for x in bars]==expect,(name,bars)
        assert image.rindex('WARPGROUP.DEPBAR.LE') < image.rindex('STG.')
        assert (mode,wgs) not in hashes
        hashes[mode,wgs]=h
    assert set(hashes)=={(0,1),(0,2),(0,4),(1,1),(1,2),(1,4),(2,1),(2,2)}
    return hashes

def run_once(arm):
    t=time.perf_counter()
    raw=run('./'+arm)
    seconds=time.perf_counter()-t
    assert '132 SMs' in raw and 'H100' in raw
    rates=list(map(float,re.findall(r'(\d+\.\d+) T MAC/s\s+\(',raw)))
    assert len(rates)==8 and all(math.isfinite(x) and x>0 for x in rates),raw
    return [seconds,*rates]

def schedule():
    for r in range(12):
        order='ABBA' if r%2==0 else 'BAAB'
        first=r//2%2
        for comp in (first,1-first):
            yield r,comp,order

def main(target):
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    assert target in ('cpu','h100')
    print(run('nvcc','--version'))
    digests={}
    for name,source in SOURCES.items():
        src=name+'.cu'
        Path(src).write_text(source)
        print('source',name,hashlib.sha256(source.encode()).hexdigest())
        print(run('nvcc','-O2','-std=c++17','-gencode=arch=compute_90a,code=sm_90a','-Xptxas=-v',
                  src,'-o',name,'-L/usr/local/cuda/lib64/stubs','-L/usr/local/cuda/targets/x86_64-linux/lib/stubs','-lcuda'))
        dump=run('cuobjdump','-sass',name)
        if name=='check':
            print('check assembly')
            print(dump)
        else:
            digests[name]=audit(name,dump)
    for k,v in sorted(digests['A'].items()):
        same=digests['B'][k]==v
        print('unchanged',k,same)
        assert same==(k[1]!=1)
    if target=='h100':
        def state():
            print(run('nvidia-smi','--query-gpu=name,compute_cap,power.limit,driver_version,clocks.current.sm,temperature.gpu','--format=csv'))
        state()
        verified=run('./check')
        print(verified)
        assert verified.count('checked,')==8
        assert sum(map(int,re.findall(r'^checked,\d+,\d+,(\d+)',verified,re.M)))==45121536
        for r,comp,order in schedule():
            vals=[run_once(s if comp else 'A') for s in order]
            print('times',json.dumps([r,comp,order,vals]),flush=True)
        state()
    print('verified',target)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-on-h100',action='store_true',help='time all 96 launches on a local H100 SXM')
    args=parser.parse_args()
    old=Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            main('h100' if args.run_on_h100 else 'cpu')
        finally:
            os.chdir(old)
