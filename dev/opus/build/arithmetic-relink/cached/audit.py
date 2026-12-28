"""Static checks for the specific generated C++ fixture and its AArch64 build."""
import runpy
globals().update(runpy.run_path("bench.py"))

def one(pattern, data):
    results=re.findall(pattern,data,re.M)
    assert len(results)==1, ('unexpected SSA layout',pattern,results[:4])
    return results[0]

def same_entry(text):
    # The GCC 13 optimized tree must have one indexed load, one getter call
    # and use the same SSA name as the first argument of both APIs.
    slot=one(r'^\s*(_\d+) = entries\[index_\d+\(D\)\];$',text)
    entry=one(r'^\s*(_\d+) = '+slot+r' \(\);$',text)
    setup=one(r' = cudaFuncSetAttribute \((_\d+), \d+, 1024\);$',text)
    launch=one(r' = cudaLaunchKernel \((_\d+), .*?, &args, 1024, 0B\);$',text)
    assert entry==setup==launch, 'entry mismatch'
    return (slot,entry)

def audit(tag, active, inventory, host, cached=False):
    import bisect
    image=tag+'.elf'
    pair=same_entry(Path(host+'.tree').read_text())
    nm=run('nm','-nS','--defined-only',image)
    funcs=[]
    for line in nm.splitlines():
        f=line.split()
        if len(f)==4 and f[2] in ('T','t','W','w') and int(f[1],16):
            funcs.append((int(f[0],16),int(f[1],16),f[3]))
    starts=[a for a,l,k in funcs]
    assert starts==sorted(starts)
    keys={kernel(*k) for k in inventory}
    get={getter(*k):kernel(*k) for k in inventory}
    names=[f[2] for f in funcs]
    assert {k for k in names if k.startswith('access_')}==set(get)
    assert {k for k in names if k.startswith('_Z7add_oneI')}==keys
    assert all(names.count(k)==1 for k in set(get)|keys|{'enqueue'})
    begin,width=map(lambda x:int(x,16),one(r'^([0-9a-f]+) ([0-9a-f]+) D entries$',nm))
    assert width==8*len(active)
    loc={}
    edges={k:[] for k in get}
    register={}
    target={}
    seen=[]
    known=keys|{'__cudaRegisterFunction','cudaFuncSetAttribute','cudaLaunchKernel'}
    for line in run('readelf','-rW',image).splitlines():
        f=line.split()
        if len(f)<5 or not f[2].startswith('R_AARCH64_'):continue
        addr=int(f[0],16)
        callee=f[4]
        if callee in get:
            assert f[2]=='R_AARCH64_ABS64' and f[-2:]==['+','0'] and addr not in loc
            loc[addr]=callee
        if callee not in known:continue
        pos=bisect.bisect_right(starts,addr)-1
        assert pos>=0
        a,l,caller=funcs[pos]
        assert a<=addr<a+l, (line,caller)
        if caller in get:
            edges[caller].append((f[2],callee))
        if caller=='enqueue':
            seen.append(callee)
        if callee=='__cudaRegisterFunction':
            register[caller]=register.get(caller,0)+1
        if callee in keys:
            target.setdefault(caller,set()).add(callee)
    assert loc=={begin+8*i:getter(*k) for i,k in enumerate(active)},'wrong table'
    assert seen==['cudaFuncSetAttribute','cudaLaunchKernel'],seen
    assert all(edges[k]==[('R_AARCH64_ADR_PREL_PG_HI21',v),('R_AARCH64_ADD_ABS_LO12_NC',v)] for k,v in get.items()),'wrong getter'
    assert sum(register.values())==len(keys), (len(keys),register)
    assert set().union(*(target.get(c,set()) for c in register))==keys,'registration coverage'

    resources=run('cuobjdump','-res-usage',image)
    report=re.findall(r'Function ([^:\s]+):\s+([^\n]+)',resources)
    assert len(report)==len(keys) and set(dict(report))==keys
    raw=disassemble(image) if not cached else read_images(image,2 if len(inventory)==n else 3)
    resources=dict(report)
    signatures={key:(digest,resources[key]) for key,digest in raw.items()}
    assert set(signatures)==keys
    return signatures, (len(loc),len(get),sum(register.values()),len(report),pair,Path(image).stat().st_size)



def disassemble(image):
    sass=run('cuobjdump','-sass',image)
    kernels=re.findall(r'Function : (\w+)\s*(.*?)(?=\s*Function :|\Z)',sass,re.S)
    signatures={}
    for key,body in kernels:
        words=re.findall(r'/\* 0x([0-9a-fA-F]{16}) \*/',body)
        assert words and not len(words)%2 and key not in signatures
        signatures[key]=sha(''.join(words).encode())
    return signatures

# This cache contains only the exact images of the verified pre-edit fixture.
# It lives inside one process using one immutable toolchain.
original_maps={}

def read_images(image,expected,prime=False):
    import tempfile
    result={}
    hits=0
    with tempfile.TemporaryDirectory() as d:
        p=Path(image).resolve()
        subprocess.run(['cuobjdump','-xelf','all',str(p)],cwd=d,check=True,
                       stdout=subprocess.DEVNULL,stdin=subprocess.DEVNULL,timeout=30)
        parts=sorted(Path(d).iterdir())
        assert len(parts)==expected and all(x.suffix=='.cubin' for x in parts)
        for part in parts:
            data=part.read_bytes()
            assert data
            if data in original_maps:
                assert not prime
                words=original_maps[data]
                hits+=1
            else:
                words=disassemble(str(part))
                if prime:
                    original_maps[data]=words
                    emit('retained',len(data),sha(data),len(words))
            assert result.keys().isdisjoint(words)
            result.update(words)
        if not prime:assert hits==expected-1
    return result
