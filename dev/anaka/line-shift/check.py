"""Compare the synthetic cases with a pinned WARP parser and an independent IR reader."""
from pathlib import Path
import sys,re,runpy,json,hashlib
if not __debug__:raise SystemExit("enable assertions")
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H))
import audit, compare

def table(d,driver):
    from compile_cases import cases
    inputs=cases((H/'toy.cu').read_text())
    assert len(inputs)==32 and all((d/k/'unit.cu').read_text()==v for k,v in inputs.items())
    rows=[]
    parser=runpy.run_path(str(driver))
    for view in ('unit','slice'):
        for path in sorted(d.glob('*/'+view)):
            name=path.parent.name
            key='ref1' if name.startswith('ref') else 'line0' if name.startswith('line') else 'base'
            first=d/key/view
            def blob(k):return (path/k).read_bytes()
            def ref(k):return (first/k).read_bytes()
            changed=audit.compare(ref('kept.gpu'),blob('kept.gpu'))
            assert changed['sha256']==[parser['normalized_gpu_sha256'](p/'kept.gpu') for p in (first,path)]
            regs=parser['pins']['registered'](path/'kept.stub.c')
            assert regs==parser['pins']['registered'](first/'kept.stub.c') and len(regs)==1 and 'toy_write' in next(iter(regs))
            host,launch=[compare.compare(ref('host.o'),blob('host.o'),k) for k in ('host_stamp','toy_launch')]
            def words(raw):
                encoded=re.findall(rb'/\* 0x([0-9a-f]{16}) \*/',raw)
                assert encoded and len(encoded)%2==0
                return encoded
            sass=words(ref("sass.txt"))==words(blob("sass.txt"))
            assert sass==(ref('sass.txt')==blob('sass.txt'))
            pos=[j[0] for j in json.loads(blob('positions.json'))]
            baseline=[j[0] for j in json.loads(ref('positions.json'))]
            delta=[x-y for x,y in zip(pos,baseline)]
            rows.append([view,name,key,delta,changed['diagnosis'],changed['changed_lines'],len(changed['renames']),sass,host,launch,sorted(regs),changed['sha256'][1]])
    assert len(rows)==64
    return rows

if __name__=='__main__':
    # Supply a trusted local copy of the WARP compiler tools.
    location=Path(sys.argv[1]).resolve()
    driver=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else H.parents[1]/'opus/build/warp-split.py'
    rows=table(location,driver)
    print('view case relative_to cpp1_line_delta IR differing_lines renames same_SASS same_host_stamp same_toy_launch registered digest')
    for view,name,key,delta,kind,n,ren,s,h,l,regs,sha in rows:
        print(view,name,key,','.join(map(str,delta)),kind,n,ren,int(s),int(h),int(l),','.join(regs),sha)
