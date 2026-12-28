"""Check that the captured windows of temporary names cover every difference."""
from pathlib import Path
import ast,collections,json,sys,hashlib,re
def study(f):
    rows=list(map(json.loads,f.read_text().splitlines()))
    assert rows[0][0]=='env' and rows[-1]==['ok',f.parent.name]
    env=rows[0][-1]
    assert env['original.py']=='0528563f0716e08c50a1d523d4546faaf6c370b6f962bf015303e07e1fe3569d'
    for name in ('measure.py','slots.py'):
        assert env[name]==hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    refs={}
    total=collections.Counter()
    seen=set()
    for tag,k,*d in rows[6:-1]:
        if tag=='base':
            i,src,r=d
            assert refs.setdefault(k,[src,*r[:6],r[-1]])==[src,*r[:6],r[-1]]
            continue
        assert tag=='compare'
        rep,i,(nx,ny,equal,diff,sections,examples)=d
        assert nx==ny and not equal and sections==['.strtab'] and len(examples)==1
        offset,names,a,b=examples[0]
        assert names==sections
        x,y=map(ast.literal_eval,(a,b))
        marker=rb'tmpxft_[0-9a-f]{8}_'
        assert re.search(marker,x) and re.search(marker,y)
        assert re.sub(marker,b'',x)==re.sub(marker,b'',y)
        assert diff==sum(l!=r for l,r in zip(x,y)) and diff>0
        total[diff]+=1
        assert (k,rep,i) not in seen
        seen.add((k,rep,i))
    assert seen=={(k,rep,i) for k in ('mid','wide','small') for rep in (1,2) for i in (1,2,3)}
    print(len(seen),'pairs differ only in the temporary name in .strtab. Histogram of differing bytes',dict(sorted(total.items())))
if __name__=='__main__':
    if not __debug__:raise ValueError('enable checks')
    study(Path(sys.argv[1]))
