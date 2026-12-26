"""Enumerate every tile for both consumer permutations and prove exact coverage."""
from collections import Counter

def inventory(swap):
    rows=[]
    for block in range(132):
        for i,t in enumerate(range(block,1024,132)):
            c,r=divmod(t,8)
            c^=64*swap
            nt=(r>>2)&1
            mt=(r&3)^(nt<<1)^(c&1)
            owner=((i>>2)&1) if mt==3 else -1
            rows.append((block,i,c,mt,nt,owner))
    assert len(rows)==1024
    assert Counter((c,mt,nt) for _,_,c,mt,nt,_ in rows)==Counter({(c,m,t):1 for c in range(128) for m in range(4) for t in range(2)})
    return rows

if __name__=='__main__':
    assert __debug__
    x,y=inventory(False),inventory(True)
    assert all(a[:2]==b[:2] and a[2]^b[2]==64 and a[3:]==b[3:] for a,b in zip(x,y,strict=True))
    for seq,expected in ((x,[132,132,132,116,0,0,0,0]),(y,[0,0,0,16,132,132,132,100])):
        low=[sum(i==j and c<64 for _,i,c,*_ in seq) for j in range(8)]
        assert low==expected
        print('low half per CTA pass',low)
