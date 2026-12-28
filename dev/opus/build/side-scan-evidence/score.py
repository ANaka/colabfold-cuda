"""Pair times inside each four-call block and preserve both run orders."""
from pathlib import Path
import sys,json,math,statistics as st
def data(path):
    rows={}
    for line in Path(path).read_text().splitlines():
        if not line.startswith('['):continue
        item=json.loads(line)
        if item[0] == 'row':
            _,seq,workers,arm,order,triples=item
            assert (seq,workers,arm) not in rows and order==("ABBA" if seq%2==0 else "BAAB")
            assert len(triples)==4 and all(len(t)==3 and all(math.isfinite(x) and x>=0 for x in t) for t in triples)
            rows[seq,workers,arm]=order,triples
        elif item[0]=='fixture':print('Data',item[1:])
        elif item[0]=='done':n=item[-1]
    assert set(rows)=={(s,g,k) for s in range(n) for g in [1,4] for k in 'AB'}
    return rows

def main(path):
    rows=data(path)
    for g in (1,4):
        for k in 'AB':
            for idx,col in enumerate(['wall','python','children']):
                effects=[]
                for (s,h,m),(order,triples) in sorted(rows.items()):
                    if h!=g or m!=k: continue
                    a,b=[st.mean(triple[idx] for arm,triple in zip(order,triples) if x==arm) for x in 'AB']
                    effects.append((a,b,(1-b/a)*100,order))
                am,bm,dr,o=zip(*effects)
                print(f'{g} {k} {col:8}',f'{st.median(am):8.2f} {st.median(bm):8.2f}',
                      f'{st.median(dr):7.2f}',f'{st.median(dr[::2]):7.2f} {st.median(dr[1::2]):7.2f}',f'[{min(dr):.1f}..{max(dr):.1f}]')
if __name__=='__main__':main(sys.argv[1])
