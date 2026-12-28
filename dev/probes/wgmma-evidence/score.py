"""Replay full-process tensor-core rates from the original chronological records."""
import json
from pathlib import Path
from math import isfinite
from statistics import median

NAMES=['wall ms','f16 x1','f16 x2','f16 x4','e4m3 x1','e4m3 x2','e4m3 x4','walk x1','walk x2']
TARGETS={1,4,7}

def read(path):
    rows=[]
    for line in Path(path).read_text().splitlines():
        if line.startswith('times '):
            rows.append(json.loads(line[6:]))
    assert len(rows)==24
    for i,(r,comp,order,vals) in enumerate(rows):
        assert r==i//2 and comp==(i%2^(i//4)%2) and order==('ABBA','BAAB')[r%2]
        assert len(vals)==4
        assert all(len(row)==9 and all(type(x) in (int,float) and isfinite(x) and x>0 for x in row) for row in vals)
    return rows

def paired(order,vals,k):
    # Rates have the same numerator within each row. Recover a time
    # proportional to elapsed, up to one-decimal printing precision.
    def elapsed(arm):
        return sum(row[k] if k==0 else 1/row[k] for tag,row in zip(order,vals) if tag==arm)
    return 100*(elapsed('A')/elapsed('B')-1) if k else 100*(1-elapsed('B')/elapsed('A'))

def report(rows):
    print('Values in T MAC/s, medians of 24 launches per arm. Wall values in ms.')
    print('Positive percentages = increased rate, or decreased elapsed for wall only.')
    print('                A        B |     A/A by order |      A/B by order | median    min    max | decision')
    for k,label in enumerate(NAMES):
        data=[(comp,order,paired(order,vals,k)) for _,comp,order,vals in rows]
        controls,treatment=([median(x for c,o,x in data if c==arm and o==tag)
                             for tag in ['ABBA','BAAB']] for arm in [0,1])
        gains=[x for comp,o,x in data if comp]
        med=[median(row[k]*(1000 if not k else 1) for _,c,o,v in rows if c for tag,row in zip(o,v) if tag==arm)
             for arm in 'AB']
        noise=max(map(abs,controls))
        if k==0:
            status='ancillary'
        elif k in TARGETS:
            status='pass' if min(treatment)>max(1,noise) else 'miss'
        else:
            status='slower' if max(treatment)<=-1 and max(treatment)<-noise else 'control'
        print(f'{label:<9} {med[0]:7.2f} {med[1]:8.2f} | {controls[0]:+7.2f} {controls[1]:+7.2f} | '
              f'{treatment[0]:+8.2f} {treatment[1]:+8.2f} | {median(gains):+6.2f} '
              f'{min(gains):+6.2f} {max(gains):+6.2f} | {status}')

if __name__=='__main__':
    import sys
    report(read(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('timings.txt')))
