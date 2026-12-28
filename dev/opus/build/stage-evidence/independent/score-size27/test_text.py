"""Smoke checks for study histories and strict elapsed thresholds, in memory only."""
from copy import deepcopy
from pathlib import Path
import argparse
import json
import runpy

HERE=Path(__file__).resolve().parent
r=runpy.run_path(str(HERE/'replay.py'))


def mutations(study,root):
    pins={**r['COMMON'],**r['SPECS'][study]}
    def reject(label,rows):
        try:
            r['validate'](study,label,rows,pins)
        except ValueError:
            return
        raise RuntimeError((study,label,'accepted invalid history'))

    n=0
    for label in (r['PILOT'],*r['ROUNDS']):
        rows=[json.loads(line) for line in (root/study/label/'results.jsonl').read_bytes().splitlines()]
        r['validate'](study,label,rows,pins)
        checks=[(0,[3],2),(0,[4,'B.py'],'0'*64),(1,[2],12),(1,[3],20),(1,[4],'c'*64),
                (1,[5,'changed'],[]),(1,[6],'d'*64),(2,[2,3],123),(-2,[2],'f'*64)]
        checks.extend((j,[2],[['A','a'*64],['B','a'*64]]) for j in range(16,20))
        if label==r['PILOT']:
            checks.extend([(20,[2,3],0),(21,[2,3],None)])
        else:
            checks.extend([(20,[1],2),(20,[2],'changed'),(20,[3],'XX'),(20,[4],'BABA'),
                           (20,[5,1,0],'X'),(20,[5,2,1],0),(20,[5,1,2],False),
                           (20,[5,3,3],5),(20,[5,2,4],'1'*64),(20,[5,1,5],'2'*64)])
        for idx,path,value in checks:
            bad=deepcopy(rows)
            obj=bad[idx]
            for key in path[:-1]:
                obj=obj[key]
            obj[path[-1]]=value
            reject(label,bad)
        reject(label,rows[:-1])
        reject(label,rows+rows[-1:])
        reject(label,rows[:20]+rows[21:22]+rows[20:21]+rows[22:])
        n+=len(checks)+3
    return n


def thresholds():
    # The implementation compares the exact fractional medians before rounding.
    tests=[
        ('mixed',[5]*8,2,False), ('wide',[7]*8,7,False), ('mixed',[6]*8,5,True),
        ('mixed',[-1]+[14]*7,1,True), ('mixed',[-1,-1]+[14]*6,1,False),
        ('above',[-1]*8,8,True), ('above',[-2]*7+[0],8,False),
        ('large',[-2]*6+[0,0],8,True), ('medium',[-3]*6+[0,0],8,True),
        ('largest',[-4]*5+[1]*3,8,False), ('page',[-6]*8,2,False)]
    for case,effects,noise,expect in tests:
        data=[]
        for i,value in enumerate(effects):
            for block,percent in [('AB',value),('AA',-noise)]:
                data.append(dict(case=case,order=r['ORDERS'][i%2],block=block,
                                 guest=list(r['ROUNDS'])[i//4],wall={'pct':percent}))
        result=r['summarize'](data,case,'wall')
        if result['passed']!=expect:
            raise RuntimeError((case,effects,noise))
        if case=='page' and len(result['failures'])!=3:
            raise RuntimeError('expected all three control vetoes')
    return len(tests)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=HERE.parents[1])
    args=ap.parse_args()
    n=sum(mutations(study,args.root) for study in r['SPECS'])
    print('Passed',n,'altered-history checks and',thresholds(),'gate checks')
