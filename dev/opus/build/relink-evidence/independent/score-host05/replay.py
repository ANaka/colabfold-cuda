"""Offline independent audit of the generated host-only work. Never run the producer."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from statistics import median
from binascii import crc32
from functools import lru_cache
import json,re,sys
HERE=Path(__file__).resolve().parent
D=HERE.parents[1]/'host05'
PLAN='94b4de5d4cbaaecdce3dfa4852dc8c21e14fbf8cfb31b4311fbd06059a5228c3'
PILOT='97e04c6f8c1ef4f17b5ea378c99778b09be402de5b7fa6881a0e06af80e70572'
MANIFEST='3d57c8719886829c330639fe2dbeda35cdc627b8d12f64075c68eb9b7cb800ed'
A='0528563f0716e08c50a1d523d4546faaf6c370b6f962bf015303e07e1fe3569d'
B='cb5e4b9c265b57eb68e5f94061be8af2c2cf3059561e4afbd926909278e26b0a'
CASES={'mid':(128,96,40192),'wide':(512,32,62464),'small':(32,8,1600)}
GUESTS=('run01a','run01b')
hashbytes=lambda b:sha256(b).hexdigest()
sha=lambda s:hashbytes(s.encode())
fp=lambda v:sha(json.dumps(v,sort_keys=True))
valid=lambda v:type(v)==str and bool(re.fullmatch('[0-9a-f]{64}',v))
positive=lambda x:type(x)==int and x>0

@lru_cache(None)
def expected(case):
    n,steps,count=CASES[case]
    header=(D/'slots.py').read_text().split('    code="""')[1].split('"""')[0]
    cpp=header.replace('READERS',str(n//4)).replace('STEPS',str(steps))
    cpp+=''.join('  demo<%d><<<1,32>>>(a);\n'%i for i in range(n))+'}\nint main(){return 0;}\n'
    edited=cpp+'extern "C" int after_host_edit() {return 91;}\n'
    rows=[]
    for i in range(n):
        symbol='_Z4demoILi%dEEv5Param'%i
        decl='extern template __global__ void demo<%d>(const __grid_constant__ Param);\n'%i
        part=0 if i<n//4 else 1+crc32(symbol.encode())%3
        rows.append((decl,symbol,part))
    inventory=[];reports=[];assignment=[]
    for k in range(4):
        names=[s for d,s,p in sorted(rows) if p==k]
        inventory.append(sorted(names))
        assignment.extend([sha(''.join(d for d,s,p in sorted(rows) if p!=k)),sha('\n'.join(names)+'\n')])
        if k:reports.append(['#functions %d'%len(names),'#owners-sha256 '+sha('\n'.join(sorted(names)))])
    return dict(original=sha(cpp),edited=sha(edited),counts=list(map(len,inventory)),instructions=count,
                owners=fp(inventory),reports=fp(reports),assignments=fp(assignment))

def files(label):
    original=(D/'run00a/manifest.txt').read_bytes()
    assert hashbytes(original)==MANIFEST
    rows={k:v for v,k in (r.split('  ') for r in original.decode().splitlines())}
    assert rows['original.py']==A and rows['warp-split.py']==B
    assert hashbytes((D/'PLAN.md').read_bytes())==PLAN
    for k in ('measure.py','slots.py'):
        assert hashbytes((D/k).read_bytes())==rows[k]
    rows['order.txt']=sha(label)
    return rows

def schedule(label):
    # BAAB and ABBA swap between guests. Quartet pair order stays fixed in each round.
    cases=['mid','wide','small']
    placements=['012','120','201','012'] if label=='run01a' else ['120','201','012','120']
    orders=['ABBA','BAAB']*2 if label=='run01a' else ['BAAB','ABBA']*2
    for rnd,(permutation,order) in enumerate(zip(placements,orders)):
        for index in permutation:
            for pair in [('AA','AB'),('AB','AA'),('AB','AA'),('AA','AB')][rnd]:
                yield cases[int(index)],rnd,pair,order

def verify(raw,label):
    assert label in ('run00a',*GUESTS)
    pilot=label=='run00a'
    assert len(raw)==(24 if pilot else 48) and raw[-1]==['ok',label]
    assert raw[0][0]=='env' and raw[0][2]==4 and len(raw[0])==4
    assert raw[0][3]=={k:v for k,v in files(label).items() if k.endswith('.py')}
    assert [r[:2] for r in raw[1:6]]==[['tool',k] for k in ('nvcc','cuobjdump','ar','nm','g++')]
    assert all(len(r)==3 and len(r[2])==4 for r in raw[1:6])
    out=dict(label=label,environment=raw[:6],baselines={},snapshots={},rejections=[],blocks=[])
    it=iter(raw[6:-2])
    for case,(n,steps,nwords) in CASES.items():
        row=next(it);spec=expected(case)
        assert len(row)==9 and row[:4]==['base',case,n,steps] and all(map(positive,row[4:6]))
        assert row[6:8]==[spec['original'],spec['edited']]
        counts,words,code,owners,reports,assign,objects,stamps=row[8]
        assert counts==spec['counts'] and sum(counts)==n and words==nwords
        assert [owners,reports,assign]==[spec['owners'],spec['reports'],spec['assignments']]
        assert len(objects)==len(set(objects))==3 and len(stamps)==len(set(stamps))==4
        assert all(map(valid,[code,*objects,*stamps]))
        out['baselines'][case]=dict(parent_ns=row[4],replay_ns=row[5],raw=row[8],signature=fp(row[8]))
        if case=='mid':
            for stage,detail in [('Device','Device IR'),('Part 0','Part 0 PTX')]:
                for arm in 'AB':
                    negative=next(it)
                    assert negative==['reject',stage,arm,'Split stopped. '+detail]
                    out['rejections'].append(negative)
    def check(case,arm,observation):
        letter,wall,cpu,replay,digest=observation
        assert letter==arm and all(map(positive,(wall,cpu,replay)))
        assert digest==out['baselines'][case]['signature']
    reverse=label.endswith('b')
    for k in list(CASES)[::(-1 if reverse else 1)]:
        for arm in ('BA' if reverse else 'AB'):
            tag,case,obs=next(it)
            assert (tag,case)==('check',k)
            check(case,arm,obs)
    if not pilot:
        for k,rnd,pair,order in schedule(label):
            row=next(it)
            assert len(row)==6 and row[:5]==['timed',k,rnd,pair,order] and len(row[-1])==4
            for obs,arm in zip(row[-1],order if pair=='AB' else 'AAAA'):check(k,arm,obs)
            b=dict(guest=label,case=k,rnd=rnd,pair=pair,order=order)
            for idx,metric in enumerate(('wall','cpu','replay'),1):
                a,z=[F(sum(v[idx] for v,tag in zip(row[-1],order) if tag==letter),2) for letter in 'AB']
                b[metric]=dict(A_ns=a,B_ns=z,delta_ns=a-z,pct=100*(1-z/a))
            out['blocks'].append(b)
    for k in CASES:
        tag,case,baseline,staged=next(it)
        assert (tag,case)==('unchanged',k) and valid(baseline) and valid(staged)
        out['snapshots'][case]=[baseline,staged]
    assert len(set(sum(out['snapshots'].values(),[])))==6
    assert next(it,None) is None
    tag,t,terminal=raw[-2]
    assert tag=='suite' and positive(t) and len(terminal)==210
    assert re.fullmatch(r'[a-f0-9]+", "sources": 9\}\nSplit, worker limits, seeded build, overlap, assignment change, global change, invalid source, auxiliary failure, host-input check, host-only relink and replay passed\.\n',terminal)
    out['suite_ns']=t
    return out

def read(label):
    p=D/label
    data=(p/'results.jsonl').read_bytes()
    if label=='run00a':assert hashbytes(data)==PILOT
    manifest=(p/'manifest.txt').read_bytes()
    assert manifest==''.join('%s  %s\n'%(v,k) for k,v in sorted(files(label).items())).encode()
    assert not (p/'errors.log').read_bytes()
    def obj(pairs):
        result=dict(pairs)
        assert len(pairs)==len(result)
        return result
    result=verify([json.loads(line,object_pairs_hook=obj) for line in data.splitlines()],label)
    return dict(log_sha=hashbytes(data),manifest_sha=hashbytes(manifest),**result)

def aggregate(pilot,a,b):
    assert [q['label'] for q in (pilot,a,b)]==['run00a',*GUESTS]
    assert pilot['environment']==a['environment']==b['environment']
    records=a['blocks']+b['blocks']
    assert not pilot['blocks'] and len(records)==48
    out=dict(cases={},cross_guest_changes={})
    for k in CASES:
        refs=[g['baselines'][k]['raw'] for g in (pilot,a,b)]
        assert refs[0][:6]==refs[1][:6]==refs[2][:6],k
        for idx,field in [(6,'object_bytes'),(7,'stamps')]:
            if refs[0][idx]!=refs[1][idx] or refs[0][idx]!=refs[2][idx]:
                out['cross_guest_changes'][k+'_'+field]=[r[idx] for r in refs]
        out['cases'][k]={}
        for metric in ('wall','cpu','replay'):
            def describe(pair):
                matches=[d for d in records if d['case']==k and d['pair']==pair]
                assert len(matches)==8
                cells={}
                for g in GUESTS:
                    for order in ('ABBA','BAAB'):
                        vals=[q[metric]['pct'] for q in matches if (q['guest'],q['order'])==(g,order)]
                        assert len(vals)==2
                        cells[g+'_'+order]=median(vals)
                pct=[d[metric]['pct'] for d in matches]
                return dict(cells=cells,values=pct,low=min(pct),high=max(pct),wins=sum(v>0 for v in pct),
                     **{f:median(d[metric][f] for d in matches) for f in ('A_ns','B_ns','delta_ns','pct')})
            aa,ab=describe('AA'),describe('AB')
            noise=max(map(abs,aa['values']))
            gate=max(F(3),noise)
            passes=ab['wins']>=7 and min(ab['cells'].values())>gate
            out['cases'][k][metric]=dict(AA=aa,AB=ab,noise=noise,threshold=gate,
                                          clears_same_rule=passes if metric!='replay' else None)
    out['primary_wall']=all(out['cases'][case]['wall']['clears_same_rule'] for case in ('mid','wide'))
    return out

def store(label,result):
    (HERE/(label+'.json')).write_text(json.dumps(result,indent=2,default=float)+'\n')

if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['pilot'],['timing']):raise SystemExit('python3 -IBS replay.py pilot | timing')
    p=read('run00a')
    store('pilot',p)
    for k in CASES:print(k,expected(k)['counts'],p['baselines'][k]['signature'])
    if sys.argv[1]=='pilot':raise SystemExit
    a,b=map(read,GUESTS)
    report=aggregate(p,a,b)
    for x in (a,b):store(x['label'],x)
    store('joint',report)
    for case,summary in report['cases'].items():
        for metric,r in summary.items():
            ab=r['AB']
            print(case,metric,'A,B ms',*[round(float(ab[z])/1e6,3) for z in ('A_ns','B_ns')],
                  'saving %',round(float(ab['pct']),4),'wins',ab['wins'],'gate %',round(float(r['threshold']),4),
                  'cells',[round(float(v),4) for v in ab['cells'].values()],'same rule',r['clears_same_rule'])
    print('Primary elapsed gate',report['primary_wall'],'cross-guest changes',list(report['cross_guest_changes']))
    if report['cross_guest_changes']:raise SystemExit('Compare flagged cross-guest hashes in joint.json before drawing conclusions')
