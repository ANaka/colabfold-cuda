"""Offline-only reconstruction of generated C++ metadata and timing checks."""
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
from functools import lru_cache
from binascii import crc32
from statistics import median
import re,sys,json
H=Path(__file__).resolve().parent
D=H.parents[1]/'final10'
PILOT='c7f38d9bd9247bfc9431358210878dfb5df54675fec379a5ff5333a30d83b5d0'
MANIFEST='de99e65e30b413e785723a77395564472d7d7bd41f85db65963b51acbbd20473'
PLAN='cb62aebfe1b3fb33a2d7b61cf7d50d9423bebb69a199dad79e2319a25d451a36'
GUESTS=('run11a','run11b')
CASES=('full','typed','tail','unique','small')
ERRORS=('include','names','report','digest','registration','unsettled')
ORDERS=('ABBA','BAAB')
sha=lambda b:sha256(b).hexdigest()
is_hash=lambda s:type(s)==str and bool(re.fullmatch('[a-f0-9]{64}',s))
def files(label):
    d=(D/'run10a/manifest.txt').read_bytes()
    assert sha(d)==MANIFEST and sha((D/'PLAN.md').read_bytes())==PLAN
    files={k:h for h,k in (row.split('  ') for row in d.decode().splitlines())}
    assert files['measure.py']==sha((D/'measure.py').read_bytes())
    assert files['warp-split.py']!=files['changed-split.txt']
    files['order.txt']=sha(label.encode())
    return files

@lru_cache(None)
def fixture(key):
    count=512 if key=='small' else 11585
    buffered=17 if key in ('small','tail') else 0
    names=[];args=[];decls=[];parts=[];pairs=set()
    for i in range(count):
        mangled='_Z10arithmeticILi%dEEv'%i
        if key in ('small','full'):
            symbol=mangled+'i'
            arg=render='int'
        else:
            t='Value%05d'%(i if key=='unique' else i%64)
            symbol=mangled+'10'+t+'PKimd'
            arg='const '+t+', const int *, unsigned long, double'
            render='const __grid_constant__ '+t+', int const*, unsigned long, double'
        names.append(symbol)
        args.append(arg)
        pairs.add((arg,render))
        decls.append(('extern template __global__ void arithmetic<%d>(%s);\n'%(i,render)).encode())
        parts.append(0 if i%8==0 else 1+crc32(symbol.encode())%24)
    stub=sha256()
    for name,arg in zip(names,args):
        stub.update(('void __device_stub_%s(%s);\n'%(name,arg)).encode())
    for i in reversed(range(count)):
        name,arg=names[i],args[i]
        stub.update(('void __device_stub_%s(%s){__cudaLaunch(((char *)((void ( *)(%s))fn%s)));}\n'%(name,arg,arg,name)).encode())
    for i in range(count-buffered):
        stub.update(('__cudaRegisterEntry(handle, ((void ( *)(%s))fn%s), %s, 1);\n'%(args[i],names[i],names[i])).encode())
    if buffered:stub.update(b'__cudaRegisterEntry(handle, ')
    order=sorted(range(count),key=decls.__getitem__)
    files=sha256();size=0;counts=[]
    for p in range(25):
        wanted=[names[i] for i in order if parts[i]==p]
        counts.append(len(wanted))
        listing=b''.join(decls[i] for i in order if parts[i]!=p)
        symbols=('\n'.join(wanted)+'\n').encode()
        files.update(listing);files.update(symbols)
        size+=len(listing)+len(symbols)
        if p:
            fingerprint=sha('\n'.join(sorted(wanted)).encode())
            files.update(('#functions %d\n#owners-sha256 %s\n'%(len(wanted),fingerprint)).encode())
    assert min(counts)>0 and sum(counts)==count and counts[0]==(count+7)//8
    assert size==24*sum(map(len,decls))+sum(map(len,names))+count
    return dict(count=count,buffered=buffered,stub=stub.hexdigest(),tree=files.hexdigest(),owners=counts,size=size,distinct=len(pairs))

def schedule(label):
    # Each rotation is a one-position left shift over the five fixture names.
    plans={'run11a':[(0,'ABBA','AA'),(1,'BAAB','AB'),(2,'ABBA','AB'),(3,'BAAB','AA')],
           'run11b':[(1,'BAAB','AB'),(2,'ABBA','AA'),(3,'BAAB','AA'),(4,'ABBA','AB')]}
    for rnd,(shift,order,first) in enumerate(plans[label]):
        for k in CASES[shift:]+CASES[:shift]:
            for comp in [first,'AA' if first=='AB' else 'AB']:
                yield k,rnd,comp,order

def verify(raw,label):
    pilot=label=='run10a'
    assert pilot or label in GUESTS
    assert len(raw)==(38 if pilot else 78) and raw[-1]==['ok',label]
    tag,name,version,cores,subjects,tool=raw[0]
    assert (tag,name,cores)==('env',label,1)
    assert subjects=={k:v for k,v in files(label).items() if k not in ('start.sh','order.txt')}
    info=dict(label=label,env=raw[0][2:],outputs={},snapshots={},rejections={},quartets=[])
    def check(k,arm,row):
        a,wall,cpu,h=row
        assert a==arm and all(type(x)==int and x>0 for x in (wall,cpu))
        assert is_hash(h) and h!=sha(b'') and info['outputs'].setdefault(k,h)==h
    it=iter(raw[1:-1])
    for k in CASES:
        d=fixture(k)
        row=next(it)
        assert len(row)==8 and row[:6]==['input',k,d['count'],d['buffered'],d['stub'],d['size']]
        assert is_hash(row[6]) and row[7]==d['tree'],k
        info['snapshots'][k]=row[6]
        for arm in 'AB':
            count=d['distinct'] if arm=='B' else d['count']
            stats=dict(inventory=2,entries=3,stub=3,_parse_entries=1,audit=1,split_args=2*count)
            if arm=='B':stats['parameters']=count
            assert next(it)==['profile',k,arm,stats]
            t,key,obs=next(it)
            assert (t,key)==('warm',k)
            check(k,arm,obs)
    assert len(set(info['snapshots'].values()))==5
    for reason in ERRORS:
        t,key,attempts=next(it)
        assert (t,key)==('reject',reason) and len(attempts)==2
        h=attempts[0][1]
        assert attempts==[['A',h],['B',h]] and is_hash(h) and h!=sha(b'')
        info['rejections'][key]=h
    assert info['rejections']['report']==info['rejections']['digest'] and len(set(info['rejections'].values()))==5
    if not pilot:
        for key,rnd,comp,order in schedule(label):
            row=next(it)
            assert len(row)==6 and row[:5]==['sample',key,rnd,comp,order] and len(row[5])==4
            for arm,record in zip('AAAA' if comp=='AA' else order,row[5]):check(key,arm,record)
            q=dict(guest=label,key=key,rnd=rnd,comp=comp,order=order)
            for index,m in enumerate(('wall','cpu'),1):
                a,b=[F(sum(c[index] for c,s in zip(row[5],order) if s==letter),2) for letter in 'AB']
                q[m]=dict(A_ns=a,B_ns=b,saving_ns=a-b,pct=100*(1-b/a))
            info['quartets'].append(q)
    for k in CASES:assert next(it)==['after',k,info['snapshots'][k]]
    assert next(it,None) is None
    return info

def read(label):
    p=D/label
    log=(p/'results.jsonl').read_bytes()
    if label=='run10a':assert sha(log)==PILOT
    manifest=(p/'manifest.txt').read_bytes()
    assert manifest==''.join('%s  %s\n'%(h,k) for k,h in sorted(files(label).items())).encode()
    assert not (p/'errors.log').read_bytes()
    def obj(pairs):
        d=dict(pairs)
        assert len(d)==len(pairs)
        return d
    return dict(log_sha=sha(log),manifest_sha=sha(manifest),**verify([json.loads(r,object_pairs_hook=obj) for r in log.splitlines()],label))

def reduce(p,a,b):
    assert [x['label'] for x in (p,a,b)]==['run10a',*GUESTS]
    for k in ['env','outputs']:assert p[k]==a[k]==b[k],k
    assert not p['quartets']
    q=a['quartets']+b['quartets']
    assert len(q)==80
    out={}
    for metric in ('wall','cpu'):
        cases={}
        for key in CASES:
            def summarize(comp):
                trials=[x for x in q if x['key']==key and x['comp']==comp]
                assert len(trials)==8
                cells={}
                for label in GUESTS:
                    for order in ORDERS:
                        vals=[r[metric]['pct'] for r in trials if (r['guest'],r['order'])==(label,order)]
                        assert len(vals)==2
                        cells[label+'_'+order]=median(vals)
                byorder={o:median(r[metric]['pct'] for r in trials if r['order']==o) for o in ORDERS}
                pct=[r[metric]['pct'] for r in trials]
                return dict(cells=cells,by_order=byorder,values=pct,wins=sum(v>0 for v in pct),
                    **{j:median(x[metric][j] for x in trials) for j in trials[0][metric]})
            aa,ab=summarize('AA'),summarize('AB')
            maxabs=max(map(abs,aa['values']))
            gate=max(F(5),maxabs)
            cases[key]=dict(AA=aa,AB=ab,noise_pct=maxabs,gate=gate,passes=ab['wins']>=7 and min(ab['cells'].values())>gate)
        ceiling=max(3,cases['unique']['noise_pct'])
        reject=all(v < -ceiling for v in cases['unique']['AB']['by_order'].values())
        targets=all(cases[k]['passes'] for k in ('typed','full'))
        out[metric]=dict(cases=cases,primary=targets,unique_gate=ceiling,unique_reject=reject,
                         eligible=targets and not reject)
    out['same_cross_guest_diagnostic_bytes']={k:p['rejections'][k]==a['rejections'][k]==b['rejections'][k] for k in ERRORS}
    return out

def store(name,d):
    (H/(name+'.json')).write_text(json.dumps(d,default=float,indent=2)+'\n')

if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['pilot'],['timing']):raise SystemExit('Use python3 -IBS replay.py pilot | timing')
    pilot=read('run10a')
    store('pilot',dict(data=pilot,expected={k:fixture(k) for k in CASES}))
    for k in CASES:print(k,fixture(k)['distinct'],fixture(k)['size'],fixture(k)['tree'][:12])
    if sys.argv[1]=='pilot':raise SystemExit
    a,b=map(read,GUESTS)
    result=reduce(pilot,a,b)
    store('run11a',a);store('run11b',b);store('joint',result)
    print(a['log_sha'],b['log_sha'])
    print('Cross-guest diagnostics',result['same_cross_guest_diagnostic_bytes'])
    for m in ('wall','cpu'):
        r=result[m]
        for k,d in r['cases'].items():
            x=d['AB']
            print(m,k,'A B ms',*[round(float(x[j])/1e6,4) for j in ('A_ns','B_ns')],'wins',x['wins'],'median',round(float(x['pct']),4),
                  'noise',round(float(d['noise_pct']),4),'cells',[round(float(v),4) for v in x['cells'].values()],'clear',d['passes'])
        print(m,'primary',r['primary'],'unique order medians',list(map(float,r['cases']['unique']['AB']['by_order'].values())),
             'unique gate',float(r['unique_gate']),'reject',r['unique_reject'],'eligible',r['eligible'])
