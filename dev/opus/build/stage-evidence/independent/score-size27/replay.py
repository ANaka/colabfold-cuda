"""Verify published staging test logs. Uses the Python standard library only."""
import argparse
import hashlib
import json
import re
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
COMMON = dict(
    start='e182c4a08004157c8f2876c1b592bbdc5bbdc3f5c067af2491a81c4183d5f08b',
    a='65c35bc3fa7a54edb2227d8be9ce2c4e02fae796c2101941a30e29610104533f',
    b='789389727d3b3506eff858d2bb55e12dc6c38e189700f3fa79fd73f5e5e057c8')
SPECS = {
    'stage27': dict(plan='a1f78978c721cc77b6ca506397599dffed8e4c13ebf1ccd7f3518db030e38661',
                    measure='8371a19ff505966dfc35b68dde92b47fd43f4acd56ba044954f714c229ab128d'),
    'edges27': dict(plan='daf6fce2c31880f2e02375eb951619eeb9ecfa4130e7dd1327aaef186160c3b9',
                    measure='49a9b752a0cbfe89e542a28fdb4ab02ed3039704ac29ae32bbe6856a14934c21')}
LOGS = {'edges27': {'run10a': '12aad54ef7f30b0bb0396ad743b3f1137d373a83c3dab36ea0d986876a53b89c',
             'run11a': 'f2a630a9cb92eb7639af093f9f37ab4b83f7f98be0e3062365f116185c4c4562',
             'run11b': 'db148dc4a8a8ab1e02bd736cec992d606e710f4b4fb86b6b5e0d85720dcd454c'},
 'stage27': {'run10a': '9cbfc4e6ef8f900baf5698225f2aaf6f228ec7f33b6b8207cb968f73ab381f9c',
             'run11a': 'd7e776c7d50494ca7d3e05637760574630ab509594b3810c764d445e8394f02a',
             'run11b': 'a0ef246fc092a3e2ca3ff4996370c2dcd26c35bcf191ccde02f428da1cf4a6fa'}}
PINS = {'measure.py':'measure', 'start.sh':'start', 'A.py':'a', 'B.py':'b'}
PYTHON = '3.12.3 (main, Dec 15 2026, 18:28:39) [GCC 13.3.0]'
CASES = {
    'stage27': {'mixed':256,'wide':1024,'tiny':24,'medium':96,'large':20},
    'edges27': {'below':128,'above':128,'page':256,'medium':80,'largest':20}}
TARGETS = ('mixed','wide')
PILOT = 'run10a'
ORDERS = ('ABBA','BAAB')
ROUNDS = {
    'run11a':[(0,'ABBA','AA'),(1,'BAAB','AB'),(2,'ABBA','AB'),(3,'BAAB','AA')],
    'run11b':[(1,'BAAB','AB'),(2,'ABBA','AA'),(3,'BAAB','AA'),(4,'ABBA','AB')],
}
ERRORS = {
    'extra':'Source list changed. Check the includes and prepare a fresh base.',
    'outside':'Sources outside af3/src changed. Check the host object and prepare a fresh base.',
    'empty':'Missing or empty af3/src/af3.cu',
    'host':'Expected a compiled standalone host object',
}


def check(test, message):
    if not test:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canonical(x):
    return sha((json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode())


def file_hash(path, size, suffix=b''):
    # Stream the repeated 32-byte name hash in bounded chunks.
    block = hashlib.sha256(path.encode()).digest()*2048
    n,r = divmod(size,len(block))
    h = hashlib.sha256()
    for _ in range(n):
        h.update(block)
    h.update(block[:r])
    h.update(suffix)
    return h.hexdigest()


@lru_cache(None)
def fixture(study,case):
    count = CASES[study][case]
    first = ['af3/src/af3.cu','af3/src/fp8pair.cu','cpp/featurise/standalone.cpp',
             'ef2/src/one.h','af2/src/two.cc','plm/three.inc']
    roots = ['plm','cpp','ef2/src','af2/src','af3/src']
    files = {path:2048 for path in first}
    for i in range(len(first),count):
        path = '%s/headers/d%d/f%d.hpp'%(roots[i%5],i%13,i)
        if case=='below':
            length = (131071,131070,130561,126976,122880)[i%5]
        elif case=='above':
            length = (131072,131073,131405,135168,147456)[i%5]
        elif case=='page':
            length = (8190,16382,65534)[i%3]+i%5
        elif case=='medium' and study=='edges27':
            length = {7:512<<10,18:6<<20}.get(i,1024+131*i)
        elif case=='largest':
            length = (32<<20) if i==19 else 2048
        elif case=='mixed':
            length = (0,333,1024,2560,8192,16384,32768,65536)[i%8]
        elif case=='large' and i>=16:
            length = 4<<20
        else:
            length = 2048 if i%17 else 0
        files[path]=length
    check(len(files)==count,case+' size')
    base = {path:file_hash(path,length) for path,length in files.items()}
    updated = dict(base)
    changed = first[1]
    updated[changed] = file_hash(changed,files[changed],b'changed\n')
    host = {'cpp/featurise/standalone.o':sha(b'\x7fELF'+4096*b'placeholder only\n')}
    skip = {'cpp/skip.txt':sha(b'ignore\n')}
    pre = canonical([{**base,**host,**skip},{**updated,**skip}])
    stamp = dict(sources=count,changed=[changed],source_sha256=canonical(updated),
                 host_sha256=next(iter(host.values())))
    tree = canonical({**updated,**host})
    return [count,sum(files.values())+len(b'changed\n'),pre,stamp,tree]


def validate(study,label,rows,pins):
    check(label==PILOT or label in ROUNDS,'guest label')
    pilot = label==PILOT
    i = 0
    def take(*prefix):
        nonlocal i
        check(i<len(rows) and rows[i][:len(prefix)]==list(prefix), (label,i+1,prefix))
        i+=1
        return rows[i-1][len(prefix):]

    def command(record,case,expected,probe=False):
        arm,wall,cpu,peak,report,tree = record
        check(arm==expected and all(type(t)==int and t>0 for t in (wall,cpu)),
              (label,i,case,'arm or duration'))
        check((type(peak)==int and peak>0) if probe else peak is None, (label,i,'probe'))
        stamp,output = fixture(study,case)[-2:]
        check(report==canonical(stamp) and tree==output,(label,i,case,'output'))
        return peak

    codes = {name:pins[key] for name,key in PINS.items() if name.endswith('.py')}
    check(not take('env',label,PYTHON,1,codes),label+' environment')
    for case in CASES[study]:
        check(take('input',case)==fixture(study,case), (label,case,'fixture'))
        for arm in ('BA' if label.endswith('b') else 'AB'):
            sample, = take('warm',case)
            command(sample,case,arm)
    for key,error in ERRORS.items():
        h = sha(('Staging stopped. '+error+'\n').encode())
        check(take('reject',key)==[[['A',h],['B',h]]],(label,key,'refusal'))
    peaks,quartets = {},[]
    if pilot:
        for case in CASES[study]:
            peaks[case]={}
            for arm in 'AB':
                sample,=take('probe',case)
                peaks[case][arm]=command(sample,case,arm,True)
    else:
        cases=list(CASES[study])
        for r,(shift,order,first) in enumerate(ROUNDS[label]):
            for case in cases[shift:]+cases[:shift]:
                for block in (('AA','AB') if first=='AA' else ('AB','AA')):
                    records,=take('trial',r,case,block,order)
                    check(len(records)==4,(label,i,'quartet'))
                    for sample,arm in zip(records,'AAAA' if block=='AA' else order):
                        command(sample,case,arm)
                    q=dict(guest=label,round=r,order=order,case=case,block=block)
                    for field,name in [(1,'wall'),(2,'cpu')]:
                        a,b=[sum(row[field] for row,letter in zip(records,order) if letter==x)
                             for x in 'AB']
                        q[name]=dict(A_ms=F(a,2000000),B_ms=F(b,2000000),
                                     saved_ms=F(a-b,2000000),pct=F(100*(a-b),a))
                    quartets.append(q)
    for case in CASES[study]:
        check(take('after',case)==[fixture(study,case)[2]],(label,case,'input mutation'))
    check(not take('done',label) and i==len(rows),(label,'trailing data'))
    return peaks,quartets


def read(study,root,label,pins):
    folder=root/label
    manifest={key:pins[pin] for key,pin in PINS.items()}
    manifest['order.txt']=sha(label.encode())
    lines=''.join(f'{v}  {k}\n' for k,v in sorted(manifest.items()))
    check((folder/'manifest.txt').read_bytes()==lines.encode(),label+' manifest')
    check(not (folder/'errors.log').read_bytes(),label+' stderr')
    console=folder/'console.log'
    if console.is_file():
        text=console.read_text(errors='replace')
        marks=''.join(k+': OK\n' for k in sorted(manifest))
        check(text.count('QGUEST_FINISHED')==1 and
              re.search(re.escape(marks)+r'exit 0\n[a-f0-9]{64} +send.tar\n[1-9]\d* +send.tar\nQGUEST_FINISHED\n?\Z',text),
              label+' exit')
    raw=(folder/'results.jsonl').read_bytes()
    def invalid(value):
        raise ValueError('unexpected scalar '+value)
    rows=[]
    for line in raw.splitlines():
        row=json.loads(line,parse_float=invalid,parse_constant=invalid)
        check(isinstance(row,list) and json.dumps(row).encode()==line and
              all(type(v) is not bool for v in row),label+' record format')
        rows.append(row)
    check(raw.endswith(b'\n'),label+' partial line')
    check(sha(raw)==LOGS[study][label],(study,label,'unexpected raw log SHA256'))
    peaks,quartets=validate(study,label,rows,pins)
    return dict(log_sha256=sha(raw),manifest_sha256=sha(lines.encode()),console_checked=console.is_file()),peaks,quartets


def summarize(data,case,metric):
    def effects(block):
        trials=[q for q in data if q['case']==case and q['block']==block]
        check(len(trials)==8,case+' quartets')
        values=[q[metric]['pct'] for q in trials]
        groups={}
        orders={}
        for order in ORDERS:
            orders[order]=median(q[metric]['pct'] for q in trials if q['order']==order)
            for guest in ROUNDS:
                matched=[q[metric]['pct'] for q in trials if q['order']==order and q['guest']==guest]
                check(len(matched)==2,guest+' '+order)
                groups[guest+'_'+order]=median(matched)
        return dict(values_pct=values,groups_pct=groups,orders_pct=orders,
                    wins=sum(v>0 for v in values),losses=sum(v<0 for v in values),
                    **{k:median(q[metric][k] for q in trials) for k in trials[0][metric]})
    aa,ab=effects('AA'),effects('AB')
    noise=max(map(abs,aa['values_pct']))
    result=dict(AA=aa,AB=ab,noise_pct=noise)
    if metric=='wall':
        primary=case in TARGETS
        gate=max(5 if primary else 3,noise)
        failures=[]
        if primary:
            if ab['wins']<7:
                failures.append('fewer than seven wins')
            if min(ab['groups_pct'].values())<=gate:
                failures.append('guest/order median at or below threshold')
        else:
            if ab['losses']>=7 and ab['pct'] < -1:
                failures.append('at least seven losses and median loss above 1%')
            if ab['pct'] < -3:
                failures.append('median loss above 3%')
            if max(ab['orders_pct'].values()) < -gate:
                failures.append('both order losses exceed 3% and worst A/A')
        result.update(primary=primary,gate_pct=gate,passed=not failures,failures=failures)
    return result


def replay(root,study,mode):
    pins={**COMMON,**SPECS[study]}
    root=root/study
    for f,k in [('PLAN.md','plan'),('measure.py','measure'),('start.sh','start')]:
        check(sha((root/f).read_bytes())==pins[k],f+' pin')
    check(pins['a']!=pins['b'],'A and B are identical')
    meta,peaks,empty=read(study,root,PILOT,pins)
    check(not empty,'pilot timing')
    result=dict(pins=pins,logs={PILOT:meta},fixtures={k:fixture(study,k) for k in CASES[study]},
                traced_bytes=peaks,traced_MiB={k:{a:F(v,1<<20) for a,v in x.items()} for k,x in peaks.items()})
    if mode=='pilot':
        return result
    quartets=[]
    for label in ROUNDS:
        info,none,qs=read(study,root,label,pins)
        check(not none and len(qs)==40,label+' timed schedule')
        quartets.extend(qs)
        result['logs'][label]=info
    result['cases']={k:{m:summarize(quartets,k,m) for m in ('wall','cpu')} for k in CASES[study]}
    result['failed']=[k for k in CASES[study] if not result['cases'][k]['wall']['passed']]
    result['passed']=not result['failed']
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('study',choices=('stage27','edges27','both'),nargs='?',default='both')
    ap.add_argument('--root',type=Path,default=HERE.parents[1],
                    help='directory containing the requested study folders')
    ap.add_argument('--pilot',action='store_true',help='only verify the allocation pilot')
    args=ap.parse_args()
    selected=tuple(SPECS) if args.study=='both' else (args.study,)
    outputs={key:replay(args.root,key,'pilot' if args.pilot else 'timing') for key in selected}
    print(json.dumps(outputs,indent=2,default=lambda v:round(float(v),6)))
    raise SystemExit(0 if all(v.get('passed',True) for v in outputs.values()) else 1)
