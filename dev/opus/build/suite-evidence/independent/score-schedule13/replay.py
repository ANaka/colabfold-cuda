"""Independent log-only suite checker. No subject scripts are imported or launched."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from statistics import median
import json,re,sys
H=Path(__file__).resolve().parent
D=H.parents[1]/'schedule13'
sha=lambda b:sha256(b).hexdigest()
valid=lambda s:type(s)==str and re.fullmatch('[a-f0-9]{64}',s) is not None
positive=lambda t:type(t)==int and t>0
PLAN='6a1a016fe141f3111b896e8549565f5ace3f189d30925a12fc3caae48e8a0781'
MANIFEST='c0b99d2fa87db3dee7b8aa63a6900abdb136683b4b625e7193c3958ae719ed11'
PILOT='32b431a99b0325d8b23f4fc6b40e6a425ddc7b7f094611f4ebdd8e94de618718'
SUMMARY=('Flash slice checks passed','Token epilogue checks passed',
         'Registration tail, pin, declarations and malformed wrapper checks passed.',
         'Cluster checks passed.','All 12 changed device functions checked',
         'Ordinary kernel rename and include-only change checks passed.',
         'Family hints avoided a retry.','host-only relink and replay passed.')
NEEDLES=('Compiled part ','Probed part ','partition files match','Repeating with','front checked','final checked')
COUNTS=[54,2,13,6,19,38]
ORDERS=('ABBA','BAAB')
SETS={'0a':('ABBA','AA','AB'),'0b':('BAAB','AB','AA'),
      '1a':('ABBA','AB','AA'),'1b':('BAAB','AA','AB')}
def files(label):
    p=(D/'run00a/manifest.txt').read_bytes()
    assert sha(p)==MANIFEST and sha((D/'PLAN.md').read_bytes())==PLAN
    files={name:value for value,name in (line.split('  ') for line in p.decode().splitlines())}
    assert files['measure.py']==sha((D/'measure.py').read_bytes())
    assert files['original.py']=='398cb2023c2603456c17b7347eb1c470045d4ff30797b9f6a5646c99bbb23c17'
    assert files['verify-split.py']=='729de0a6b6d9b6f4e109b8a70509f8966ec0f2fd1a9b8b40d92be3bffdd8751f'
    files['order.txt']=sha(label.encode())
    return files

def normalize(out,err):
    images={}
    roots=set(re.findall(r'/tmp/warp-smoke-[\w-]+/',out+err))
    assert len(roots)==1
    digests=[]
    events=0
    for text in (out,err):
        text=text.replace(next(iter(roots)),'<root>/')
        image=re.compile(r'^SHA256 ([a-f0-9]{64}) cf-af3-sp$',re.M)
        events+=len(image.findall(text))
        text=image.sub(lambda m:'image '+str(images.setdefault(m[1],len(images))),text)
        text=re.sub(r'(?<![\d.])\d+\.\d+ s\b','<seconds>',text)
        lines=[]
        # Only reorder contiguous completion lines of the same type.
        def part(line):
            m=re.fullmatch(r'(Compiled|Probed) part \d+\n',line)
            return m and m[1]
        for kind,section in groupby(text.splitlines(keepends=True),part):
            lines.extend(sorted(section) if kind else section)
        digests.append(sha(''.join(lines).encode()))
    assert (events,len(images))==(41,14)
    return digests

def pilot_output(out,err):
    assert 'C7512' not in out+err and out.rstrip().endswith(SUMMARY[-1])
    assert all(out.count(m)==1 for m in SUMMARY)
    lines=[line for line in out.splitlines() if any(m in line for m in SUMMARY)]
    assert len(lines)==8 and all(m in row for m,row in zip(SUMMARY,lines))
    counts=[out.count(n) for n in NEEDLES]
    assert counts==COUNTS
    sig=[sha(line.encode()) for line in lines]
    return [sha(out.encode()),sha(err.encode()),sig,counts],normalize(out,err)

def memory(samples,elapsed):
    assert len(samples)>250
    gaps=[(b[0]-a[0])/1e6 for a,b in zip(samples,samples[1:])]
    assert 0<=samples[0][0]<samples[-1][0]<elapsed and min(gaps)>0
    for _,rss,pss,n,bad,commands in samples:
        assert 0<=pss<=rss and n==len(commands) and bad==0 and commands==sorted(commands)
    peak=max(samples,key=lambda v:v[2])
    return dict(n=len(samples),median_gap_ms=median(gaps),max_gap_ms=max(gaps),
                pss_MiB=peak[2]/1024,rss_MiB=max(v[1] for v in samples)/1024,
                peak_process_count=max(v[3] for v in samples),pss_peak_tasks=peak[5])

def verify(rows,label,ref=None):
    pilot=label=='run00a'
    assert pilot or re.fullmatch('run[12][01][ab]',label)
    assert len(rows)==(14 if pilot else 16) and rows[-1]==['ok',3 if pilot else 8]
    tag,g,version,n,scripts=rows[0]
    assert (tag,g,n)==('env',label,8 if label[3]=='2' else 4)
    assert scripts=={k:v for k,v in files(label).items() if k.endswith('.py')}
    assert [r[:2] for r in rows[1:7]]==[['tool',k] for k in ('g++','nvcc','cuobjdump','ar','objcopy','nm')]
    environment=[version,scripts,*rows[1:7]]
    out=dict(guest=label,cores=n,environment=environment,calls=[])
    def call(c,arm,sig):
        x,wall,cpu,rc,out_sha,err_sha,summary,counts=c
        assert x==arm and positive(wall) and positive(cpu) and type(rc)==int and rc==0
        assert valid(out_sha) and valid(err_sha) and out_sha!=err_sha and sha(b'') not in (out_sha,err_sha)
        assert summary==sig and counts==COUNTS
        out['calls'].append(dict(arm=arm,stdout=out_sha,stderr=err_sha))
    if pilot:
        out['memory']={}
        for i,arm in enumerate('ASB'):
            pr,check=rows[7+2*i:9+2*i]
            assert pr[:2]==['pilot',arm] and len(pr)==5 and len(check)==2 and check[0]=='check'
            obs=check[1]
            expected,normalized=pilot_output(pr[2],pr[3])
            assert obs[4:]==expected
            assert normalized==out.setdefault('normalized',normalized)
            call(obs,arm,out.setdefault('summary',expected[2]))
            out['memory'][arm]=memory(pr[4],obs[1])
    else:
        assert environment==ref['environment']
        order,first,last=SETS[label[-2:]]
        out.update(order=order,sequence=[first,last],quartets={})
        for block,pair in enumerate([first,last]):
            records=rows[7+4*block:11+4*block]
            for i,(r,arm) in enumerate(zip(records,'AAAA' if pair=='AA' else order)):
                assert len(r)==5 and r[:4]==['call',pair,order,i]
                call(r[-1],arm,ref['summary'])
            q={}
            for idx,metric in enumerate(('wall','cpu'),1):
                x,y=[F(sum(r[-1][idx] for r,c in zip(records,order) if c==k),2) for k in 'AB']
                q[metric]=dict(A_ns=x,B_ns=y,delta_ns=x-y,pct=100*(1-y/x))
            out['quartets'][pair]=q
    return out

def read(label,ref=None):
    folder=D/label
    b=(folder/'results.jsonl').read_bytes()
    if label=='run00a':assert sha(b)==PILOT
    manifest=(folder/'manifest.txt').read_bytes()
    assert manifest==''.join(f'{v}  {k}\n' for k,v in sorted(files(label).items())).encode()
    assert not (folder/'errors.log').read_bytes()
    def obj(pairs):
        d=dict(pairs)
        assert len(d)==len(pairs)
        return d
    return dict(log_sha=sha(b),manifest_sha=sha(manifest),
                **verify([json.loads(line,object_pairs_hook=obj) for line in b.splitlines()],label,ref))

def combine(guests):
    assert len(guests) in (2,4) and len({g['cores'] for g in guests})==1
    assert [g['guest'][-2:] for g in guests]==list(SETS)[:len(guests)]
    out={}
    for metric in ('wall','cpu'):
        controls=[g['quartets']['AA'][metric]['pct'] for g in guests]
        paired=[g['quartets']['AB'][metric] for g in guests]
        effects=[p['pct'] for p in paired]
        gate=max(F(5),max(map(abs,controls)))
        by_order=[median(val for val,g in zip(effects,guests) if g['order']==o) for o in ORDERS]
        out[metric]=dict(aa=controls,ab=effects,medians_by_order=by_order,gate=gate,
            wins=sum(t>0 for t in effects),**{k:median(p[k] for p in paired) for k in paired[0]})
    early=out['wall']['ab'][:2]
    out['stop_after_first_pair']=max(early)<0
    if len(guests)==4:
        x=out['wall']
        out['elapsed_pass']=x['wins']==4 and min(x['medians_by_order'])>x['gate']
    return out

def store(name,out):
    (H/(name+'.json')).write_text(json.dumps(out,indent=2,default=float)+'\n')

if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['pilot'],['first4'],['full4'],['first8'],['full8']):
        raise SystemExit('Use python3 -IBS replay.py pilot | first4 | full4 | first8 | full8')
    mode=sys.argv[1]
    p=read('run00a')
    store('pilot',p)
    print('A/S/B normalized stdout/stderr',*p['normalized'])
    for k,r in p['memory'].items():
        print(k,'PSS/RSS MiB',round(r['pss_MiB'],2),round(r['rss_MiB'],2),'worst gap ms',round(r['max_gap_ms'],2))
    if mode=='pilot':raise SystemExit
    def load(cpu,n):
        return [read('run'+str(cpu//4)+suffix,p) for suffix in list(SETS)[:n]]
    cores=int(mode[-1])
    if cores==8 and not combine(load(4,4))['elapsed_pass']:
        raise SystemExit('Four-vCPU primary gate did not pass')
    guests=load(cores,2 if mode.startswith('first') else 4)
    joint=combine(guests)
    store(mode,dict(accumulated=joint,guests=guests))
    for m in ('wall','cpu'):
        q=joint[m]
        print(m,'AB',list(map(float,q['ab'])),'AA',list(map(float,q['aa'])))
        print(m,'order medians',list(map(float,q['medians_by_order'])),'wins',q['wins'],'median',float(q['pct']),'threshold',float(q['gate']))
    print('stop after pair',joint['stop_after_first_pair'],'elapsed gate',joint.get('elapsed_pass','first pair only'))
