"""Independent log-only suite checker. No subject scripts are imported or launched."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from statistics import median
import json,re,sys
H=Path(__file__).resolve().parent
D=H.parents[1]/'look23'
if not __debug__: raise RuntimeError('Use Python with assertions enabled')
sha=lambda b:sha256(b).hexdigest()
valid=lambda s:type(s)==str and re.fullmatch('[a-f0-9]{64}',s) is not None
positive=lambda t:type(t)==int and t>0
PLAN='25a6470a40461c70a3a17b4525bf215fe094a10c53c4ae59b30036700f7fab09'
PACKED={'export-family.py': 'e3b5b8d64026cada9cdd01e91577786129a116eaa9800826ad32d4b979463e88',
 'measure.py': '8ab8b872b480b536bbb2716b68b599f895f1027e2287da5075b115f20fbcfaf6',
 'original.py': '729de0a6b6d9b6f4e109b8a70509f8966ec0f2fd1a9b8b40d92be3bffdd8751f',
 'start.sh': '07d1af97335311ec77e53571f09a7536cf6ccfd4f2621fd68c2062e0b37432be',
 'verify-split.py': '72c5b104d3b9f20352388212e6768dbf64a5ac0a336e06086099134689886317',
 'warp-indexed.py': '8392d067d2b09cc53ddbae5cffa1e2212eeabd0d0dbaf7971486f75efc136c51',
 'warp-pins.py': '4a48baae74d92779ac04e7a33f6b3dfe0389a01489d5f56d1fe71dbbbdfef890',
 'warp-quick.py': '460b4d4cab4ff2e2bff3fb855830eedc03074d37e675fc0b643cdb67dcc102e5',
 'warp-split.py': '4537f4add65f55d5c269b8d3da0082334ad7d29e701557eb02c5eb968ca6d3d2',
 'warp-stage.py': '65c35bc3fa7a54edb2227d8be9ce2c4e02fae796c2101941a30e29610104533f'}
PYTHON='3.12.3 (main, Dec 15 2026, 18:28:39) [GCC 13.3.0]'
TOOLS='592b470098f942c21d655ce420c3f2a3dc9b720797e9b742f86c420d53f3cd86'
EXPECTED_SUMMARY=['02424ccfb1f0f546ca125b5071532cfdcc69dbf76369683b2716bd2d7d9e6569',
 '92b4563f163157aaec9c0168f028fa31235e545074128caa195b1ba507342f27',
 '5427b07df1d37273c5bf25ef6aaaa4cd40d13b6f0a19f2e85a8eb9f1ccc786d2',
 '79ea63e947e76c9fcf16c7bd15048be8e8af0f824bb21a571c6f3a71c969d51e',
 '8a31e27e246db1848549bef2aba04530541a41b77a6e66739a7b339bd2f8ce1d',
 '5617f3f48037d423bf93d3f36eb1c2e29c08aa7a0ca450a2cc4d61873cfb267c',
 'a0907f110fb6a71ccbbdfd1962e048dcc16774a20937a4afa002311835cc3ba0',
 '36c35055138dfe6c03f79303c9bcc975e9b7a865c222380ede64cecce0733a89']
PRIOR_TRANSCRIPTS=['ce6fa5a0cf90f77f165358f9793e953f38aa7536582b97ffd2062b73ed7eaaeb',
 'c94b874f07abc772b1156d44ce9763d97c75b633728e6dddf53e7ebc72300773']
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
    assert sha((D/'PLAN.md').read_bytes())==PLAN
    for key in ('measure.py','start.sh'):
        assert PACKED[key]==sha((D/key).read_bytes())
    # The pinned producer launches A as original.py --parallel and B as
    # verify-split.py --parallel. Only S drops the flag in the pilot.
    return {**PACKED,'order.txt':sha(label.encode())}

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
    for sample in samples:
        assert len(sample)==6 and all(type(v) is int and v>=0 for v in sample[:5])
        assert isinstance(sample[-1],list) and all(type(c) is str and c for c in sample[-1])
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
    assert version==PYTHON and sha(json.dumps(rows[1:7],sort_keys=True).encode())==TOOLS
    environment=[version,scripts,*rows[1:7]]
    out=dict(guest=label,cores=n,environment=environment,calls=[])
    def call(c,arm,sig):
        x,wall,cpu,rc,out_sha,err_sha,summary,counts=c
        assert x==arm and positive(wall) and positive(cpu) and type(rc)==int and rc==0
        assert valid(out_sha) and valid(err_sha) and out_sha!=err_sha and sha(b'') not in (out_sha,err_sha)
        assert summary==sig==EXPECTED_SUMMARY and counts==COUNTS
        assert all(type(c) is int for c in counts)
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
        out['matches_prior_normalization']=(out['normalized']==PRIOR_TRANSCRIPTS)
    else:
        assert environment==ref['environment']
        order,first,last=SETS[label[-2:]]
        out.update(order=order,sequence=[first,last],quartets={})
        for block,pair in enumerate([first,last]):
            records=rows[7+4*block:11+4*block]
            for i,(r,arm) in enumerate(zip(records,'AAAA' if pair=='AA' else order)):
                assert len(r)==5 and type(r[3]) is int and r[:4]==['call',pair,order,i]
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
    assert b.endswith(b'\n')
    manifest=(folder/'manifest.txt').read_bytes()
    assert manifest==''.join(f'{v}  {k}\n' for k,v in sorted(files(label).items())).encode()
    assert not (folder/'errors.log').read_bytes()
    # Exported evidence may omit the machine-specific VM console.
    console=folder/'console.log'
    if console.is_file():
        log=console.read_text(errors='replace')
        tail=''.join(k+': OK\n' for k in sorted(files(label)))
        assert log.count('QGUEST_FINISHED')==1
        assert re.search(re.escape(tail)+r'exit 0\n[0-9a-f]{64} +send.tar\n[1-9][0-9]* +send.tar\nQGUEST_FINISHED\n?\Z',log)
    def obj(pairs):
        d=dict(pairs)
        assert len(d)==len(pairs)
        return d
    def reject(value):
        raise ValueError('unexpected number '+value)
    rows=[json.loads(line,object_pairs_hook=obj,parse_float=reject,parse_constant=reject)
          for line in b.splitlines()]
    return dict(log_sha=sha(b),manifest_sha=sha(manifest),console_checked=console.is_file(),
                **verify(rows,label,ref))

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
    print('Matches previous normalized transcripts',p['matches_prior_normalization'])
    print('Pilot SHA256',p['log_sha'])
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

    if joint['stop_after_first_pair'] or not joint.get('elapsed_pass',True):
        raise SystemExit(1)
