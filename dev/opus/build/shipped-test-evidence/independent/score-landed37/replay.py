"""Independent log-only suite checker. No subject scripts are imported or launched."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from statistics import median
import argparse,json,re
H=Path(__file__).resolve().parent
D=H.parents[1]/'landed37'
PILOT_ORDERS={'run00a':'AB','run00b':'BA'}
CPU_TO_GROUP={4:'1',8:'2',2:'3'}
GROUP_TO_CPU={'0':4,**{group:cpu for cpu,group in CPU_TO_GROUP.items()}}
if not __debug__: raise RuntimeError('Use Python with assertions enabled')
sha=lambda b:sha256(b).hexdigest()
valid=lambda s:type(s)==str and re.fullmatch('[a-f0-9]{64}',s) is not None
positive=lambda t:type(t)==int and t>0
PLAN='d71722551d4fb82d3ed1dcd750911fca6a5986f0914b0bd9184c527a0aedcbfd'
TARGET='3dc910bfd1baa21eefc01dfd0507adccb13e7ca0'
TREE='a979386e52a42f7d7e0e6a95c0ca29298bf3b14f'
PACKED={'export-family.py': 'e3b5b8d64026cada9cdd01e91577786129a116eaa9800826ad32d4b979463e88',
 'measure.py': '12c06b6d45825bd79daf9a849e81bbb5e25b53199714b96202b7df94aee7d8d3',
 'start.sh': '07d1af97335311ec77e53571f09a7536cf6ccfd4f2621fd68c2062e0b37432be',
 'verify-split.py': 'a8acea5e4e268f6ed96630e29ae599d4f40c90e2705f442157f0c3a0ee9485bb',
 'warp-indexed.py': 'd8b6b11f9f0b0fe8eb3d171bf1b5c9f6253198636ad701d5ce621fdadc27b08d',
 'warp-pins.py': 'd8756e808d7412a2710c22296e8049ad39137ebc1469f2f3ea75e9cf3a07a2e2',
 'warp-quick.py': '460b4d4cab4ff2e2bff3fb855830eedc03074d37e675fc0b643cdb67dcc102e5',
 'warp-split.py': '4537f4add65f55d5c269b8d3da0082334ad7d29e701557eb02c5eb968ca6d3d2',
 'warp-stage.py': '789389727d3b3506eff858d2bb55e12dc6c38e189700f3fa79fd73f5e5e057c8'}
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
EXPECTED_TRANSCRIPTS=['ce6fa5a0cf90f77f165358f9793e953f38aa7536582b97ffd2062b73ed7eaaeb',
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
def check_record(path):
    data=json.loads(path.read_bytes())
    assert data['target']==TARGET and data['tree']==data['reconstructed']==TREE
    assert len(data['orders'])==6 and set(data['orders'].values())=={TREE}
    expected={k:v for k,v in PACKED.items() if k not in ('measure.py','start.sh')}
    assert len(expected)==7 and data['scripts']==expected,'published script digests'


def files(label,root=D):
    assert sha((root/'PLAN.md').read_bytes())==PLAN
    for key in ('measure.py','start.sh'):
        assert PACKED[key]==sha((root/key).read_bytes())
    # Both arms launch verify-split.py. Only B adds --parallel.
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
    assert peak[2]>0 and peak[3]>0
    assert all(n or not (rss or pss) for _,rss,pss,n,_,_ in samples)
    return dict(n=len(samples),median_gap_ms=median(gaps),max_gap_ms=max(gaps),
                first_ms=samples[0][0]/1e6,final_gap_ms=(elapsed-samples[-1][0])/1e6,
                pss_MiB=peak[2]/1024,rss_MiB=max(v[1] for v in samples)/1024,
                peak_process_count=max(v[3] for v in samples),pss_peak_tasks=peak[5])

def verify(rows,label,ref=None,root=D):
    pilot=label in PILOT_ORDERS
    assert pilot or re.fullmatch('run[123][01][ab]',label)
    assert len(rows)==(12 if pilot else 16) and rows[-1]==['ok',2 if pilot else 8]
    tag,g,version,n,scripts=rows[0]
    assert type(n) is int and (tag,g,n)==('env',label,GROUP_TO_CPU[label[3]])
    assert scripts=={k:v for k,v in files(label,root).items() if k.endswith('.py')}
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
        command=dict(arm=arm,stdout=out_sha,stderr=err_sha)
        if not pilot: command.update(wall_ns=wall,child_cpu_ns=cpu)
        out['calls'].append(command)
    if pilot:
        out['memory']={}
        for i,arm in enumerate(PILOT_ORDERS[label]):
            pr,check=rows[7+2*i:9+2*i]
            assert pr[:2]==['pilot',arm] and len(pr)==5 and len(check)==2 and check[0]=='check'
            obs=check[1]
            expected,normalized=pilot_output(pr[2],pr[3])
            assert obs[4:]==expected
            assert normalized==out.setdefault('normalized',normalized)
            call(obs,arm,out.setdefault('summary',expected[2]))
            out['memory'][arm]=memory(pr[4],obs[1])
        assert out['normalized']==EXPECTED_TRANSCRIPTS,(label,'unexpected normalized transcript')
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

def read(label,ref=None,root=D):
    folder=root/label
    b=(folder/'results.jsonl').read_bytes()
    assert b.endswith(b'\n')
    manifest=(folder/'manifest.txt').read_bytes()
    assert manifest==''.join(f'{v}  {k}\n' for k,v in sorted(files(label,root).items())).encode()
    assert not (folder/'errors.log').read_bytes()
    # Exported evidence may omit the machine-specific VM console.
    console=folder/'console.log'
    if console.is_file():
        log=console.read_text(errors='replace')
        tail=''.join(k+': OK\n' for k in sorted(files(label,root)))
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
                **verify(rows,label,ref,root))

def combine(guests):
    assert len(guests) in (2,4) and len({g['cores'] for g in guests})==1
    prefix='run'+CPU_TO_GROUP[guests[0]['cores']]
    assert [g['guest'] for g in guests]==[prefix+x for x in list(SETS)[:len(guests)]]
    out={}
    for metric in ('wall','cpu'):
        controls=[g['quartets']['AA'][metric]['pct'] for g in guests]
        paired=[g['quartets']['AB'][metric] for g in guests]
        effects=[p['pct'] for p in paired]
        by_order=[median(val for val,g in zip(effects,guests) if g['order']==o) for o in ORDERS]
        out[metric]=dict(aa=controls,ab=effects,medians_by_order=by_order,worst_aa=max(map(abs,controls)),
            wins=sum(t>0 for t in effects),**{k:median(p[k] for p in paired) for k in paired[0]})
    out['wall']['gate']=max(5,out['wall']['worst_aa'])
    early=out['wall']['ab'][:2]
    out['stop_after_first_pair']=max(early)<0
    if len(guests)==4:
        x=out['wall']
        out['elapsed_pass']=x['wins']==4 and min(x['medians_by_order'])>x['gate']
    return out

def report(mode,root=D):
    if mode=='pins':
        return dict(revision=TARGET,tree=TREE,plan=PLAN,group_numbers=CPU_TO_GROUP,
                    run00a=files('run00a',root))
    if mode in PILOT_ORDERS:
        return {'pilot':read(mode,root=root)}
    pilots=[read(p,root=root) for p in PILOT_ORDERS]
    p,q=pilots
    for field in ('environment','summary','normalized'):
        assert p[field]==q[field],field
    result=dict(revision=TARGET,pilots=pilots,coverage=dict(zip(NEEDLES,COUNTS)),
                metric='percent saved, 100*(1-B/A) from nominal quartet arm means',
                order_medians=list(ORDERS),command_A='serial default',command_B='--parallel')
    if mode=='pilot':
        return result
    def group(cores,size):
        guests=[read('run'+CPU_TO_GROUP[cores]+suffix,p,root) for suffix in list(SETS)[:size]]
        return dict(cores=cores,guests=guests,accumulated=combine(guests))
    cores=int(mode[-1])
    if cores in (8,2):
        primary=group(4,4)
        assert primary['accumulated']['elapsed_pass'],'four-vCPU gate failed'
        result['four_cpu_prerequisite']=primary['accumulated']
    result.update(group(cores,2 if mode.startswith('first') else 4))
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('pins',*PILOT_ORDERS,'pilot','first4','full4','first8','full8','first2','full2'))
    ap.add_argument('--root',type=Path,default=D,help='directory containing PLAN.md and guest folders')
    ap.add_argument('--record',type=Path,help='optional verified1041.json source record')
    ap.add_argument('--scripts',type=Path,help='optional dev/opus/build directory at 3dc910bf')
    args=ap.parse_args()
    if args.record is not None:
        check_record(args.record)
    if args.scripts is not None:
        for name,value in PACKED.items():
            if name not in ('start.sh','measure.py'):
                assert sha((args.scripts/name).read_bytes())==value,name
    result=report(args.mode,args.root)
    print(json.dumps(result,indent=2,default=float))
    decision=result.get('accumulated',{})
    if decision.get('stop_after_first_pair') or not decision.get('elapsed_pass',True):
        raise SystemExit(1)
