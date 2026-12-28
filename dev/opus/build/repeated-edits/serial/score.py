"""Validate the two independent arithmetic compiler trials and summarize paired times."""
import collections
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

def require(condition):
    if not condition:
        raise ValueError('Unexpected trial data')

def check_metrics(case,mode,metrics,target=None):
    label,edit,dirty,misses,all_bytes,hit_bytes,coverage,digest,cost=metrics
    require((label,edit)==(mode,case))
    require(len(cost)==5 and sum(cost[:4])==cost[4] and min(cost)>0)
    require(len(digest)==64 and coverage[:4]==[151]*4 and len(coverage)==6)
    require(coverage[-1]>all_bytes>hit_bytes>=0)
    expected=26+(mode=='G') if case=='original' else 25 if case=='pair' and mode=='M' else 1
    require(dirty==expected and misses==expected+(case=='original'))
    if target is not None:
        require(metrics[:8]==target[:8])
    return cost

def replay(path):
    data=iter(json.loads(line) for line in path.read_text().splitlines())
    tools=[next(data) for _ in range(5)]
    require([t[1] for t in tools]==['g++','nvcc','nm','readelf','cuobjdump'])
    tag,cpu,name,hashes=next(data)
    require((tag,cpu,name)==('env',1,path.parent.name))
    require(set(hashes)=={'bench.py','audit.py','measure.py','shards.py'})
    for file,digest in hashes.items():
        require(hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()==digest)
    rev=name.endswith('b')
    prepared={}
    baselines={}
    edited={}
    outcomes={}
    for case in ('original','pair','single','cold'):
        for mode in ('GM' if rev else 'MG'):
            tag,kind,arm,metrics,trace,whole=next(data)
            require([tag,kind,arm]==['prepared',case,mode])
            check_metrics(case,mode,metrics)
            require(len(trace)==27+(mode=='G') and sum(t[3] for t in trace)==151)
            require(len(whole)==64 and all(len(t[1])==64 for t in trace))
            require(metrics[4]==sum(t[0] for t in trace) and metrics[5]==sum(t[0] for t in trace if t[2]))
            require(metrics[3]==sum(not t[2] for t in trace))
            if case=='original':
                require(not any(t[2] for t in trace))
                baselines[mode]={t[1] for t in trace}
            else:
                require(all(t[2]==(t[1] in baselines[mode]) for t in trace))
                expected={'pair':(150,50),'single':(6,50),'cold':(6,4)}[case][mode=='G']
                require(sum(t[3] for t in trace if not t[2])==expected)
            require(outcomes.setdefault(case,(metrics[7],whole))==(metrics[7],whole))
            prepared[mode,case]=metrics
            edited[mode,case]=(len(trace)-metrics[3],len(trace),metrics[5],metrics[4])
    require(len(set(outcomes.values()))==4 and next(data)==['checked',4])
    if name.startswith('run00'):
        require(next(data,None) is None)
        print(name,'feasibility',edited)
        for key,value in prepared.items():print(key,*[round(x/1e9,3) for x in value[8]])
        return
    blocks=[]
    tests=['pair','cold','single']
    for r in range(4):
        layout='BAAB' if (r%2)^rev else 'ABBA'
        offset=(r+rev)%3
        for case in tests[offset:]+tests[:offset]:
            for kind in (('MM','MG') if (r%4 in (0,3))^rev else ('MG','MM')):
                tag,c,i,k,o,rows=next(data)
                require((tag,c,i,k,o)==('timed',case,r,kind,layout) and len(rows)==4)
                times=collections.defaultdict(list)
                for mark,line in zip(layout,rows):
                    arm=kind[mark=='B']
                    times[mark].append(check_metrics(case,arm,line,prepared[arm,case]))
                means=[[sum(column)/2e9 for column in zip(*times[mark])] for mark in 'AB']
                saved=100*(1-means[1][-1]/means[0][-1])
                blocks.append((case,kind,name,layout,means,saved))
    require(next(data)==['done',96] and next(data,None) is None)
    return tools,hashes,outcomes,edited,blocks,tuple(prepared[m,'original'][8][-1]/1e9 for m in 'MG')

def score(paths):
    if len(paths)==1 and paths[0].parent.name.startswith('run00'):
        return replay(paths[0])
    require([p.parent.name for p in paths]==['run01a','run01b'])
    a,b=map(replay,paths)
    require(a[:4]==b[:4])
    print('Initial setup M/G s',a[5],b[5])
    for case in ('pair','single','cold'):
        print(case,'image hits/total and hit bytes/total',*[a[3][m,case] for m in 'MG'])
        for kind in ('MM','MG'):
            blocks=[v for v in a[4]+b[4] if v[:2]==(case,kind)]
            require(len(blocks)==8)
            orders=sorted({(v[2],v[3]) for v in blocks})
            require(len(orders)==4)
            splits=[median(v[5] for v in blocks if (v[2],v[3])==o) for o in orders]
            if kind=='MM':threshold=max(5,*map(abs,splits))
            savings=median(v[5] for v in blocks)
            print(kind,'paired saved %, 4 guest/order medians, threshold %',
                  *(f'{v:.3f}' for v in [savings,*splits,threshold]),
                  'control' if kind=='MM' else 'pass' if min(splits)>threshold else 'slower' if max(splits)<-threshold else 'unclear')
            if kind=='MG':
                for side in range(2):
                    med=[median(x[4][side][i] for x in blocks) for i in range(5)]
                    print('MG'[side],'stage/compile/link/check/total s',*(f'{v:.4f}' for v in med))
if __name__=='__main__':
    score(list(map(Path,sys.argv[1:])))
