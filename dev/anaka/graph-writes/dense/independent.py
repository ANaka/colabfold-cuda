"""Independent DENSE replay. Only supplied raw output and status are read."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

CARDS = {'t4':(75,40,'Tesla T4'), 'h100':(90,132,'NVIDIA H100 80GB HBM3')}
SCHEDULE = {'t4':['forward'], 'h100':['forward','reverse','reverse','forward']}
ORDER = [('F4','W4','W8','F8'), ('W4','F8','F4','W8'),
         ('F8','W8','W4','F4'), ('W8','F4','F8','W4')]
POSITIONS = {'C':range(4,256,8), 'R':range(8,256,8)}
RULE = ('C4','R4','R8','drop','selective_drop')
UINT = re.compile(rb'0|[1-9][0-9]{0,19}')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def witnesses():
    x=1
    for _ in range(256):
        a=(1664525*x+1013904223)&0xffffffff
        x=(1664525*a+1013904223)&0xffffffff
        yield f' {a} {x}'.encode()


TAILS=tuple(witnesses())


def metric(stamps, event):
    # Gap after step k (one-based). No synthetic gap after the final step.
    gaps={k:right[0]-left[2] for k,(left,right) in enumerate(zip(stamps,stamps[1:]),1)}
    inclusive={k:right[0]-left[1] for k,(left,right) in enumerate(zip(stamps,stamps[1:]),1)}
    brackets={k:end-pre for k,(_,pre,end) in enumerate(stamps,1)}
    values={'event':F(event),'span':F(stamps[-1][2]),'bracket256':median(map(F,brackets.values()))}
    for label,ks in POSITIONS.items():
        control={k:F(gaps[k-1]+gaps[k+1],2) for k in ks}
        values[label+'_gap']=median(F(gaps[k]) for k in ks)
        values[label+'_neighbor']=median(control.values())
        values[label+'_adjusted']=median(gaps[k]-control[k] for k in ks)
        values[label+'_inclusive']=median(inclusive[k]-F(inclusive[k-1]+inclusive[k+1],2) for k in ks)
        values[label+'_bracket']=median(F(brackets[k]) for k in ks)
    return values


def parse(raw, card, rc):
    require(type(rc) is int and rc==0, 'unsuccessful or missing process status')
    require(isinstance(raw,bytes) and card in CARDS, 'need byte stream and known device')
    lines=raw.split(b'\n')
    require(len(lines)==80*257+3 and lines[-2:]==[b'PASS launches=80 steps=20480 kernels=40960',b''],
            'wrong row count, footer or final newline')
    cc,sm,name=CARDS[card]
    pattern=(rb'DENSE v=1 runtime=([1-9][0-9]{4}) driver=([1-9][0-9]{4}) '+
             f'cc={cc} sms={sm} groups=16 warm=16 steps=256 creation=(forward|reverse) gpu={name}'.encode())
    head=re.fullmatch(pattern,lines[0])
    require(head,'bad device or header')
    creation=head[3].decode('ascii')
    require(creation in SCHEDULE[card],'unsupported creation order')
    groups=[{} for _ in range(16)]
    for launch in range(80):
        group=launch//4-4
        pos=launch%4
        arm=ORDER[group%4][pos]
        index=1+launch*257
        prefix=f'RUN id={launch} group={group} pos={pos} arm={arm} event_ns='.encode()
        event=lines[index][len(prefix):]
        require(lines[index].startswith(prefix) and UINT.fullmatch(event) and 0<int(event)<2**64,
                f'invalid schedule or event at launch {launch}')
        prev=0
        stamps=[]
        for i,tail in enumerate(TAILS):
            line=lines[index+i+1]
            tag=f'D {i} '.encode()
            times=line[len(tag):-len(tail)].split(b' ')
            where=f'launch {launch} step {i}'
            require(line.startswith(tag) and line.endswith(tail) and len(times)==3 and
                    all(UINT.fullmatch(t) for t in times),'bad step or witness at '+where)
            a,b,c=map(int,times)
            require(prev<=a<=b<=c<2**64 and (i>0 or a==0),
                    'invalid clock at '+where)
            stamps.append((a,b,c))
            prev=c
        require(prev>0,'no timer progress')
        if group>=0:
            groups[group][arm]=metric(stamps,int(event))
    return tuple(map(int,head.groups()[:2])),creation,groups


def mirrored(groups, left):
    # Each pair contains the same four arms in reverse positions.
    arms={}
    for arm,x in groups[left].items():
        y=groups[left+2][arm]
        arms[arm]={k:(v+y[k])/2 for k,v in x.items()}
    def diff(a,b):
        return {k:v-arms[b][k] for k,v in arms[a].items()}
    for a,b in (('W4','F4'),('W8','F8'),('W4','W8'),('F4','F8')):
        arms[a+'-'+b]=diff(a,b)
    row={c+u:arms['W'+u+'-F'+u][c+'_adjusted'] for c in 'CR' for u in '48'}
    row['drop']=row['C4']-row['C8']
    row['selective_drop']=row['drop']-row['R4']+row['R8']
    row['joint']=all(row[key]>0 for key in RULE)
    row['groups']=[left,left+2]
    return row,arms


def score(raw, card, rc):
    versions,creation,groups=parse(raw,card,rc)
    blocks,arms=zip(*(mirrored(groups,left) for base in range(0,16,4) for left in (base,base+1)))
    keys=('C4','C8','R4','R8','drop','selective_drop')
    joint=sum(b['joint'] for b in blocks)
    def sign(v):
        return '+' if v>0 else '-' if v<0 else '0'
    return dict(card=card,creation=creation,versions=versions,sha256=sha256(raw).hexdigest(),blocks=list(blocks),
                medians={k:median(b[k] for b in blocks) for k in keys},
                signs={k:''.join(sign(b[k]) for b in blocks) for k in keys},
                joint_count=joint,passed=joint>=7,
                controls={arm:{k:median(b[arm][k] for b in arms) for k in cols}
                          for arm,cols in arms[0].items()})


def series(records,card):
    records=list(records)
    require(card in CARDS and len(records)==len(SCHEDULE[card]),'missing or extra process')
    results=[score(raw,card,rc) for raw,rc in records]
    require(len({r['versions'] for r in results})==1,'different versions')
    require([r['creation'] for r in results]==SCHEDULE[card],'wrong creation order')
    require(len({sha256(raw.split(b'\n',1)[1]).digest() for raw,_ in records})==len(results),'duplicate body')
    return dict(processes=results, passed=all(r['passed'] for r in results))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--card',choices=CARDS,required=True)
    parser.add_argument('--input',nargs=2,action='append',metavar=('STDOUT','RC'),required=True)
    parser.add_argument('--summary',action='store_true',help='print primary medians and joint outcomes')
    args=parser.parse_args()
    try:
        report=series(((Path(file).read_bytes(),int(rc)) for file,rc in args.input),args.card)
    except (OSError,ValueError) as err:
        parser.error(f'inconclusive. {err}')
    if args.summary:
        for i,r in enumerate(report['processes']):
            medians=' '.join(f"{key}={float(v):g}" for key,v in r['medians'].items())
            mask=''.join('+' if b['joint'] else '.' for b in r['blocks'])
            print(args.card.upper(),i,r['creation'],medians,'ns',mask,r['joint_count'],'/8')
        print('All processes met the rule',report['passed'])
    else:
        print(json.dumps(report,default=float,indent=2))
