"""Optional exporter. Pass four previously audited receipt directories in observed order."""
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from replay import DRIVERS, SUBMIT, fingerprint, require, score

PHASES = ('g++ (preprocessing 4)', 'cudafe++', 'g++ (preprocessing 1)', 'cicc',
          'ptxas', 'fatbinary', 'g++ (compiling)', 'nvcc (driver)')


def sums(path):
    entries = [line.split(None,1) for line in path.read_text().splitlines()]
    result = {k:v for v,k in entries}
    require(len(result)==len(entries), 'duplicate manifest entry')
    return result


def phase_ns(path):
    with path.open() as f:
        records = list(csv.reader(f))[1:]
    require(tuple(row[1].strip() for row in records)==PHASES, 'wrong compiler phases')
    require(all(row[-1].strip()=='ms' and Decimal(row[-2])>=0 for row in records), 'bad units')
    total = sum(Decimal(row[-2]) for row in records)*1000000
    require(int(total)==total, 'fractional ns')
    return int(total)


def extract(folders):
    require(len(set(f.resolve() for f in folders))==len(folders)==4, 'need four distinct receipts')
    trials=[]
    for i,(folder,arm) in enumerate(zip(folders,'ABBA'),1):
        t = json.loads((folder/'timer.json').read_bytes())
        require(all(type(t[k]) is int for k in ('start','end','rc')) and t['rc']==0 and
                0 <= t['start'] < t['end'] and (folder/'complete').is_file(), 'bad timer')
        args=t['args']
        require(args[-10:-1]=='--parts 4 --jobs 4 --nvcc-threads 1 --split-compile 1 --pin-hints'.split(),
                'wrong compiler controls')
        if i==1:
            command=args
        require(args==command, 'command changed')
        log=(folder/'build.log').read_text()
        require('Repeating' not in log and 'final checked' in log, 'retry or missing final audit')
        finish=''.join(re.findall(r'^Compiled part ([0-4])$',log,re.M))
        inputs = sums(folder/'input.sha256')
        driver, = [inputs.pop(k) for k in list(inputs) if Path(k).name=='warp-split.py']
        require(driver==DRIVERS[arm], 'unrecognized driver')
        objects = sums(folder/'object.sha256')
        host, = [v for k,v in objects.items() if Path(k).name=='standalone.o']
        fat = [v for k,v in sums(folder/'triple.sha256').items() if k.endswith('.fatbin')]
        require(len(fat)==3 and len(set(fat))==1, 'device mismatch')
        require(len(sums(folder/'elf.sha256'))==6, 'incomplete ELF list')
        parts=folder/'parts'
        assignments=b''.join(sha256((parts/f'part{n}.{suffix}').read_bytes()).digest()
                             for n in range(5) for suffix in ('inc','syms'))
        checks=dict(fixed_inputs=sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest(),
                    seed=inputs['hints.txt'], pins=sha256((folder/'pins').read_bytes()).hexdigest(),
                    assignments=sha256(assignments).hexdigest(), host_object=host,
                    device_image=fat[0], elf_list=sha256((folder/'elf.sha256').read_bytes()).hexdigest())
        trials.append(dict(trial=f'q{i}', arm=arm, wall_ns=t['end']-t['start'], submitted=SUBMIT[arm],
                           finished=finish, part_ns=[phase_ns(parts/f'p{n}.csv') for n in range(5)],
                           driver_sha256=driver, checks_sha256=fingerprint(checks)))
    result=dict(sha256=checks,trials=trials)
    score(result)
    return result


if __name__=='__main__':
    print(json.dumps(extract([Path(a) for a in sys.argv[1:]]), indent=2))
