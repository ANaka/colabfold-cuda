"""Replay the archived stdout tables and CUDA release records using Python only."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import read

PINS = {
    'graph.cu': 'ed1653b3e8e3ec1ee718d954d4985b84d3be6512d0df1cbfde8b185e22177ec4',
    'run.py': '482142c3f3deba34296a732d5e4af9cdcf0e1f294599ab38606a6e862e6c062e',
    'read.py': '0be65a603f6dfdade4b83dca7e765c175885269a01c5d8d8db1bbc0ebbdafc23',
    'h100.json': '1eb54b150f08df476fc21eda19fabc78ff618cc425e86e9ba7cd951e6c467cb9',
}


def released_labels(windows):
    """Post hoc summary of earlier names versus observed H/L handles at stop."""
    counts = Counter()
    for w in windows:
        for name, n in w['excess'].items():
            phase, source = name[0], int(name[1])
            if source < w['round']:
                counts[phase] += n
                if phase in 'HL' and w['handles']['HL'.index(phase)] & (1 << (source-1)):
                    counts['live'] += n
    return counts


def replay(data):
    meta, output = data['metadata'], data['stdout']
    read.require(meta['schema']==1 and meta['status']=='complete' and
                 len(meta['rows'])==len(output)==20, 'incomplete evidence')
    read.require(meta['device']==dict(name='NVIDIA H100 80GB HBM3', cc='9.0',
                driver='620.70.10', power='700.00 W'), 'unexpected GPU')
    read.require(meta['provider']['sha256']==read.PROVIDER and
                 meta['binary']=='141957f250f68544b858909970319cdf795f86c0571beb4a97f9bb972da0c596',
                 'provider or executable changed')
    expected_device = read.digest(read.reference())
    results, summary = [], defaultdict(Counter)
    exact = Counter()
    for i,row in enumerate(meta['rows']):
        arm = read.ORDER[i]
        key = f'{i:02d}-{arm}'
        text = output[key]
        hashes = {'stdout':read.digest(text.encode('ascii')), 'stderr':read.digest(b''),
                  'device.tsv':expected_device}
        read.require(row==dict(key=key,rc=0,files=hashes), f'{key} order, exit or checksum')
        env, windows = read.transcript(text,arm)
        read.require(env[2]==meta['provider']['path'], f'{key} library path')
        vector = tuple(w['earlier'] for w in windows)
        good = sum(not w['missing'] and not w['excess'] for w in windows)
        exact[arm] += good
        results.append(dict(arm=arm,earlier=vector,matched=good==6))
        counts = released_labels(windows)
        summary[arm][vector,counts['H'],counts['L'],counts['live']] += 1
    decision = read.verdict(results)
    print('Arm | exact windows | processes | earlier by window | total | old H | old L | live H/L')
    for arm in 'ACHLR':
        for (vector,h,l,live),n in summary[arm].items():
            print(arm, f'{exact[arm]}/24', n, vector, sum(vector), h, l, live, sep=' | ')
    print('Decision',decision)
    return decision


if __name__=='__main__':
    for name,pin in PINS.items():
        read.require(sha256((HERE/name).read_bytes()).hexdigest()==pin, f'{name} checksum')
    replay(json.loads((HERE/'h100.json').read_bytes()))
