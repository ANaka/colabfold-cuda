"""Replay the published stdout logs against byte-verified integer traces, CPU only."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import read


def reference(filler, turns=11):
    rows = bytearray()
    for r in range(1, 7):
        for phase, count, width, block in [('F', filler, 932, 32), ('H', 188*turns, 188, 16+2*r),
                                           ('L', 35156, 748, 17+2*r)]:
            rows.extend(b''.join(f'{r} {phase} {i%width+1} {block}\n'.encode() for i in range(count)))
    return bytes(rows)


def replay():
    here = Path(__file__).resolve().parent
    standard, nofill = reference(932), reference(0)
    n = wrong = stale = total = 0
    counts = Counter()
    prefix, *sections = (here/'transcripts.txt').read_bytes().split(b'=== ')
    read.require(not prefix and len(sections) == 16, 'expected 16 processes')
    for i, section in enumerate(sections):
        header, stdout = section.split(b'\n', 1)
        index, case, h_out, h_device, h_err = header.decode('ascii').split()
        read.require(int(index) == i and case in read.CASES, 'unexpected case')
        counts[case] += 1
        device = nofill if case == 'nofill' else standard
        data = {'stdout': stdout, 'stderr': b'', 'device.tsv': device}
        for key, digest in [('stdout', h_out), ('stderr', h_err), ('device.tsv', h_device)]:
            read.require(sha256(data[key]).hexdigest() == digest, f'{index} {key} checksum')
        out = {}
        read.parse(case, data, out)
        read.require(out['status'] in ('match', 'mismatch'), 'trace flagged')
        windows = out['windows']
        wrong += len(out['mismatch_rounds'])
        n += len(windows)
        stale += sum(row['earlier_round_labels'] for row in windows)
        total += sum(row['expected_total'] for row in windows)
        print(index, case, 'earlier labels', [row['earlier_round_labels'] for row in windows],
              'matching totals', sum(row['same_total'] for row in windows))
    read.require(counts == {case: 4 for case in read.CASES}, 'unbalanced process counts')
    print(wrong, 'of', n, 'windows with different counts by name')
    print(stale, 'earlier labels out of', total, 'expected launches')


if __name__ == '__main__':
    replay()
