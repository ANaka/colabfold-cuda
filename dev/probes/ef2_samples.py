#!/usr/bin/env python3
"""Exercise repeated and alternating shapes on one server per sampling mode.

Run python3 dev/probes/ef2_samples.py [--no-fp8] with cf-ef2 and ef2.1 weights.
Compare all five samples, the winner and both confidence files with sequential
sampling for the parallel lanes. Batched GEMMs can round differently, so
compare batched sampling with and without confidence batching. Check all
reported scores, including those of the four samples that did not win.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-fp8', action='store_true')
    args = parser.parse_args()
    msa = ROOT / 'fixtures/5caj-a.a3m'
    seq = msa.read_text().splitlines()[1]
    shapes = (1, 1, 2, 1)
    modes = [('sequential', (1, 2)), ('parallel', shapes),
             ('batch_ref', (1, 2)), ('batch', shapes)]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        scores = {}
        for mode, copies in modes:
            batch = root / (mode + '.txt')
            with batch.open('w') as f:
                for i, count in enumerate(copies):
                    out = root / f'{mode}{i}.pdb'
                    sequence = ':'.join([seq] * count)
                    alignment = ','.join([str(msa)] * count)
                    print(out, '--sequence=' + sequence, '--a3m=' + alignment, '--seed=0', file=f)
            cmd = [ROOT / 'cf-ef2', '--model=ef2.1', '--passes=21', '--samples=5', f'--batch={batch}']
            if args.no_fp8:
                cmd.append('--no-fp8')
            env = dict(os.environ, EF2_SAMPLE_LANES=str(int(mode == 'parallel')),
                       EF2_BATCH_SAMP=str(int(mode.startswith('batch'))),
                       EF2_BATCH_CONF=str(int(mode in ('parallel', 'batch'))))
            result = subprocess.run(cmd, env=env, cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            if result.returncode or re.search(r'\b(?:nan|inf)\b', result.stdout, re.I):
                raise SystemExit(result.stdout)
            lines = re.findall(r'sample [0-4]: mean pLDDT .*|best: sample [0-4]', result.stdout)
            if len(lines) != 6 * len(copies):
                raise SystemExit(f'{mode} missing sample scores or winner')
            scores[mode] = [lines[i:i+6] for i in range(0, len(lines), 6)]
        for baseline, candidate in [('sequential', 'parallel'), ('batch_ref', 'batch')]:
            for i, count in enumerate(shapes):
                if scores[baseline][count-1] != scores[candidate][i]:
                    raise SystemExit(f'{candidate} job {i}, {count*len(seq)} tokens, different scores or winner')
                src = f'{baseline}{count-1}'
                suffixes = ['.pdb', '_confidences.json', '_summary_confidences.json']
                suffixes.extend(f'_sample{k}.pdb' for k in range(5))
                for suffix in suffixes:
                    ref = (root / (src + suffix)).read_bytes()
                    trial = (root / (f'{candidate}{i}' + suffix)).read_bytes()
                    if not trial or re.search(rb'\b(?:nan|inf)\b', trial, re.I) or trial != ref:
                        raise SystemExit(f'{candidate} job {i}, {count*len(seq)} tokens, invalid or different {suffix}')
                print(f'{candidate} job {i}, {count*len(seq)} tokens, all {len(suffixes)} files match')


if __name__ == '__main__':
    main()
