"""Recompute the paired microseconds from the 16-launch CUDA event intervals."""
import csv
import math
from pathlib import Path
from statistics import median
import struct

from price import cases, ORDER, ROLES, require


def read(samples):
    rows = iter(samples)
    for process in range(4):
        times = {}
        for n, case, direction in cases():
            if direction == 'load' and case.endswith('512'):
                continue
            for grid in (132, 396):
                modes = {k: [] for k in 'RGJ'}
                for row, order in enumerate(ORDER):
                    for pos, mode in enumerate(order):
                        *fields, value = next(rows)
                        key = [process, n, case, direction, grid, row, pos, mode]
                        require(fields == list(map(str, key)), 'missing or reordered sample')
                        ms, = struct.unpack('=f', struct.pack('=f', float(value)))
                        require(math.isfinite(ms) and ms > 0, 'event duration')
                        modes[mode].append(ms * 1000 / 16)
                for old in 'RG':
                    pairs = zip(modes[old], modes['J'])
                    times[n, grid, f'{case} {direction} {old}'] = median(a - b for a, b in pairs)
        yield times
    require(next(rows, None) is None, 'extra sample')


def main():
    with Path(__file__).with_name('samples.tsv').open(newline='') as f:
        lines = csv.reader(f, delimiter='\t')
        require(next(lines) == 'process n case dir grid row pos mode ms'.split(), 'header')
        runs = list(read(lines))
    for n, clock in ((200, 334), (400, 860)):
        threshold = 1000 * clock * (1 - 1 / 1.01) / 592
        print(f'{n} needs {threshold:.4f} us per triplet')
        for grid in (132, 396):
            sums = [sum(t[n, grid, k] for roles in ROLES.values() for k in roles) for t in runs]
            values = ' '.join(f'{s:+.4f}' for s in sums)
            print(f'  {grid} blocks: {values}   median {median(sums):+.4f} us')


if __name__ == '__main__':
    main()
