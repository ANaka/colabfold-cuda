"""Compare raw CUDA 13.0 activity records against a verified device log. Python 3.9+."""
import argparse
from collections import Counter
from pathlib import Path

ROUNDS = 6
PHASES = [('H', 'headNode', 188, 11), ('L', 'bodyNode', 748, 47)]
N = sum(width * turns for _, _, width, turns in PHASES)
FIELDS = ('filler lifetime round rows mismatches old_width prior_tuple wrong_name '
          'wrong_grid count_distance overlaps block_x').split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule(r):
    for side, (phase, symbol, width, turns) in enumerate(PHASES):
        for _ in range(turns):
            for node in range(1, width + 1):
                yield phase, symbol, node, 16 + 2 * r + side


def windows(lines):
    require(len(lines) == 2 + 4 * ROUNDS, 'manifest length')
    v, version, fill, life, *params = lines[0].split()
    require((v, version) == ('V', '2') and fill in ('zero', 'one', 'two')
            and life in ('immediate', 'hold', 'all'), 'unexpected case')
    require(params == ['6', '188', '11', '748', '47'], 'unexpected loop dimensions')
    require(lines[-1] == f'D {ROUNDS} {ROUNDS * N} 0', 'count, incomplete run or drops')
    last = 0
    for r in range(1, ROUNDS + 1):
        begin, h, l, end = lines[4*r-3:4*r+1]
        b, n, lo = begin.split()
        e, m, hi, count = end.split()
        lo, hi = int(lo), int(hi)
        require((b, n, e, m, count) == ('B', str(r), 'E', str(r), str(N))
                and last < lo < hi, 'round markers')
        last = hi
        for line, (phase, _, width, turns) in zip([h, l], PHASES):
            words = line.split()
            require(words[:5] == ['G', str(r), phase, str(width), str(turns)] and len(words) == 9
                    and all(x.isdigit() for x in words[5:]), 'graph manifest')
        yield fill, life, r, lo, hi


def activities(lines):
    out = []
    for line in lines:
        fields = line.split()
        require(len(fields) == 17 and fields[0] == b'K', 'bad activity')
        a, b, *ids = map(int, fields[1:-1])
        require(0 < a < b and min(ids) >= 0, 'bad time or ID')
        out.append((a, b, (*ids, fields[-1].decode('ascii'))))
    require(len(out) == ROUNDS * N, 'incomplete trace')
    out.sort(key=lambda item: item[0])
    require(all(x[0] < y[0] for x, y in zip(out, out[1:])), 'ambiguous start order')
    require(len({t[:2] for _, _, t in out}) == 1, 'device or context changed')
    return out


def compare(chunk, r, earlier):
    """IDs do not enter the primary mismatch test. Prior means previously seen in place."""
    errors = old = prior = name_err = grid_err = 0
    previous_end = overlaps = 0
    seen = set()
    observed, expected, widths = Counter(), Counter(), Counter()
    require(len(chunk) == N, 'incomplete round')
    for (a, b, payload), (_, symbol, x, bx) in zip(chunk, schedule(r)):
        dev, ctx, stream, graph, node, corr, gx, gy, gz, block, by, bz, regs, name = payload
        require((gy, gz, by, bz) == (1, 1, 1, 1) and min(gx, block, regs) > 0, 'invalid shape')
        widths[block] += 1
        overlaps += a < previous_end
        previous_end = b
        observed[name, gx] += 1
        expected[symbol, x] += 1
        if (name, gx, block) == (symbol, x, bx):
            seen.add(payload)
        else:
            errors += 1
            name_err += name != symbol
            grid_err += gx != x
            old += 18 <= block < 16 + 2*r
            prior += payload in earlier
    earlier.update(seen)
    distance = sum((expected - observed).values())
    widths_text = ','.join(f'{k}={widths[k]}' for k in sorted(widths))
    return N, errors, old, prior, name_err, grid_err, distance, overlaps, widths_text


def check(manifest, device, kernels):
    ranges = list(windows(manifest.decode('ascii').splitlines()))
    expected = b''.join(f'{r} {p} {x}\n'.encode('ascii') for r in range(1, ROUNDS+1)
                        for p, _, x, _ in schedule(r))
    require(device == expected, 'device log differs from the full serial schedule')
    events = activities(kernels)
    earlier = set()
    summary = []
    for fill, life, r, lo, hi in ranges:
        chunk = events[(r-1)*N:r*N]
        require(all(lo <= a < b <= hi for a, b, _ in chunk), 'activity outside its round')
        summary.append((fill, life, r, *compare(chunk, r, earlier)))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directories', nargs='+', type=Path)
    args = ap.parse_args()
    result = []
    for folder in args.directories:
        with (folder/'kernels.tsv').open('rb') as kernels:
            result.extend(check((folder/'manifest').read_bytes(), (folder/'device.tsv').read_bytes(), kernels))
    print(*FIELDS, sep='\t')
    for row in result:
        print(*row, sep='\t')


if __name__ == '__main__':
    main()
