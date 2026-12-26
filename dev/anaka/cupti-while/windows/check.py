"""CPU-only V3 activity window checker, adapted from cupti-while/check.py."""
import argparse
from collections import Counter
from pathlib import Path

ROUNDS = 6
PHASES = [('H', 'headNode', 188, 11), ('L', 'bodyNode', 748, 47)]
N = sum(width * turns for _, _, width, turns in PHASES)
FIELDS = ('filler lifetime tracing round rows mismatches old_width prior_tuple wrong_name '
          'wrong_grid count_distance overlaps outside_round_width block_x').split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule(r):
    for side, (phase, symbol, width, turns) in enumerate(PHASES):
        for _ in range(turns):
            for node in range(1, width + 1):
                yield phase, symbol, node, 16 + 2 * r + side


def windows(lines):
    require(len(lines) == 2 + 5 * ROUNDS, 'manifest length')
    v, version, fill, life, tracing, *params = lines[0].split()
    require((v, version) == ('V', '3') and fill in ('zero', 'one', 'two')
            and life in ('immediate', 'hold', 'after', 'all') and tracing in ('steady', 'window'),
            'unexpected case')
    require(params == ['6', '188', '11', '748', '47'], 'unexpected loop dimensions')
    require(lines[-1] == f'D {ROUNDS} {ROUNDS * N} 0', 'count, incomplete run or drops')
    last, launches = 0, set()
    for r in range(1, ROUNDS + 1):
        begin, h, l, end, state = lines[5*r-4:5*r+1]
        opened, closed = (r, r) if tracing == 'window' else (1, int(r == ROUNDS))
        require(state == f'W {r} {opened} {closed}', 'window transition count')
        b, n, lo = begin.split()
        e, m, hi, count = end.split()
        lo, hi = int(lo), int(hi)
        require((b, n, e, m, count) == ('B', str(r), 'E', str(r), str(N))
                and last < lo < hi < 2**64, 'round markers')
        last = hi
        for line, (phase, _, width, turns) in zip([h, l], PHASES):
            words = line.split()
            require(words[:5] == ['G', str(r), phase, str(width), str(turns)] and len(words) == 9
                    and all(x.isdigit() and int(x) < 2**32 for x in words[5:]), 'graph manifest')
            launches.add(int(words[5]))
            require(len(launches) == 1, 'launch stream changed')
        yield fill, life, tracing, r, lo, hi


def activities(lines):
    out = []
    for line in lines:
        fields = line.split()
        require(len(fields) == 17 and fields[0] == b'K', 'bad activity')
        a, b, *ids = map(int, fields[1:-1])
        require(0 < a < b < 2**64 and min(ids) >= 0 and max(ids) < 2**64, 'bad time or ID')
        out.append((a, b, (*ids, fields[-1].decode('ascii'))))
        require(len(out) <= ROUNDS * N, 'extra activities')
    require(len(out) == ROUNDS * N, 'incomplete trace')
    out.sort(key=lambda item: item[0])
    require(all(x[0] < y[0] for x, y in zip(out, out[1:])), 'ambiguous start order')
    require(all(x[1] < y[1] for x, y in zip(out, out[1:])), 'ambiguous end order')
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
    outside = sum(n for block, n in widths.items() if block not in (16 + 2*r, 17 + 2*r))
    return N, errors, old, prior, name_err, grid_err, distance, overlaps, outside, widths_text


def check(manifest, device, kernels):
    ranges = list(windows(manifest.decode('ascii').splitlines()))
    expected = b''.join(f'{r} {p} {x}\n'.encode('ascii') for r in range(1, ROUNDS+1)
                        for p, _, x, _ in schedule(r))
    require(device == expected, 'device log differs from the full serial schedule')
    events = activities(kernels)
    earlier = set()
    summary = []
    for fill, life, tracing, r, lo, hi in ranges:
        chunk = events[(r-1)*N:r*N]
        require(all(lo <= a < b <= hi for a, b, _ in chunk), 'activity outside its round')
        summary.append((fill, life, tracing, r, *compare(chunk, r, earlier)))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directories', nargs='+', type=Path)
    args = ap.parse_args()
    result = []
    for i, folder in enumerate(args.directories):
        require(not (folder/'stderr').exists() or not (folder/'stderr').read_bytes(), 'nonempty stderr')
        with (folder/'kernels.tsv').open('rb') as kernels:
            rows = check((folder/'manifest').read_bytes(), (folder/'device.tsv').read_bytes(), kernels)
            result.extend((i, *row) for row in rows)
    print('case', *FIELDS, sep='\t')
    for row in result:
        print(*row, sep='\t')


if __name__ == '__main__':
    main()
