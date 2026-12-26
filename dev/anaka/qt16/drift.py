"""Post-hoc first-vs-last quartets. The timing decisions use all rounds."""
import runpy
from pathlib import Path
from statistics import median

if not __debug__:
    raise RuntimeError("Enable assertions")

HERE = Path(__file__).resolve().parent
decode = runpy.run_path(str(HERE / 'replay.py'))['decode']


def window(run, pre, rounds):
    # Read reference times alongside both the grouped kernel and the recapture.
    # Each round contributes one ABBA/BAAB quartet for each pairing.
    paired = [run[pre, 1, r] for r in rounds]
    null = [run[pre, 2, r] for r in rounds]
    assert len(paired) == len(null) == 4
    for rows in (paired, null):
        assert [x[4] for x in rows].count('ABBA') == 2
    return (median(x[0] for x in paired), median(x[0] for x in null),
            median(x[1] for x in paired), median(x[3] for x in paired))


def read_group(files):
    assert len(files) == 4 and len(set(files)) == 4
    samples = []
    for index, path in enumerate(files):
        reference, run = decode(path.read_text('ascii'), int(index in (1, 2)))
        assert reference[1] == (('06e10ead0d8e2ce5', 'd34d3db1c522ece5'),)
        for pre in (0, 1):
            start = window(run, pre, range(4))
            end = window(run, pre, range(8, 12))
            delta = [100 * (end[k]/start[k] - 1) for k in range(3)]
            samples.append((*delta, 100 * (end[3] - start[3])))
    return samples


def summarize(label, rows):
    print(label, len(rows), 'process and prefetch combinations')
    for i, metric in enumerate(('reference %', 'reference paired to recapture %',
                                'grouped %', 'gain change in percentage points')):
        col = [r[i] for r in rows]
        print(f'  {metric:<34} median {float(median(col)):+6.2f}, '
              f'range {float(min(col)):+6.2f} to {float(max(col)):+6.2f}, '
              f'{sum(t>0 for t in col)}/{len(col)} positive')


def main():
    for label, folder in [('A', 'raw'), ('B', 'repeat')]:
        summarize(label + ', five maps', read_group([HERE/folder/f'{i}.txt' for i in range(4)]))
    folder = HERE.parent/'four16/raw'
    for variant, order in [('five', (0, 3, 5, 6)), ('four', (1, 2, 4, 7))]:
        summarize(f'C, {variant} maps', read_group(
            [folder/f'{i:02d}-{variant}.txt' for i in order]))


if __name__ == '__main__':
    main()
