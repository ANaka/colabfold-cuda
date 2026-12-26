"""No CUDA or provider dependency. Synthetic inputs and a fake process runner only."""
from collections import Counter
import io
import unittest
from unittest.mock import patch

import check
import matrix


def small_schedule(r):
    for side, phase in enumerate(('H', 'L')):
        for x in range(1, 4 + side):
            yield phase, ('headNode', 'bodyNode')[side], x, 16 + 2*r + side


def fixture(f='one', l='after', arm='window'):
    lines = [f'V 3 {f} {l} {arm} 6 188 11 748 47']
    device, activity = [], []
    for r in range(1, 7):
        start = r * 100
        lines += [f'B {r} {start}', f'G {r} H 188 11 13 1 2 3', f'G {r} L 748 47 13 4 5 6']
        for i, (ph, name, x, block) in enumerate(small_schedule(r)):
            t = start + 5*i + 1
            device.append(f'{r} {ph} {x}')
            activity.append(f'K {t} {t+3} 0 1 22 6 {x} 0 {x} 1 1 {block} 1 1 24 {name}')
        state = f'{r} {r}' if arm == 'window' else f'1 {int(r == 6)}'
        lines += [f'E {r} {start+40} 7', f'W {r} {state}']
    lines.append('D 6 42 0')
    return tuple(('\n'.join(rows)+'\n').encode() for rows in (lines, device, activity[::-1]))


def read(parts):
    m, d, k = parts
    return [dict(zip(check.FIELDS, row)) for row in check.check(m, d, io.BytesIO(k))]


class FullSize(unittest.TestCase):
    def test_injected_last_round(self):
        # Preserve every name, grid and timestamp but use R1 block widths in R6.
        lines = ['V 3 one after window 6 188 11 748 47']
        device, records = io.BytesIO(), io.BytesIO()
        for r in range(1, 7):
            lo = 1_700_000_000_000_000_000 + r*2_000_000
            lines.extend((f'B {r} {lo}', f'G {r} H 188 11 13 1 2 3', f'G {r} L 748 47 13 4 5 6'))
            for i, (p, name, x, bx) in enumerate(check.schedule(r)):
                t = lo+10*i+1
                device.write(f'{r} {p} {x}\n'.encode())
                if r == 6:
                    bx -= 10
                records.write(f'K {t} {t+8} 0 1 12 3 {x} 0 {x} 1 1 {bx} 1 1 24 {name}\n'.encode())
            lines.extend((f'E {r} {t+20} {i+1}', f'W {r} {r} {r}'))
        lines.append('D 6 223344 0')
        records.seek(0)
        rows = check.check(('\n'.join(lines)+'\n').encode(), device.getvalue(), records)
        self.assertEqual(sum(row[4] for row in rows), 223344)
        self.assertEqual([row[5] for row in rows], [0]*5+[37224])
        self.assertEqual(rows[-1][6:13], (37224, 37224, 0, 0, 0, 0, 37224))


class Test(unittest.TestCase):
    def setUp(self):
        tiny = patch.multiple(check, N=7, schedule=small_schedule)
        tiny.start()
        self.addCleanup(tiny.stop)

    def test_pins_and_order(self):
        original = (matrix.HERE.parent/'graph.cu').read_bytes()
        src = (matrix.HERE/'graph.cu').read_bytes()
        self.assertEqual(matrix.digest(src), matrix.SOURCE)
        self.assertEqual(matrix.digest(original), '77033d242b31eef9a31c120588150c03e121f1cad56eeb31ea32fd08ae2cbea5')
        self.assertEqual(original.split(b'void drain()')[0], src.split(b'// Same synchronization')[0])
        for first, last in ((b'Graph submitFiller', b'int main('), (b'void startRegion', b'void finishRegion')):
            self.assertEqual(original.split(first)[1].split(last)[0], src.split(first)[1].split(last)[0])
        self.assertEqual(len(matrix.CASES), 24)
        self.assertEqual(matrix.CASES, matrix.CASES[::-1])
        order = Counter()
        for cell in matrix.CELLS:
            sequence = tuple(x[2] for x in matrix.CASES if x[:2] == cell)
            order[sequence] += 1
        self.assertEqual(order, {('steady', 'window', 'window', 'steady'): 3,
                                 ('window', 'steady', 'steady', 'window'): 3})

    def test_sorted_and_prior(self):
        for a in matrix.ARMS:
            rows = read(fixture(arm=a))
            self.assertEqual([x['mismatches'] for x in rows], [0] * 6)
        m, d, k = fixture()
        k = k.replace(b'K 201 204 0 1 22 6 1 0 1 1 1 20 ', b'K 201 204 0 1 22 6 1 0 1 1 1 18 ')
        r = read((m, d, k))[1]
        self.assertEqual((r['mismatches'], r['old_width'], r['prior_tuple'], r['outside_round_width']), (1, 1, 1, 1))
        self.assertEqual((r['wrong_name'], r['wrong_grid'], r['count_distance']), (0, 0, 0))

    def test_invalid(self):
        m, d, k = fixture()
        for before, after in ((b'W 2 2 2', b'W 2 1 0'), (b'G 2 H 188 11 13', b'G 2 H 188 11 23'),
                              (b'V 3', b'V 2'), (b'D 6 42 0', b'D 6 42 1'), (b'E 1 140', b'E 1 130')):
            with self.assertRaises(ValueError):
                read((m.replace(before, after), d, k))
        for bad in (k[50:], k + k, k.replace(b'K 106 ', b'K 101 '), k.replace(b'K 106 109', b'K 102 104'),
                    k.replace(b'K 101 104 0 1 ', b'K 101 104 0 7 ')):
            with self.assertRaises(ValueError):
                read((m, d, bad))
        with self.assertRaises(ValueError):
            read((m, d[6:], k))


if __name__ == "__main__":
    unittest.main()
