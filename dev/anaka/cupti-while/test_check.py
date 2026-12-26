"""Small CPU fixtures. Run with python3 -B test_check.py."""
import io
import unittest
import check


def fake(r):
    rows = []
    for i, (_, name, x, bx) in enumerate(check.schedule(r)):
        t = 1000 + 3*i
        rows.append((t, t+2, (0, 1, 13, 4, i, 0, x, 1, 1, bx, 1, 1, 24, name)))
    return rows


class TestCheck(unittest.TestCase):
    def test_prior_block_width(self):
        earlier = set()
        a = fake(1)
        b = fake(2)
        self.assertEqual(check.compare(a, 1, earlier)[1], 0)
        # Start and end are unchanged. Symbol and grid also happen to agree.
        b[2] = (*b[2][:2], a[2][2])
        self.assertEqual(check.compare(b, 2, earlier)[1:7], (1, 1, 1, 0, 0, 0))

    def test_count_cancellation(self):
        rows = fake(1)
        rows[0], rows[1] = (*rows[0][:2], rows[1][2]), (*rows[1][:2], rows[0][2])
        self.assertEqual(check.compare(rows, 1, set())[1:7], (2, 0, 0, 0, 2, 0))

    def test_bad_manifest(self):
        with self.assertRaises(ValueError):
            list(check.windows(['V 2 zero hold 6 188 11 748 47', 'D 6 223344 1']))

    def test_missing_activity(self):
        with self.assertRaises(ValueError):
            check.activities(io.BytesIO(b'K 1 2 0 3 4 5 6 0 1 1 1 18 1 1 24 headNode\n'))

    def test_wrong_device(self):
        lines = ['V 2 zero hold 6 188 11 748 47']
        for r in range(1, 7):
            lines.extend([f'B {r} {r*10}', f'G {r} H 188 11 3 4 5 6',
                          f'G {r} L 748 47 3 7 8 9', f'E {r} {r*10+9} 37224'])
        lines.append('D 6 223344 0')
        with self.assertRaisesRegex(ValueError, 'device log'):
            check.check('\n'.join(lines).encode(), b'1 H 1\n', io.BytesIO())


if __name__ == '__main__':
    unittest.main()
