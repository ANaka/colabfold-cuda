"""Host-only fixture tests. No CUDA or CUPTI code is run."""
from ctypes import CDLL, c_char_p, c_double, c_int, c_size_t, create_string_buffer
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
import read

HERE = Path(__file__).resolve().parent
format_row = CDLL(None).snprintf
format_row.argtypes = [c_char_p, c_size_t, c_char_p]
format_row.restype = c_int


def printf(fmt, *args):
    # Use the C runtime's own padding and decimal rounding for profiler text.
    buf = create_string_buffer(1024)
    n = format_row(buf, len(buf), fmt, *args)
    assert 0 <= n < len(buf)
    return buf.value


def sample(path, case='primary', change=''):
    filler = 0 if case == 'nofill' else 932
    out = bytearray(f'V 1 {case} 6 {filler} 188 11 748 47\nLIB 13000 130001 1 libcupti.so.13\n'.encode())
    device = bytearray()
    for r in range(1, 7):
        out.extend(f'B {r}\n'.encode())
        for phase, n, width, threads in (
            ('F', filler, 932, 32), ('H', 2068, 188, 16 + 2*r), ('L', 35156, 748, 17 + 2*r)
        ):
            device.extend(b''.join(f'{r} {phase} {i%width+1} {threads}\n'.encode() for i in range(n)))
        rows = {f'H{r}': (2068, 3521600), f'L{r}': (35156, 62220001)}
        if filler:
            rows[f'F{r}'] = (932, 1371500)
        partial = untimed = 0
        if r == 3:
            if change == 'stale':
                rows['L1'] = rows.pop('L3')
            if change == 'swap':
                rows['H3'], rows['L3'] = rows['L3'], rows['H3']
            if change == 'missing':
                del rows['F3']
            if change == 'partial':
                partial = 1
            if change == 'untimed':
                untimed = 42
            if change == 'empty':
                rows.clear()
        total = sum(d for n,d in rows.values())
        count = sum(n for n,d in rows.values())
        if rows:
            out.extend(printf(b'GPU kernel time %.1f ms over a %.1f ms span (%.0f%% busy):\n',
                              c_double(total/1e6), c_double(75.), c_double(100.*total/75e6)))
        else:
            out.extend(b'GPU kernel time 0.0 ms (coverage unavailable):\n')
        for name, (n, dur) in sorted(rows.items(), key=lambda x:-x[1][1]):
            out.extend(printf(b'  %8.2f ms %5.1f%% %7d  %s\n', c_double(dur/1e6),
                              c_double(100.*dur/total), c_int(n), c_char_p(name.encode())))
        out.extend(f'M {r} {len(rows)} {count-untimed} {untimed} {partial} {total}\n'.encode())
        for k, (n,d) in sorted(rows.items()):
            out.extend(f'N {r} {k} {n} {d}\n'.encode())
        out.extend(f'E {r} {37224+filler}\n'.encode())
    out.extend(f'D 6 {6*(37224+filler)}\n'.encode())
    (path/'stdout').write_bytes(out)
    (path/'stderr').write_bytes(b'')
    (path/'device.tsv').write_bytes(device)


class Reader(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def test_pinned_profiler_and_order(self):
        self.assertEqual(sha256((HERE.parents[3]/'af3/src/profile.cuh').read_bytes()).hexdigest(), read.HEADER_SHA256)
        src = (HERE/'graph.cu').read_text()
        self.assertEqual(src.count('#include "profile.cuh"'), 1)
        self.assertNotRegex(src, r'cuptiActivity|cuptiGet|prof::(?:enable|disable|flushAll|bufferCompleted)\(')
        self.assertNotIn('CUpti_ActivityKernel',src)
        expected = ['prof::init();','prof::Window trace;', 'trace.start();', 'submit(g[F]', 'submit(g[H]',
                    'submit(g[L]', 'g[H].dropExec();','trace.stop(40);','g[L].dropExec();','snapshot(r);']
        self.assertTrue(all(src.count(x)==1 for x in expected))
        self.assertEqual(sorted(expected, key=src.index), expected)

    def test_controls(self):
        for case in read.CASES:
            with self.subTest(case=case):
                sample(self.path,case)
                r=read.check(case,self.path)
                self.assertEqual(r['status'],'match',r.get('errors'))
                self.assertEqual(len(r['windows']),6)
                self.assertEqual(r['windows'][0]['expected_total'],37224 if case=='nofill' else 38156)
                self.assertEqual(r['raw']['stdout']['sha256'],sha256((self.path/'stdout').read_bytes()).hexdigest())

    def test_equal_total_stale_name(self):
        sample(self.path, change='stale')
        r=read.check('primary',self.path)
        self.assertEqual(r['status'],'mismatch')
        self.assertEqual(r['equal_total_mismatch_rounds'],[3])
        self.assertEqual(r['windows'][2]['earlier_round_labels'],35156)
        self.assertEqual(r['windows'][2]['extra'],{'L1':35156})
        self.assertEqual(r['windows'][2]['missing'],{'L3':35156})
        table=(self.path/'stdout').read_bytes().split(b'B 3\n')[1].split(b'M 3 ')[0]
        self.assertEqual(r['windows'][2]['table_sha256'],sha256(table).hexdigest())

    def test_equal_total_swap_and_missing_rows(self):
        for change in ['swap','missing']:
            sample(self.path,change=change)
            r=read.check('primary',self.path)
            self.assertEqual(r['status'],'mismatch')
            self.assertEqual(r['mismatch_rounds'],[3])
            self.assertEqual(r['windows'][2]['same_total'],change=='swap')

    def test_warning_handling(self):
        for change in ['empty','untimed','partial','stderr','unsupported']:
            sample(self.path,change=change)
            if change=='stderr':
                (self.path/'stderr').write_bytes(b'--profile: partial trace, CUPTI dropped 1 activity records\n')
            if change=='unsupported':
                out=self.path/'stdout'
                out.write_bytes(out.read_bytes().replace(b'130001 1 lib', b'130001 0 lib'))
            r=read.check('primary',self.path)
            self.assertEqual(r['status'],'flagged',r.get('errors'))
            self.assertTrue(r['diagnostics'])
            self.assertEqual(len(r['windows']),6)

    def test_corruption(self):
        sample(self.path)
        for name, old, new in (('stdout',b'  35156  L1',b'  35155  L1'),
                               ('stdout',b'  35156  L2',b'  35156  L1'),
                               ('stdout',b'62.22 ms',b'62.21 ms'),
                               ('stdout',b'N 3 F3',b'N 3 F2'),
                               ('stdout',b'B 2\n',b'B 3\n'),
                               ('device.tsv',b'2 H 12 20',b'2 H 13 20'),
                               ('device.tsv',b'6 L 747 29',b'6 L 747 30')):
            p=self.path/name
            original=p.read_bytes()
            data=original.replace(old,new,1)
            self.assertNotEqual(data,original)
            p.write_bytes(data)
            r=read.check('primary',self.path)
            self.assertEqual(r['status'],'invalid',old)
            self.assertEqual(r['raw'][name]['sha256'],sha256(data).hexdigest())
            p.write_bytes(original)
        self.assertEqual(read.check('linear',self.path)['status'],'invalid')
        (self.path/'stdout').unlink()
        r=read.check('primary',self.path)
        self.assertEqual(r['status'],'invalid')
        self.assertIn('device.tsv',r['raw'])


if __name__=='__main__':
    unittest.main()
