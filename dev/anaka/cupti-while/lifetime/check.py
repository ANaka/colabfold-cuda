"""Offline fixtures. No CUDA, driver, compiler, or network is invoked."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import json
import re
import runpy
import tarfile
import unittest

HERE = Path(__file__).resolve().parent
host = runpy.run_path(str(HERE/'run.py'))
read = runpy.run_path(str(HERE/'read.py'))
DEVICE = read['reference']()
sha = read['digest']


def simulate(arm):
    # Model the actual allocate/release sequence with sets of creation rounds.
    h,l = set(),set()
    bits = lambda group:sum(2**n for n in group)
    for j in range(6):
        h.add(j)
        l.add(j)
        peak = len(h)*188 + len(l)*748
        if arm in ('A','L'):
            h.remove(j)
        before = (bits(h),bits(l))
        if arm in ('A','H'):
            l.remove(j)
        if arm=='R' and j:
            h.remove(j-1)
            l.remove(j-1)
        yield before+(bits(h),bits(l)), peak


def fake(arm, stale):
    mask = {'A':0, 'C':48, 'H':16, 'L':32, 'R':48}[arm]
    out = [f'V 3 {arm} 6 932 188 11 748 47', 'LIB 13000 130001 1 /mock.so',
           'ENV 13000 13050 130001']
    states = list(simulate(arm))
    for i in range(1,7):
        counts = {f'F{i}':932, f'H{i}':2068, f'L{i}':35156}
        if stale and i > 2:
            if i <= 4:
                counts[f'L{i-1}'] = 2235
                counts[f'L{i}'] -= 2235
            else:
                for name in 'HL':
                    counts[name+'1'] = counts.pop(name+str(i))
        # 1 us per logged launch, all duration totals and printed rows agree.
        out += [f'B {i}', 'GPU kernel time 38.2 ms over a 76.3 ms span (50% busy):']
        for name,n in sorted(counts.items(),key=lambda x:-x[1]):
            out.append(f'  {n/1000:8.2f} ms {n*100/38156:5.1f}% {n:7d}  {name}')
        out.append(f'M {i} {len(counts)} 38156 0 0 38156000')
        out.extend(f'N {i} {name} {n} {1000*n}' for name,n in counts.items())
        out += [f'R {i} {mask}',f'S {i} ' + ' '.join(map(str,states[i-1][0])),f'E {i} 38156']
    return '\n'.join(out+['D 6 228936',''])


def archive(path, stale='AHL', count=20, defect=None):
    meta = dict(schema=1, status='complete' if count==20 else 'control-stop',
                device=dict(name='NVIDIA H100 80GB HBM3',cc='9.0',driver='620.70.10',power='700 W',card='0'*64),
                binary='1'*64, provider=dict(path='/mock.so',sha256=host['CUPTI']), rows=[])
    with tarfile.open(path,'w:gz',compresslevel=1) as ar:
        def add(name, data):
            item = tarfile.TarInfo(name)
            item.size = len(data)
            ar.addfile(item, BytesIO(data))
        for j,arm in enumerate(host['ORDER'][:count]):
            key = f'{j:02d}-{arm}'
            files = {'device.tsv':DEVICE, 'stdout':fake(arm, arm in stale).encode(), 'stderr':b''}
            if defect and j==0:
                files[defect] = b'corrupt\n'
            meta['rows'].append(dict(key=key,rc=0,files={k:sha(v) for k,v in files.items()}))
            for name, data in files.items():
                add(key+'/'+name, data)
        add('summary.json', json.dumps(meta).encode())


class Check(unittest.TestCase):
    def test_protocol(self):
        plan = (HERE/'README.md').read_text()
        self.assertEqual(''.join(re.findall(r'run \*\*([ACHLR ]+)\*\*',plan)).replace(' ',''),host['ORDER'])
        self.assertEqual(list(host['ORDER']), read['ORDER'])
        self.assertEqual(sha(DEVICE),host['DEVICE'])
        header = HERE/'../../../../af3/src/profile.cuh'
        pin = '5708827b1c9f58187d6e1069a2eea0b28950a5ca5e45249db0e0db3aad4f0be5'
        self.assertIn(pin+'  profile.cuh', (HERE/'build.sh').read_text())
        if header.is_file():
            self.assertEqual(sha(header.read_bytes()),pin)
        self.assertEqual(sha((HERE/'graph.cu').read_bytes()),
                         'ed1653b3e8e3ec1ee718d954d4985b84d3be6512d0df1cbfde8b185e22177ec4')

    def test_lifetimes(self):
        for arm,nodes in dict(A=936,C=5616,H=1876,L=4676,R=1872).items():
            states,peaks=zip(*simulate(arm))
            self.assertEqual(max(peaks),nodes)
            self.assertEqual(states, tuple(read['lifetimes'](arm,r) for r in range(1,7)))
        self.assertEqual(read['lifetimes']('R',6),(48,48,32,32))

    def test_gate(self):
        for stale in (True,False):
            self.assertEqual(host['control'](fake('A',stale),'A'),stale)
            self.assertEqual(host['control'](fake('C',stale),'C'),not stale)

    def test_exhibit(self):
        exhibit = runpy.run_path(str(HERE/'exhibit.py'))
        archive = (HERE/'h100.json').read_bytes()
        self.assertEqual(sha(archive),exhibit['PINS']['h100.json'])
        for defect in ('digest','order','release'):
            data = json.loads(archive)
            rows = data['metadata']['rows']
            if defect=='order':
                rows[0],rows[1] = rows[1],rows[0]
            elif defect=='digest':
                rows[0]['files']['device.tsv'] = '0'*64
            else:
                # Keep the altered log and checksum consistent. The live set must fail.
                text = data['stdout']['06-R'].replace('S 3 6 6 4 4','S 3 6 6 6 6')
                data['stdout']['06-R'] = text
                rows[6]['files']['stdout'] = sha(text.encode('ascii'))
            with self.assertRaises(ValueError):
                exhibit['replay'](data)

    def test_bad_transcripts(self):
        text = fake('R',False)
        for before,after in [('R 2 48','R 2 63'),('38156 0 0','38156 0 1'),
                             ('S 2 3 3 2 2','S 2 2 2 2 2'),('S 6 48 48 32 32','S 6 48 48 32 48'),
                             ('LIB 13000','LIB 12040'),('35156  L1','35157  L1'),
                             ('932000','932001'),('N 1 H1','N 1 H2'),('N 1 H1','N 1 F1'),
                             ('D 6 228936',''),('ENV 13000 13050 130001','ENV 13000 13000 24')]:
            self.assertIn(before,text)
            with self.assertRaises(ValueError):
                read['transcript'](text.replace(before,after,1),'R')
        with self.assertRaises(ValueError):
            read['transcript'](text.split('busy):')[0]+'busy):','R')

    def test_decisions(self):
        for stale,expected in [('A','rolling'), ('AHL','rolling'),('AR','H-only'), ('ARL','H-only'),
                               ('ARH','L-only'),('ARHL','stop-retain-C')]:
            cases = [dict(arm=a,earlier=[int(a in stale)],matched=a not in stale) for a in read['ORDER']]
            self.assertEqual(read['verdict'](cases),expected)
        cases[-4]['matched'] = True
        cases[-4]['earlier'] = [0]
        self.assertEqual(read['verdict'](cases),'inconclusive-controls')

    def test_archives(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            p = Path(tmp)/'test.tar.gz'
            archive(p)
            report = read['replay'](p)
            self.assertEqual(report['decision'],'rolling')
            self.assertEqual(report['exact_windows'],dict(A=8,C=24,H=8,L=8,R=24))
            self.assertEqual(report['processes'][4]['first_failure'],3)
            self.assertEqual(report['processes'][4]['late_failures'],[5,6])
            self.assertEqual(report['device_rows'],4578720)
            self.assertTrue(report['processes'][0]['prior_vector_match'])
            archive(p,stale='',count=4)
            self.assertEqual(read['replay'](p)['decision'],'inconclusive-controls')
            for defect in ('stderr','device.tsv',None):
                archive(p,count=4,defect=defect)
                with self.assertRaises(ValueError):
                    read['replay'](p)

    def test_missing_provider(self):
        def unavailable(args, **kw):
            kw['stderr'].write(b'--profile needs CUPTI (libcupti.so.13)\n')
            return mock.Mock(returncode=1)
        with TemporaryDirectory(dir=HERE) as tmp, mock.patch.dict(host['collect'].__globals__, {
                'gpu':lambda: {}, 'environment':lambda: {}, 'shutil':mock.Mock(),
                'subprocess':mock.Mock(run=unavailable)}):
            summary = {'rows':[]}
            status = host['collect'](HERE/'graph.cu',Path(tmp),summary)
            self.assertEqual(status,'unavailable')
            self.assertEqual(len(summary['rows']),1)


if __name__ == '__main__':
    unittest.main()
