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


def fake(arm, stale):
    mask = {'A':0, 'B':6, 'C':48, 'D':54, 'E':63}[arm]
    out = [f'V 2 {arm} 6 932 188 11 748 47', 'LIB 13000 130001 1 /mock.so',
           'ENV 13000 13000 130001']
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
        out += [f'R {i} {mask}', f'E {i} 38156']
    return '\n'.join(out+['D 6 228936',''])


def archive(path, stale='AC', count=20, defect=None):
    meta = dict(schema=1, status='complete' if count==20 else 'control-stop',
                device=dict(name='mock',cc='9.0',driver='x',power='x',card='0'*64),
                binary='1'*64, provider=dict(path='/mock.so',sha256='2'*64), rows=[])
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
        self.assertEqual(''.join(re.findall(r'run ([A-E ]+)',plan)).replace(' ',''),host['ORDER'])
        self.assertEqual(list(host['ORDER']), read['ORDER'])
        self.assertEqual(sha(DEVICE),host['DEVICE'])
        self.assertEqual(sha((HERE.parents[3]/'af3/src/profile.cuh').read_bytes()),
                         '5708827b1c9f58187d6e1069a2eea0b28950a5ca5e45249db0e0db3aad4f0be5')

    def test_gate(self):
        for stale in (True,False):
            self.assertEqual(host['control'](fake('A',stale),'A'),stale)
            self.assertEqual(host['control'](fake('E',stale),'E'),not stale)

    def test_bad_transcripts(self):
        text = fake('D',False)
        for before,after in [('R 2 54','R 2 63'),('38156 0 0','38156 0 1'),
                             ('LIB 13000','LIB 12040'),('35156  L1','35157  L1'),
                             ('932000','932001'),('N 1 H1','N 1 H2'),('N 1 H1','N 1 F1'),
                             ('D 6 228936',''),('ENV 13000 13000 130001','ENV 13000 13000 24')]:
            self.assertIn(before,text)
            with self.assertRaises(ValueError):
                read['transcript'](text.replace(before,after,1),'D')
        with self.assertRaises(ValueError):
            read['transcript'](text.split('busy):')[0]+'busy):','D')

    def test_decisions(self):
        for stale,expected in [('A','single-handle-candidate-BC'), ('AB','single-handle-candidate-C'),
                               ('ABC','both-conditional-handles-only'),('AD','stop-conditional-retention-failed')]:
            cases = [dict(arm=a,earlier=[int(a in stale)],matched=a not in stale) for a in read['ORDER']]
            self.assertEqual(read['verdict'](cases),expected)

    def test_archives(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            p = Path(tmp)/'test.tar.gz'
            archive(p)
            report = read['replay'](p)
            self.assertEqual(report['decision'],'single-handle-candidate-B')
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
