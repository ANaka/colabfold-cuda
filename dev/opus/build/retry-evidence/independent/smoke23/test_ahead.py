"""Offline differential tests for the synthetic retry scheduler. Trusted scripts only.
python3 -IBS -W error test_ahead.py CANDIDATE/verify-split.py PARENT/verify-split.py
"""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
from threading import current_thread, Event
from types import SimpleNamespace as NS
import unittest

HERE = Path(__file__).resolve().parent
CU = 'af3/src/af3.cu'
CASES = {'same-name': (8,), 'one-side': (8, 9), 'two-sides': (8, 10)}
DURING = dict(zip(('new-kernel', 'same-name-settled', 'one-side-settled'), CASES))
ORDER = ['new-kernel', 'fresh-plain', 'fresh-text', 'fresh-family']
ORDER += [x for label in CASES for x in (label, label+'-settled')]


def extract(path):
    data = Path(path).read_bytes()
    print(path, hashlib.sha256(data).hexdigest(), flush=True)
    m = ast.parse(data, filename=path)
    m.body = [n for n in m.body if isinstance(n, ast.FunctionDef) and n.name in {'call', 'finish_check', 'test'}]
    test = next(n for n in m.body if n.name == 'test')
    scope = next(n for n in test.body if isinstance(n, ast.With))
    test.body = test.body[test.body.index(scope)-2:]
    b = scope.body
    def at(prefix):
        return next(i for i, n in enumerate(b) if ast.unparse(n).startswith(prefix))
    # Keep setup, real private fixture copy, adjacent joins, flags and the entire
    # new-kernel, family and retry section. Supply surrogate base artifacts.
    start = at('def overlap(') if any(isinstance(n, ast.FunctionDef) and n.name == 'overlap' for n in b) else at('fast = ')
    scope.body = (b[:at(('for flag, value', 'for (flag, value)'))] + b[at('if parallel:'):at('print(call(')]
                  + ast.parse('hints, exported = prepare(tmp, base, code)').body
                  + b[at('print(finish_check(cluster,'):at('pins = ')]
                  + b[start:at('same = ')] + b[at('print(finish_check(rename,'):at('constants = ')])
    return compile(m, path, 'exec')


def snapshot(src):
    return {p.relative_to(src): p.read_bytes() for p in src.rglob('*') if p.is_file()}


class Probe:
    def __init__(self, script, parallel, *, bad=(), stop='', late=False, corrupt=''):
        self.ahead = script is candidate and parallel
        self.owner = current_thread()
        self.bad, self.stop, self.late, self.corrupt = bad, stop, late, corrupt
        self.output_order = []
        class Captured(io.StringIO):
            def write(stream, value):
                assert current_thread() is self.owner
                self.output_order.append(value)
                return super().write(value)
        self.out, self.err = Captured(), Captured()
        self.workers, self.futures, self.errors, self.calls = [], [], [], {}
        self.replay, self.checked, self.trace, self.logs = [], [], [], []
        self.start = {k:Event() for k in CASES}
        self.release = {k:Event() for k in CASES}
        ns = dict(Path=Path, nullcontext=nullcontext, re=re, shutil=shutil, print=self.emit,
                  sys=NS(executable='python', stderr=self.err, stdout=self.out), json=json,
                  sp=NS(run=self.run, check_output=self.review), here=Path('tools'), script=Path('split.py'),
                  tempfile=NS(TemporaryFile=self.log, TemporaryDirectory=self.root), ThreadPoolExecutor=self.pool,
                  check_header_order=lambda path:None, check_scan=lambda path:None,
                  runpy=NS(run_path=lambda path:dict(pins=dict(registered=None))),
                  check_cluster_relink=self.previous, check_overlap_names=self.previous,
                  prepare=self.prepare, instructions=self.inspect)
        exec(script, ns)
        self.exc = None
        try:
            ns['test'](parallel=parallel)
        except BaseException as exc:
            self.exc = exc
        if self.errors:
            raise self.errors[0]
        assert not self.tmp.exists() and all(f.closed for f in self.logs)
        assert len(self.logs) == int(parallel)
        assert all(f.done() for f in self.futures)
        assert self.trace[-1] == 'cleanup'

    def emit(self, *args, file=None):
        assert current_thread() == self.owner or file in self.logs
        print(*args, file=self.out if file is None else file)

    def log(self, **kwargs):
        f = tempfile.TemporaryFile(dir=HERE, **kwargs)
        self.logs.append(f)
        return f

    @contextmanager
    def root(self, prefix):
        with tempfile.TemporaryDirectory(prefix=prefix, dir=HERE) as name:
            self.tmp = Path(name)
            self.src = self.tmp/'input'
            try:
                yield name
            finally:
                self.trace.append('cleanup')
                assert all(not t.is_alive() for t in self.workers)
                assert all(not f.closed for f in self.logs)

    @contextmanager
    def pool(self, max_workers):
        assert max_workers == 1
        probe = self
        class Pool(ThreadPoolExecutor):
            def submit(pool, fn, *args):
                assert all(f.done() for f in probe.futures)
                def wrapper():
                    probe.workers.append(current_thread())
                    try:
                        return fn(*args)
                    except AssertionError as exc:
                        probe.errors.append(exc)
                        raise
                    finally:
                        if not probe.tmp.exists() or probe.logs[0].closed:
                            probe.errors.append('cleanup before worker exit')
                future = super().submit(wrapper)
                probe.futures.append(future)
                return future
        with Pool(max_workers=max_workers) as pool:
            try:
                yield pool
            finally:
                self.trace.append('shutdown')
                for gate in self.release.values():
                    gate.set()

    def previous(self, root, src, arg, log=None):
        # Deliberately leave the private input dirty, as the rename test does.
        if arg is None:
            (src/CU).write_text('stale')
            if log:
                print('prior warning', file=log)
        return 'prior check'

    def prepare(self, tmp, base, code):
        self.original = snapshot(self.src)
        self.code = code
        (base/'.sp').mkdir(parents=True)
        for i in range(3):
            for ext in ('inc','syms'):
                (base/f'.sp/part{i}.{ext}').write_text('original')
        return tmp/'hints', b'export'

    def review(self, argv):
        assert current_thread() == self.owner
        if argv[-1] == 'report':
            return b'{"no_direct_marker":["demoILi12E"]}'
        return b'export'

    def inspect(self, path, count=12):
        assert current_thread() == self.owner
        self.checked.append(path.name)
        return count + int(self.corrupt == 'listing-'+path.name)

    def run(self, argv, *, text, capture_output):
        assert text and capture_output and argv[:3] == ['python','-B','split.py']
        args = argv[3:]
        if args[0] == '--replay':
            assert current_thread() == self.owner and len(args) == 2
            name = args[1].name
            assert name in self.calls
            self.replay.append(name)
            return self.result('replay-'+name, '13 template declarations replay '+name)
        slot = args[args.index('--slot')+1]
        name, src = slot.name, args[1]
        worker = self.ahead and name in CASES
        assert (current_thread() != self.owner) == worker
        assert src == (self.tmp/'independent/input' if worker else self.src)
        if worker:
            assert not (src/CU).samefile(self.src/CU)
        assert slot == self.tmp/name and name not in self.calls
        data = snapshot(src)
        key = name.removesuffix('-settled')
        if key in CASES:
            cond = ' || '.join('C=='+str(i) for i in (3, *CASES[key]))
            assert data == {**self.original,Path(CU):self.code.replace('C==3',cond).encode()}
            flags = ['--src',src,'--parts','2']
            if name in CASES:
                flags.extend(['--previous',self.tmp/'first','--overlap-front-end','--slot',slot,'--jobs','2'])
            else:
                flags.extend(['--slot',slot,'--previous',self.tmp/key])
            assert args == flags
        normalized = tuple('input' if a == src else a.relative_to(self.tmp).as_posix() if isinstance(a,Path) else a for a in args)
        self.calls[name] = normalized, data
        if worker:
            self.start[name].set()
            assert self.release[name].wait(5)
            assert snapshot(src) == data
            self.trace.append('returned-'+name)
        if self.ahead and name in DURING:
            other = DURING[name]
            assert self.start[other].wait(5)
            assert not self.futures[-1].done()
            if self.late:
                self.release[other].set()
                self.futures[-1].exception(5)
            if self.stop == name:
                raise KeyboardInterrupt(name)
            self.release[other].set()
        (slot/'.sp').mkdir(parents=True)
        if name == 'new-kernel':
            (slot/'.sp/discarded').mkdir()
            (slot/'.sp-pin').write_text('demoILi12E')
            out = 'Assignment changed'
        elif name.startswith('fresh-'):
            counts = {'fresh-plain':[0,2], 'fresh-text':[1,2], 'fresh-family':[2]}[name]
            out = ' Repeating with '.join(f'13 template declarations, {n} assigned to main' for n in counts)
            out += ' Compiled part'*3
            (slot/'.sp/part0.syms').write_text('demoILi3E demoILi12E')
        elif name in CASES:
            n = 3 if name == 'two-sides' else 2
            out = 'Overlapped inventory verified Repeating with '+name+' Compiled part '*(3+n)
            (slot/'.sp-pin').write_text(' '.join(f'demoILi{k}E' for k in CASES[name]))
            for i in range(3):
                for ext in ('inc','syms'):
                    (slot/f'.sp/part{i}.{ext}').write_text('updated' if i<n else 'original')
                if i < n and self.corrupt != 'rebuild-'+name:
                    (slot/f'.sp/pass1.p{i}.csv').touch()
        else:
            out = 'settled '+name
        return self.result(name, out)

    def result(self, name, out):
        if name in self.bad:
            return NS(returncode=1, stdout='failed-'+name, stderr='details-'+name)
        return NS(returncode=0, stdout=out, stderr='')


class Suite(unittest.TestCase):
    def test_same_commands_content_and_validation(self):
        reference = Probe(parent, False)
        self.assertIsNone(reference.exc)
        self.assertEqual(list(reference.calls), ORDER)
        self.assertEqual(reference.replay, ORDER)
        self.assertEqual(reference.checked, ORDER[1:])
        for script, mode in ((parent,True),(candidate,False),(candidate,True)):
            with self.subTest(parallel=mode, ahead=script is candidate):
                c = Probe(script, mode)
                self.assertIsNone(c.exc)
                self.assertEqual(c.calls, reference.calls)
                self.assertEqual(c.replay, reference.replay)
                self.assertEqual(c.checked, reference.checked)
                self.assertEqual(c.out.getvalue(), reference.out.getvalue())
                self.assertEqual(c.err.getvalue(), 'prior warning\n' if mode else '')
                self.assertEqual(len(c.futures), (5 if c.ahead else 2) if mode else 0)
                if not c.ahead:
                    self.assertEqual(list(c.calls), ORDER)

    def test_failure_at_each_retry_join(self):
        for name in CASES:
            with self.subTest(name=name):
                msg = f'failed-{name} details-{name}\n'
                reference = None
                for script, mode in ((parent,True),(candidate,False),(candidate,True)):
                    c = Probe(script, mode, bad={name})
                    self.assertIsInstance(c.exc, RuntimeError)
                    self.assertIn(name, str(c.exc))
                    self.assertEqual(c.replay, ORDER[:ORDER.index(name)])
                    self.assertEqual(c.err.getvalue(), ('prior warning\n' if mode else '') + (msg if c.ahead else ''))
                    self.assertEqual(c.out.getvalue().count(msg), int(not c.ahead))
                    self.assertEqual(set(c.calls), set(ORDER[:ORDER.index(name)+1]))
                    all_text = ''.join(c.output_order)
                    self.assertTrue(all_text.endswith(msg))
                    if mode:
                        if reference is None:
                            reference = all_text
                        self.assertEqual(all_text, reference)

    def test_pending_or_completed_worker_loses(self):
        for fg, bg in DURING.items():
            for late in (False,True):
                with self.subTest(fg=fg, late=late):
                    c = Probe(candidate, True, bad={bg}, stop=fg, late=late)
                    self.assertIsInstance(c.exc, KeyboardInterrupt)
                    self.assertEqual(str(c.exc), fg)
                    self.assertEqual(c.err.getvalue(), 'prior warning\n')
                    self.assertNotIn('failed-', c.out.getvalue())
                    self.assertIsInstance(c.futures[-1].exception(), RuntimeError)
                    self.assertEqual(c.trace.index('returned-'+bg)<c.trace.index('shutdown'), late)
                    self.assertEqual(c.replay, ORDER[:ORDER.index(fg)])

    def test_earlier_status_failure_wins(self):
        for fg, bg in DURING.items():
            c = Probe(candidate, True, bad={fg, bg}, late=True)
            self.assertIsInstance(c.exc, RuntimeError)
            self.assertIn(fg, str(c.exc))
            self.assertTrue(c.out.getvalue().endswith(f'failed-{fg} details-{fg}\n'))
            self.assertNotIn('failed-'+bg, c.out.getvalue())
            self.assertEqual(c.err.getvalue(), 'prior warning\n')

    def test_failure_in_replay_before_or_after_submit(self):
        for name in ORDER[4:]:
            for mode in (True, False):
                c = Probe(candidate, mode, bad={'replay-'+name})
                self.assertIsInstance(c.exc, RuntimeError)
                self.assertEqual(c.replay, ORDER[:ORDER.index(name)+1])
                self.assertTrue(c.out.getvalue().endswith(f'failed-replay-{name} details-replay-{name}\n'))
                self.assertEqual(c.err.getvalue(), 'prior warning\n' if mode else '')

    def test_damaged_rebuild_and_settled_output(self):
        for name in CASES:
            for corruption in ('listing-'+name+'-settled', 'rebuild-'+name):
                before = Probe(parent, True, corrupt=corruption)
                after = Probe(candidate, True, corrupt=corruption)
                self.assertIsInstance(before.exc, RuntimeError)
                self.assertIsInstance(after.exc, RuntimeError)
                self.assertEqual(str(after.exc), str(before.exc))
                self.assertEqual(after.replay, before.replay)
                self.assertEqual(after.checked, before.checked)
                self.assertEqual(after.out.getvalue(), before.out.getvalue())
                self.assertEqual(after.err.getvalue(), before.err.getvalue())


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit('Use python3 -IBS test_ahead.py CANDIDATE PARENT (no -O)')
    print(sys.version, flush=True)
    candidate, parent = extract(sys.argv[1]), extract(sys.argv[2])
    unittest.main(argv=sys.argv[:1], verbosity=2, failfast=True)
