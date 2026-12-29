"""Python 3.10+. Run with trusted scripts, using no external programs.
python3 -IBS -W error test_controls.py CANDIDATE/verify-split.py PARENT/verify-split.py
"""
import ast
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import hashlib
import io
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
COLD, WARM = 'constants-cold', 'constants-warm'
CASES = (('hints', 'serial'), (COLD, WARM))
SLOTS = ['next', 'hints', 'empty-hints', 'bad-discovery', 'serial', COLD, WARM]
REPLAYS = ['next', 'hints', 'serial', COLD, WARM]
WARNING = 'warning-rename\n'


def extract(path):
    data = Path(path).read_bytes()
    print(path, hashlib.sha256(data).hexdigest(), flush=True)
    tree = ast.parse(data, filename=path)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'test','call','finish_check'}]
    test = next(n for n in tree.body if n.name == 'test')
    scope = next(n for n in test.body if isinstance(n, ast.With))
    test.body = test.body[test.body.index(scope)-2:]
    body = scope.body
    def at(prefix):
        return next(i for i,n in enumerate(body) if ast.unparse(n).startswith(prefix))
    # Retain setup, private copy, launches, both scheduling windows, joins,
    # validation, and cleanup. Replace unrelated build cases with setup hooks.
    end = next(i for i,n in enumerate(body) if 'this input should fail compilation' in ast.unparse(n))
    scope.body = (body[:at(('for flag, value', 'for (flag, value)'))]
                  + body[at('if parallel:'):at('print(call(')]
                  + body[at('print(finish_check(cluster,'):at('pins = ')]
                  + body[at('new = '):at('mark = ')]
                  + body[at('def overlap('):at('same = ')+1]
                  + ast.parse('invalid = barrier(same, base, code)').body
                  + body[at('if invalid.exists()')+1:at('retries = ')]
                  + ast.parse('if parallel: dirty(fixtures)').body
                  + body[at('constants = '):end])
    return compile(tree, path, 'exec')


def snapshot(src):
    return {p.relative_to(src):p.read_bytes() for p in src.rglob('*') if p.is_file()}


def diagnostic(name):
    return f'out-{name} err-{name}\n'


class Probe:
    def __init__(self, code, parallel=True, ready=True, *, bad=(), stop='', late=False, corrupt=''):
        self.owner, self.ready, self.parallel = current_thread(), ready, parallel
        self.bad, self.stop, self.late, self.corrupt = bad, stop, late, corrupt
        self.controls = set()
        if code is candidate and parallel:
            self.controls.add(WARM)
            if ready:
                self.controls.add('serial')
        self.files, self.aux, self.errors, self.threads = [], [], [], []
        self.tasks, self.calls, self.replay, self.trace = {}, {}, [], []
        self.starts = {k:Event() for k in ('rename', 'serial', WARM)}
        self.gates = {k:Event() for k in self.starts}
        self.streams = []
        class Output(io.StringIO):
            def write(stream, s):
                assert current_thread() is self.owner
                self.streams.append(s)
                return super().write(s)
        self.out, self.err = Output(), Output()
        ns = dict(Path=Path, re=re, shutil=shutil, nullcontext=nullcontext,
                  sys=NS(executable='python', stderr=self.err, stdout=self.out),
                  script=Path('split.py'), here=Path('tools'), print=self.emit,
                  tempfile=NS(TemporaryDirectory=self.root, TemporaryFile=self.log),
                  io=NS(StringIO=self.control_log), ThreadPoolExecutor=self.pool,
                  sp=NS(run=self.command, check_output=self.export), instructions=self.instructions,
                  runpy=NS(run_path=lambda p:dict(pins=dict(registered=None))),
                  check_header_order=lambda p:None, check_scan=lambda p:None,
                  check_cluster_relink=self.cluster, check_overlap_names=self.rename,
                  barrier=self.barrier, dirty=self.dirty)
        exec(code, ns)
        self.exc = None
        try:
            ns['test'](parallel=parallel)
        except BaseException as exc:
            self.exc = exc
        if self.errors:
            raise self.errors[0]
        assert not self.tmp.exists() and self.trace[-1] == 'cleanup'
        assert len(self.files) == int(parallel) and all(f.closed for f in self.files)
        assert all(f.done() for f in self.tasks.values())
        for f in self.aux:
            f.close()

    def emit(self, *args, file=None):
        if current_thread() != self.owner:
            assert file in self.files+self.aux
        print(*args, file=self.out if file is None else file)

    def log(self, **kwargs):
        f = tempfile.TemporaryFile(dir=HERE, **kwargs)
        self.files.append(f)
        return f

    def control_log(self):
        assert not self.aux and 'serial' in self.controls
        self.aux.append(io.StringIO())
        return self.aux[0]

    @contextmanager
    def root(self, prefix):
        with tempfile.TemporaryDirectory(prefix=prefix, dir=HERE) as name:
            self.tmp = Path(name)
            self.src, self.private = self.tmp/'input', self.tmp/'independent/input'
            try:
                yield name
            finally:
                assert not any(t.is_alive() for t in self.threads)
                assert not any(f.closed for f in self.files)
                self.trace.append('cleanup')

    @contextmanager
    def pool(self, max_workers):
        assert max_workers == 1
        probe = self
        class Pool(ThreadPoolExecutor):
            def submit(pool, fn, *args):
                assert all(f.done() for f in probe.tasks.values())
                key = fn.__name__
                if key == 'build_control':
                    key = args[1][1].name
                    assert key in probe.controls
                    assert args[2] is (probe.aux[0] if key == 'serial' else probe.files[0])
                assert key not in probe.tasks
                def run():
                    probe.threads.append(current_thread())
                    try:
                        return fn(*args)
                    except AssertionError as exc:
                        probe.errors.append(exc)
                        raise
                    finally:
                        if not probe.private.exists() or probe.files[0].closed:
                            probe.errors.append(AssertionError('worker outlived resources'))
                        probe.trace.append('done-'+key)
                future = super().submit(run)
                probe.tasks[key] = future
                if probe.stop == 'join-'+key:
                    def interrupt():
                        assert not future.done()
                        raise KeyboardInterrupt('join-'+key)
                    future.result = interrupt
                return future
        with Pool(max_workers=max_workers) as worker:
            try:
                yield worker
            finally:
                self.trace.append('shutdown')
                for gate in self.gates.values():
                    gate.set()

    def cluster(self, *args):
        return 'cluster'

    def rename(self, root, src, registered, log=None):
        if not self.parallel:
            print(WARNING, file=self.err, end='')
        else:
            assert src == self.private and log is self.files[0]
            (src/CU).write_text('pending rename')
            print(WARNING, file=log, end='')
            self.starts['rename'].set()
            if not self.ready:
                assert self.gates['rename'].wait(5)
            assert (src/CU).read_text() == 'pending rename'
        if 'rename' in self.bad:
            raise ValueError('rename')
        return 'rename'

    def barrier(self, same, base, code):
        self.base = base
        self.original = snapshot(self.src)
        assert self.original[Path(CU)] == code.replace('a.p[threadIdx.x]=C;', 'a.p[threadIdx.x]=C+1;').encode()
        same.mkdir()
        (same/'.sp-pin').write_text('pin')
        if self.parallel:
            assert self.starts['rename'].wait(5)
            f = self.tasks['rename']
            if self.ready:
                f.exception(timeout=5)
            assert f.done() == self.ready
        return self.tmp/'bad-discovery'

    def dirty(self, fixtures):
        # Simulate a stale worker input from the omitted intervening cases.
        assert all(f.done() for f in self.tasks.values())
        assert self.files[0].tell() == 0 and fixtures == self.private
        (fixtures/CU).write_text('prior retry')

    def export(self, args):
        assert current_thread() == self.owner
        assert args[-3:] == ['--stub',self.base/'.sp/stub.c','--include-existing']
        return b'_Zok\n'

    def instructions(self, slot):
        assert current_thread() == self.owner
        return {i:slot.name == 'first' for i in range(12)}

    def command(self, command, *, capture_output, text):
        assert capture_output and text and command[:3] == ['python','-B','split.py']
        args = command[3:]
        if args[0] == '--replay':
            assert current_thread() == self.owner and len(args) == 2
            name = args[1].name
            assert name in self.calls and args[1] == self.tmp/name
            self.replay.append(name)
            return self.status('replay-'+name, 'replayed '+name)
        slot = args[args.index('--slot')+1]
        src, name = args[1], slot.name
        worker = name in self.controls
        assert (current_thread() != self.owner) == worker
        assert src == (self.private if worker else self.src)
        assert name in SLOTS and slot == self.tmp/name and name not in self.calls
        data = snapshot(src)
        if name in ('serial', COLD, WARM):
            wanted = ['--src',src,'--parts','2']
            if name != COLD:
                wanted += ['--previous',self.base,'--overlap-front-end']
            wanted += ['--slot',slot,'--jobs','1' if name == 'serial' else '2']
            if name == 'serial':
                wanted += ['--nvcc-threads','1','--split-compile','1']
                assert data == self.original
            else:
                assert b'__constant__ int scale, table[64];' in data[Path(CU)]
            assert args == wanted, args
        self.calls[name] = (tuple('source' if x == src else x.relative_to(self.tmp).as_posix()
                                  if isinstance(x,Path) else x for x in args), data)
        if worker:
            assert all(not (src/p).samefile(self.src/p) for p in data)
            self.starts[name].set()
            assert self.gates[name].wait(5)
            assert data == snapshot(src)
        if name == 'serial' and self.parallel and not self.ready:
            assert not self.tasks['rename'].done()
            self.gates['rename'].set()
        for fg, bg in CASES:
            if name == fg and bg in self.controls:
                assert self.starts[bg].wait(5) and not self.tasks[bg].done()
                assert data == self.calls[bg][1]
                if self.late:
                    self.gates[bg].set()
                    self.tasks[bg].exception(timeout=5)
                if self.stop == fg:
                    raise KeyboardInterrupt(fg)
                if self.stop != 'join-'+bg:
                    self.gates[bg].set()
        if name == 'bad-discovery':
            return NS(returncode=1,stdout='',stderr='')
        (slot/'.sp').mkdir(parents=True)
        (slot/'.sp-pin').write_text('changed' if name == 'serial' and self.corrupt == 'pins' else 'pin')
        out = 'built '+name
        if name in ('next','serial'):
            for i in range(3):
                for ext in ('inc','syms'):
                    value = 'bad' if name == 'serial' and self.corrupt == 'assignment' else str(i)
                    (slot/f'.sp/part{i}.{ext}').write_text(value)
            if name == 'serial' and self.corrupt == 'discard':
                (slot/'.sp/discarded').mkdir()
            out += ' Overlapped inventory verified'
        elif name == 'hints':
            out += ' Compiled part'*3
        elif name == 'empty-hints':
            out += ' Repeating with'
        elif name in (COLD,WARM):
            names = 'demoILi3E demoILi8E demoILi10E' if self.corrupt != name else 'demoILi3E'
            (slot/'.sp/part0.syms').write_text(names)
        return self.status(name, out)

    def status(self, name, out):
        if name in self.bad:
            return NS(returncode=1,stdout='out-'+name,stderr='err-'+name)
        return NS(returncode=0,stdout=out,stderr='')


class Controls(unittest.TestCase):
    def assert_transcript(self, p, ref):
        self.assertEqual(p.err.getvalue(), ref.err.getvalue())
        self.assertEqual(p.out.getvalue(), ref.out.getvalue())
        self.assertEqual(''.join(p.streams), ''.join(ref.streams))

    def test_finish_destinations_and_reset(self):
        streams = NS(stdout=io.StringIO(), stderr=io.StringIO())
        ns = dict(sys=streams, shutil=shutil)
        exec(candidate, ns)
        failure = Future()
        failure.set_exception(ValueError('failed'))
        report = 'status-line\n' * 10000
        with io.StringIO() as log:
            log.write(report)
            with self.assertRaisesRegex(ValueError, '^failed$'):
                ns['finish_check'](failure, log, stream=streams.stdout)
            self.assertEqual(log.getvalue(), '')
            self.assertEqual(log.tell(), 0)
            log.write(WARNING)
            done = Future()
            done.set_result('ok')
            self.assertEqual(ns['finish_check'](done, log), 'ok')
            self.assertEqual(log.getvalue(), '')
        self.assertEqual(streams.stdout.getvalue(), report)
        self.assertEqual(streams.stderr.getvalue(), WARNING)

    def test_original_inputs_and_both_schedules(self):
        ref = Probe(parent, False)
        self.assertIsNone(ref.exc)
        self.assertEqual(list(ref.calls), SLOTS)
        self.assertEqual(ref.replay, REPLAYS)
        self.assertEqual(ref.err.getvalue(), WARNING)
        self.assertEqual(ref.calls[COLD][1], ref.calls[WARM][1])
        for script in (parent,candidate):
            for mode,ready in ((False,False),(True,False),(True,True)):
                with self.subTest(new=script is candidate, mode=mode, ready=ready):
                    p = Probe(script, mode, ready)
                    self.assertIsNone(p.exc)
                    self.assertEqual(p.calls, ref.calls)
                    self.assertEqual(p.replay, REPLAYS)
                    self.assertEqual(p.err.getvalue(), WARNING)
                    self.assert_transcript(p, ref)
                    self.assertEqual(set(p.tasks), ({'cluster','rename'} if mode else set()) | p.controls)
                    if not p.controls:
                        self.assertEqual(list(p.calls), SLOTS)

    def test_new_worker_failures_at_original_checks(self):
        for name in ('serial', WARM):
            ref = Probe(parent, bad={name})
            for mode,ready in ((False,False),(True,False),(True,True)):
                with self.subTest(name=name, mode=mode, ready=ready):
                    p = Probe(candidate, mode, ready, bad={name})
                    self.assertIsInstance(p.exc, RuntimeError)
                    self.assertIn(name.removeprefix('replay-'), str(p.exc))
                    self.assertEqual(p.replay, ref.replay)
                    self.assert_transcript(p, ref)
                    self.assertEqual(p.err.getvalue(), WARNING if name == WARM else '')
                    self.assertEqual(p.out.getvalue().count(diagnostic(name)), 1)
                    self.assertTrue(p.out.getvalue().endswith(diagnostic(name)))

    def test_completed_rename_error_loses_to_serial(self):
        for ready in (True,False):
            for name in ('serial','replay-serial'):
                p = Probe(candidate, ready=ready, bad={'rename',name})
                self.assertIsInstance(p.exc, RuntimeError)
                self.assertIn(name.removeprefix('replay-'), str(p.exc))
                self.assertEqual(p.err.getvalue(), '')
                self.assertEqual(p.out.getvalue().count(diagnostic(name)), 1)
                self.assertIsInstance(p.tasks['rename'].exception(), ValueError)
                self.assertNotIn(COLD,p.calls)

    def test_rename_error_published_after_serial(self):
        for ready in (True,False):
            ref = Probe(parent, ready=ready, bad={'rename'})
            p = Probe(candidate, ready=ready, bad={'rename'})
            self.assertIsInstance(p.exc, ValueError)
            self.assertEqual(str(p.exc), 'rename')
            self.assertEqual(p.replay[-1], 'serial')
            self.assertEqual(p.err.getvalue(), WARNING)
            self.assert_transcript(p, ref)
            self.assertTrue(''.join(p.streams).endswith(WARNING))

    def test_losing_worker_errors_after_status_or_interrupt(self):
        for fg,bg in CASES:
            for stop,late in ((fg,False), (fg,True), ('join-'+bg,False), ('',True)):
                with self.subTest(fg=fg, stop=stop, late=late):
                    p = Probe(candidate, bad={bg} if stop else {fg,bg}, stop=stop, late=late)
                    self.assertIsInstance(p.exc, KeyboardInterrupt if stop else RuntimeError)
                    self.assertIn(stop or fg, str(p.exc))
                    self.assertEqual(p.err.getvalue(), WARNING if bg == WARM else '')
                    self.assertNotIn(diagnostic(bg), ''.join(p.streams))
                    self.assertEqual(p.out.getvalue().count(diagnostic(fg)), int(not stop))
                    self.assertIsInstance(p.tasks[bg].exception(), RuntimeError)
                    self.assertEqual(p.trace.index('done-'+bg)<p.trace.index('shutdown'), late)

    def test_replay_failure_order(self):
        for ready in (True, False):
            for failed in ('hints','serial',COLD,WARM):
                status = 'replay-'+failed
                losing = {bg for fg,bg in CASES if fg == failed}
                ref = Probe(parent, ready=ready, bad={status})
                p = Probe(candidate, ready=ready, bad={status}|losing)
                self.assertIsInstance(p.exc, RuntimeError)
                self.assertIn(failed, str(p.exc))
                self.assert_transcript(p, ref)
                self.assertEqual(p.replay, ref.replay)

    def test_validation_errors(self):
        for corrupt in ('assignment', 'pins', 'discard', COLD, WARM):
            for ready in (True,False):
                ref = Probe(parent, ready=ready, corrupt=corrupt)
                p = Probe(candidate, ready=ready, corrupt=corrupt)
                self.assertIsInstance(ref.exc, RuntimeError)
                self.assertIsInstance(p.exc, RuntimeError)
                self.assertEqual(str(p.exc), str(ref.exc))
                self.assertEqual(p.replay, ref.replay)
                self.assert_transcript(p, ref)


if __name__ == '__main__':
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit(__doc__)
    print(sys.version.split()[0], flush=True)
    candidate, parent = extract(sys.argv[1]), extract(sys.argv[2])
    unittest.main(argv=sys.argv[:1], verbosity=2, failfast=True)
