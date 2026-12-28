"""Run on trusted BASELINE and CANDIDATE warp-stage.py paths, in that order.
Requires POSIX CPython 3.10+ and a writable folder containing this test.
"""
import ast
import errno
import hashlib
import os
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

LIMIT = 64 << 20
CUTOFF = 131072
SIZES = (0, 1, 2, 63, 511, 4095, 4096, 4097, 8191, 8192, 8193, 65535, 65536, 65537,
         126976, 131070, 131071, 131072, 131073, 131074, 135168, 262144, 1048579)
CHANGES = ((0, 1), (1, 0), (2, 3), (3, 2), (1, 65537), (8192, 8193), (65537, 8191),
           (131071, 131070), (131071, 131072), (131071, 131073), (131072, 131071),
           (131072, 131073), (131073, 131072), (131073, 131071), (131073, 131074))
READ_ERRORS = (0, 131071, 131072, 131073)
BOUNDARY = ((LIMIT-1, LIMIT-1), (LIMIT-1, LIMIT-2), (LIMIT-1, LIMIT),
            (LIMIT, LIMIT), (LIMIT+1, LIMIT+1))


def extract(path):
    data = Path(path).read_bytes()
    print(path, hashlib.sha256(data).hexdigest())
    tree = ast.parse(data, filename=path)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'require', 'read_file'}]
    return compile(tree, path, 'exec')


class Reader:
    """Wrap a real regular file or represent a size-only upper-bound case."""
    def __init__(self, path, before, after, *, fail=False):
        self.path, self.before, self.after = path, before, after
        self.real, self.fail = path is not None, fail
        self.requests, self.returns = [], []
        self.opened = self.entered = self.closed = False
        self.metadata = SimpleNamespace(st_mode=stat.S_IFREG, st_size=before, st_dev=1, st_ino=1)

    def __str__(self):
        return 'virtual.file'

    def lstat(self):
        return self.metadata

    def open(self, path, flags):
        assert path == (self.path if self.real else self) and not self.opened
        self.opened = True
        return os.open(path, flags) if self.real else 123

    def fdopen(self, fd, mode):
        assert self.opened and not hasattr(self, 'fd') and mode == 'rb'
        self.fd = fd
        if self.real:
            self.file = os.fdopen(fd, mode)
        return self

    def fileno(self):
        return self.fd

    def __enter__(self):
        assert not self.entered
        self.entered = True
        return self

    def __exit__(self, *exc):
        assert self.entered and not self.closed
        if self.real:
            self.file.close()
            assert self.file.closed
            try:
                os.fstat(self.fd)
            except OSError as err:
                assert err.errno == errno.EBADF
            else:
                raise AssertionError('descriptor still open')
        self.closed = True

    def read(self, n):
        assert self.entered and not self.closed
        self.requests.append(n)
        assert type(n) is int and 0 < n <= LIMIT + 1
        if self.real:
            assert self.file.fileno() == self.fd
            os.fstat(self.fd)
            if self.fail:
                raise OSError('simulated read error')
            if self.after != self.before:
                # Complete a deterministic same-file length change before read.
                with self.path.open('r+b') as writer:
                    writer.truncate(self.after)
            result = self.file.read(n)
        else:
            result = range(min(n, self.after))  # length only, no large allocation
        self.returns.append(len(result))
        return result

    def check(self, source, candidate, data=None):
        path = self.path if self.real else self
        if self.real:
            assert len(data) == self.before
            path.write_bytes(data)
        api = SimpleNamespace(**vars(os))
        api.open, api.fdopen = self.open, self.fdopen
        if not self.real:
            api.fstat = lambda fd: self.metadata
        scope = {'os': api, 'stat': stat}
        exec(source, scope)
        allowed = 0 <= self.before < LIMIT
        msg = None
        if not allowed:
            msg = f'Unexpected file {path}'
        elif self.before != self.after:
            msg = f'File size changed {path}'
        try:
            got = scope['read_file'](path)
        except OSError as exc:
            assert self.fail and exc.args == ('simulated read error',)
        except ValueError as exc:
            assert not self.fail and msg and exc.args == (msg,), (msg, exc.args)
        else:
            assert not self.fail and msg is None, msg
            if self.real:
                assert type(got) is bytes and got == data
            else:
                assert len(got) == self.before
        assert self.opened == self.entered == self.closed == allowed
        if allowed:
            expected = self.before + 1 if candidate and self.before < CUTOFF else LIMIT + 1
            returns = [] if self.fail else [min(expected, self.after)]
            assert self.requests == [expected], (self.requests, expected)
            assert self.returns == returns, (self.returns, returns)
        else:
            assert not self.requests and not self.returns
        return sum(self.requests), sum(self.returns)


def check(source, candidate, path):
    mode = 'candidate' if candidate else 'baseline'
    for lo, hi in ((0, CUTOFF), (CUTOFF, LIMIT)):
        sizes = [n for n in SIZES if lo <= n < hi]
        requested = returned = 0
        for n in sizes:
            data = (bytes(range(256)) * (n//256 + 1))[:n]
            req, ret = Reader(path, n, n).check(source, candidate, data)
            requested += req
            returned += ret
        assert returned == sum(sizes)
        print(mode, f'[{lo},{hi})', 'files', len(sizes), 'read arguments', requested,
              'bytes returned', returned)
    for before, after in CHANGES:
        Reader(path, before, after).check(source, candidate, b'Z' * before)
    for before, after in BOUNDARY:
        Reader(None, before, after).check(source, candidate)
    for n in READ_ERRORS:
        Reader(path, n, n, fail=True).check(source, candidate, b'Q' * n)
    print(mode, 'length changes', len(CHANGES), 'boundary mocks', len(BOUNDARY),
          'read exceptions', len(READ_ERRORS), 'PASS')


if __name__ == '__main__':
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit('Use python3 -IBS -W error check_size.py BASELINE CANDIDATE (no -O)')
    print(sys.version.split()[0], 'ordinary files', len(SIZES))
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
        for i, source in enumerate(sys.argv[1:]):
            check(extract(source), bool(i), Path(folder)/'sample.bin')
