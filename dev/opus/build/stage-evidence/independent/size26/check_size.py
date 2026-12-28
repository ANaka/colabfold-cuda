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
SIZES = (0, 1, 2, 63, 511, 4095, 4096, 4097, 8191, 8192, 8193, 65535, 65536, 65537, 1048579)
CHANGES = ((0, 1), (1, 0), (2, 3), (3, 2), (1, 65537), (8192, 8193), (65537, 8191))


def extract(path):
    data = Path(path).read_bytes()
    print(path, hashlib.sha256(data).hexdigest())
    tree = ast.parse(data, filename=path)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'require', 'read_file'}]
    return compile(tree, path, 'exec')


class Reader:
    """Wrap a real regular file or represent a size-only upper-bound case."""
    def __init__(self, path, before, after, real, *, change_at=1, fail_at=None):
        self.path, self.before, self.after, self.real = path, before, after, real
        self.change_at, self.fail_at = change_at, fail_at
        self.requests, self.returns = [], []
        self.opened = self.entered = self.closed = False
        self.metadata = SimpleNamespace(st_mode=stat.S_IFREG, st_size=before, st_dev=1, st_ino=1)

    def __str__(self):
        return 'virtual.file'

    def lstat(self):
        return self.metadata

    def open(self, path, flags):
        assert path == self.path and not self.opened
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
        assert type(n) is int and 0 <= n <= LIMIT + 1
        if self.real:
            assert self.file.fileno() == self.fd
            os.fstat(self.fd)
            if len(self.requests) == self.fail_at:
                raise OSError('simulated read error')
            if len(self.requests) == self.change_at and self.after != self.before:
                # Complete a deterministic same-file length change before read.
                with self.path.open('r+b') as writer:
                    writer.truncate(self.after)
            result = self.file.read(n)
        else:
            remaining = self.after - sum(self.returns)
            result = range(min(n, remaining))  # length only, no large allocation
        self.returns.append(len(result))
        return result

    def check(self, source, candidate, data=None):
        self.path = self.path if self.real else self
        if self.real:
            self.path.write_bytes(data)
        api = SimpleNamespace(**vars(os))
        api.open, api.fdopen = self.open, self.fdopen
        if not self.real:
            api.fstat = lambda fd: self.metadata
        scope = {'os': api, 'stat': stat}
        exec(source, scope)
        allowed = 0 <= self.before < LIMIT
        msg = None
        if not allowed:
            msg = f'Unexpected file {self.path}'
        elif self.before != self.after:
            msg = f'File size changed {self.path}'
        try:
            got = scope['read_file'](self.path)
        except OSError as exc:
            assert self.fail_at and exc.args == ('simulated read error',)
        except ValueError as exc:
            assert not self.fail_at and msg and exc.args == (msg,), (msg, exc.args)
        else:
            assert not self.fail_at and msg is None, msg
            if self.real:
                assert type(got) is bytes and got == data
            else:
                assert len(got) == self.before
        assert self.opened == self.entered == self.closed == allowed
        if allowed:
            if not candidate:
                requests, returns = [LIMIT+1], [self.after]
            elif self.after < self.before:
                requests, returns = [self.before], [self.after]
            else:
                requests, returns = [self.before, 1], [self.before, int(self.after > self.before)]
            if self.fail_at:
                requests = requests[:self.fail_at]
                returns = returns[:self.fail_at-1]
            assert self.requests == requests, (self.requests, requests)
            assert self.returns == returns, (self.returns, returns)
        else:
            assert not self.requests and not self.returns
        return sum(self.requests), sum(self.returns)


def check(source, candidate, path):
    requested = returned = 0
    for n in SIZES:
        data = (bytes(range(256)) * (n//256 + 1))[:n]
        req, ret = Reader(path, n, n, True).check(source, candidate, data)
        requested += req
        returned += ret
    assert returned == sum(SIZES)
    for before, after in CHANGES:
        Reader(path, before, after, True).check(source, candidate, b'Z' * before)
    for before, after in ((LIMIT-1, LIMIT-1), (LIMIT-1, LIMIT-2), (LIMIT-1, LIMIT),
                          (LIMIT, LIMIT), (LIMIT+1, LIMIT+1)):
        Reader(None, before, after, False).check(source, candidate)
    if candidate:
        for n in (0, 8192):
            Reader(path, n, n+1, True, change_at=2).check(source, candidate, b'Q' * n)
    for call in ([1, 2] if candidate else [1]):
        Reader(path, 7, 7, True, fail_at=call).check(source, candidate, b'1234567')
    print('candidate' if candidate else 'baseline', 'ordinary read arguments', requested,
          'bytes returned', returned, 'length changes', len(CHANGES), 'boundary mocks', 5,
          'growth between reads', 2 if candidate else 0, 'read exceptions', 2 if candidate else 1, 'PASS')


if __name__ == '__main__':
    if len(sys.argv) != 3 or not __debug__:
        raise SystemExit('Use python3 -IBS -W error check_size.py BASELINE CANDIDATE (no -O)')
    print(sys.version.split()[0], 'ordinary files', len(SIZES))
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
        for i, source in enumerate(sys.argv[1:]):
            check(extract(source), bool(i), Path(folder)/'sample.bin')
