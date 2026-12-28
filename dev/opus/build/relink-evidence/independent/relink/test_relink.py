"""Isolated scheduler check. python3 -IBS test_relink.py /path/to/trusted/warp-split.py -v"""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
TARGET = HERE / "warp-split.py"


def extract(path):
    nodes = ast.parse(path.read_text()).body
    [device] = [n for n in nodes if getattr(n,"name",None) == "device_outputs"]
    [host] = [n for n in nodes if getattr(n,"name",None) == "host_only_build"]
    [outer] = [n for n in host.body if isinstance(n,ast.Try) and n.finalbody]
    # Use only the nested host stages, overlap, validation, stub write and cleanup.
    start = next(i for i, n in enumerate(outer.body) if getattr(n,"name",None)=="run_stage")
    stop = next(i for i, n in enumerate(outer.body) if ast.unparse(n) == "stub_c.write_text(stub_txt)")
    outer.body = outer.body[start:stop+1]
    run = ast.parse("def isolated():\n    t_fe = 0\n").body[0]
    run.body.append(outer)
    return compile(ast.Module([device, run], type_ignores=[]), str(path), "exec")


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


class Passes:
    def __init__(self, case, order, host=None, device=None, check=None):
        self.case = case
        self.order, self.host, self.device, self.check = order, host, device, check
        t = tempfile.TemporaryDirectory(dir=HERE)
        case.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.folder = self.root/"build"
        self.hr = self.folder/"host"
        self.keep = self.hr/"tmp"
        self.keep.mkdir(parents=True)
        self.stub = self.hr/"generated.h"
        self.old = self.root/"old"
        self.old.write_text("previous metadata")
        self.cache = self.hr/"cached.fatbin.c"
        self.cache.write_text("placeholder")
        self.entered, self.ready, self.host_done = (threading.Event() for _ in range(3))
        self.events, self.checked, self.problems = [], [], []
        self.device_dir = self.worker = None
        self.main = threading.get_ident()
        self.interrupt = KeyboardInterrupt("synthetic cancellation")

    def wait(self, signal):
        if not signal.wait(4):
            self.problems.append("overlap gate did not open")
            raise AssertionError(self.problems[-1])

    def run_stage(self, cmd, **kwargs):
        # Sole stand-in for sp.run. No shell command is executed.
        stage = cmd[-1]
        self.case.assertIn(stage, ("pre_host","cudafe_host"))
        self.case.assertNotEqual(threading.get_ident(), self.main)
        self.case.assertTrue(self.keep.is_dir())
        self.events.append(stage)
        if stage == "pre_host":
            self.wait(self.entered)
            if self.order == "device_first":
                self.wait(self.ready)
                if self.device is None:
                    self.case.assertTrue(all(p.exists() for p in self.outputs))
            (self.keep/"prepared").write_text("prepared")
        else:
            self.case.assertTrue((self.keep/"prepared").is_file())
            self.case.assertTrue((self.folder/"host_pre_host.log").is_file())
            self.stub.write_text("original host stub")
        failed = stage == self.host
        return SimpleNamespace(returncode=7 if failed else 0,
                               stdout="\n".join(f"{stage} {n}" for n in range(25)))

    @contextmanager
    def compiler(self, cmd, work, log):
        # Sole stand-in for device compilation. All three artifacts are plain text.
        self.case.assertEqual(threading.get_ident(), self.main)
        self.case.assertEqual(log, self.folder/"host_cicc.log")
        self.device_dir = Path(cmd[cmd.index("--keep-dir")+1])
        self.case.assertEqual(self.device_dir.parent, self.folder)
        self.case.assertNotEqual(self.device_dir, self.keep)
        self.outputs = [self.device_dir/name for name in ("device.stub.c","device.gpu","device.ptx")]
        self.entered.set()
        def wait():
            if self.order == "host_first":
                self.wait(self.host_done)
            self.case.assertTrue(self.keep.is_dir())
            log.write_text("device diagnostics")
            if self.device == "interrupt":
                raise self.interrupt
            for path, data in zip(self.outputs, ('#include "source.fatbin.c"\nverified', "gpu", "ptx")):
                if self.device != path.name:
                    path.write_text(data)
            return int(self.device == "exit")
        yield SimpleNamespace(wait=wait, pid=None)

    def no_group(self, pid, signal):
        self.case.assertEqual((pid, signal), (None, 0))
        if self.device != "writer":
            raise ProcessLookupError

    def verify(self, label):
        self.case.assertTrue(self.worker[0].done())
        self.case.assertTrue(self.keep.is_dir())
        self.case.assertEqual(self.stub.read_text(), "original host stub")
        self.case.assertTrue(all(p.is_file() for p in self.outputs))
        self.checked.append(label)

    def names(self, path):
        self.verify("old" if path == self.old else "new")
        if path != self.old:
            self.case.assertEqual(path, self.outputs[0])
        return {"mismatch" if self.check == "names" and path == self.old else "ok"}

    def digest(self, path):
        self.verify("ptx")
        self.case.assertEqual(path, self.outputs[2])
        return "wrong" if self.check == "ptx" else "expected"

    def verify_part(self, previous, folder, path):
        self.verify("gpu")
        self.case.assertEqual(path, self.outputs[1])
        ensure(self.check != "gpu", "gpu mismatch")

    def execute(self):
        t = self
        class Stack(ExitStack):
            def enter_context(self, cm):
                try:
                    return super().enter_context(cm)
                finally:
                    t.ready.set()

        class Pool(ThreadPoolExecutor):
            def submit(self, fn, *args, **kwargs):
                t.case.assertIsNone(t.worker)
                future = super().submit(fn, *args, **kwargs)
                t.worker = (future, self)
                future.add_done_callback(lambda _: t.host_done.set())
                return future

        def remove(path, **kwargs):
            t.case.assertEqual(path, t.keep)
            t.case.assertTrue(t.worker[0].done())
            t.case.assertFalse(t.device_dir.exists())
            shutil.rmtree(path, **kwargs)

        env = dict(contextmanager=contextmanager, Path=Path, tempfile=tempfile, time=time, re=re,
                   compiler=self.compiler, os=SimpleNamespace(killpg=self.no_group), ensure=ensure,
                   ExitStack=Stack, ThreadPoolExecutor=Pool, shutil=SimpleNamespace(rmtree=remove),
                   sp=SimpleNamespace(run=self.run_stage, PIPE=None, STDOUT=None),
                   work=self.root, folder=self.folder, keep_tmp=self.keep, wrapper=self.root/"input",
                   pre_host="pre_host", cudafe_host="cudafe_host", run_env={},
                   p0_flags=["mock"], parallel=[], prev_p0_stub=self.old, prev_p0_ptx="expected",
                   prev_sp=self.root, complete_names=self.names, ptx_sha256=self.digest,
                   verify_part_zero=self.verify_part, fatbin_c=self.cache, stub_c=self.stub)
        exec(self.case.code, env)
        env["isolated"]()

    def clean(self):
        self.case.assertEqual(self.problems, [])
        self.case.assertTrue(self.worker[0].done())
        self.case.assertFalse(self.keep.exists())
        self.case.assertFalse(self.device_dir.exists())
        self.case.assertEqual(self.events, ["pre_host"] if self.host == "pre_host"
                              else ["pre_host","cudafe_host"])
        if self.stub.exists() and (self.check or self.host or self.device):
            self.case.assertEqual(self.stub.read_text(), "original host stub")


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code = extract(TARGET)

    def test_success_both_orders(self):
        for order in ("host_first", "device_first"):
            with self.subTest(order=order):
                t = Passes(self, order)
                t.execute()
                t.clean()
                self.assertEqual(t.checked, ["new","old","ptx","gpu"])
                self.assertEqual(t.stub.read_text(), f'#include "{t.cache}"\nverified')

    def test_host_first_diagnostics(self):
        for order in ("host_first", "device_first"):
            for host in ("pre_host", "cudafe_host"):
                for device in (None, "exit", "device.ptx"):
                    with self.subTest(order=order,host=host,device=device):
                        t = Passes(self, order, host, device)
                        with self.assertRaises(ValueError) as caught:
                            t.execute()
                        t.clean()
                        log = t.folder/f"host_{host}.log"
                        expected = f"Host-only {host} failed (rc=7). See {log}\n"
                        self.assertEqual(str(caught.exception), expected+"\n".join(log.read_text().splitlines()[-20:]))
                        self.assertEqual(t.checked, [])

    def test_device_failure_does_not_publish(self):
        for order in ("host_first", "device_first"):
            for device in ("exit", "device.stub.c", "device.gpu", "device.ptx", "writer"):
                with self.subTest(order=order, device=device):
                    t = Passes(self, order, device=device)
                    with self.assertRaises(ValueError) as caught:
                        t.execute()
                    t.clean()
                    self.assertIn({"exit":"Device front end failed", "writer":"left a running process"}
                                  .get(device,"Missing or empty "+device), str(caught.exception))
                    self.assertEqual(t.checked, [])

    def test_interruption_survives_concurrent_host_error(self):
        for order in ("host_first", "device_first"):
            for host in (None, "pre_host", "cudafe_host"):
                with self.subTest(order=order, host=host):
                    t = Passes(self, order, host, "interrupt")
                    with self.assertRaises(BaseException) as caught:
                        t.execute()
                    t.clean()
                    self.assertEqual(t.checked, [])
                    self.assertIs(caught.exception, t.interrupt)

    def test_validation_stops_before_stub_write(self):
        for check, prefix in [("names",2), ("ptx",3), ("gpu",4)]:
            t = Passes(self, "device_first", check=check)
            with self.assertRaises(ValueError):
                t.execute()
            t.clean()
            self.assertEqual(t.checked, ["new","old","ptx","gpu"][:prefix])


if __name__ == "__main__":
    if len(sys.argv)>1 and not sys.argv[1].startswith("-"):
        TARGET = Path(sys.argv.pop(1)).resolve()
    unittest.main()
