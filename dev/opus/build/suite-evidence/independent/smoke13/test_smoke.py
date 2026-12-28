"""Test the scheduler with real temp trees and simulated compiler output.

Run python3 -IBS test_smoke.py CANDIDATE/verify-split.py PARENT/verify-split.py.
Only trusted local sources. No tools launched. Requires Python >=3.10.
"""
import argparse
import ast
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, redirect_stderr
import hashlib
import io
import os
from subprocess import CalledProcessError
from pathlib import Path
import re
import shutil
import sys
import tempfile
from threading import current_thread, Event
from types import SimpleNamespace as NS
import unittest

HERE = Path(__file__).resolve().parent
CU = "af3/src/af3.cu"


def extract(path, revised=False):
    data = Path(path).read_bytes()
    print(path, hashlib.sha256(data).hexdigest(), flush=True)
    names = {"test", "check_cluster_relink", "check_overlap_names", "call"}
    if revised:
        names.add("finish_check")
    module = ast.parse(data, filename=path)
    module.body = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in module.body} == names
    test = next(n for n in module.body if n.name == "test")
    block = next(n for n in test.body if isinstance(n, ast.With))
    # Keep original setup and both joins. Skip unrelated inspection/replay checks
    # between the main source rewrite and the rename join, and after the next write.
    start = next(i for i,n in enumerate(block.body) if ast.unparse(n).startswith("mark = "))
    join = next(i for i,n in enumerate(block.body) if i > start and "check_overlap_names(" in ast.unparse(n))
    block.body = block.body[:start+1] + block.body[join:join+3] + ast.parse("finish(tmp, src)").body
    return compile(module, path, "exec")


TOOLS = ("nm", "elf-2", "elf-host", "elf-4", "sass-0", "sass-1")


class Probe:
    def __init__(self, code, parallel, faults):
        self.original = parallel is None
        self.parallel = bool(parallel)
        self.faults = faults
        self.owner = current_thread()
        self.out, self.trace, self.errors, self.workers = [], [], [], []
        self.started = {k:Event() for k in ("cluster", "rename")}
        self.resume = {k:Event() for k in self.started}
        self.completed = {k:Event() for k in self.started}
        self.files = []
        self.direct = []
        self.budgets = []
        self.calls = []
        self.transcript = []
        probe = self
        class ErrorStream(io.StringIO):
            def write(stream, text):
                assert current_thread() is probe.owner
                probe.transcript.append(("stderr", text))
                return super().write(text)
        self.err = ErrorStream()
        self.ns = dict(Path=Path, shutil=shutil, re=re, script=Path("split.py"),
                       sys=NS(executable="python", stderr=self.err), nullcontext=nullcontext,
                       tempfile=NS(TemporaryDirectory=self.temp, TemporaryFile=self.tempfile),
                       sp=NS(run=self.run, check_output=self.output),
                       ThreadPoolExecutor=self.executor, runpy=NS(run_path=self.load), print=self.log,
                       check_flash_tags=lambda:None, check_token_epilogues=lambda:None,
                       check_quick_helpers=lambda:None, check_header_order=lambda p:self.trace.append("header"),
                       check_scan=lambda p:self.trace.append("scan"), check_registration_tail=self.tail,
                       finish=self.finish)
        exec(code, self.ns)
        self.exc = None
        try:
            self.ns["test"](**({} if parallel is None else dict(parallel=parallel)))
        except BaseException as e:
            self.exc = e

    def log(self, *args, file=None):
        if file is not None:
            assert self.parallel and file is self.files[0] and current_thread() != self.owner
            print(*args, file=file)
            return
        assert current_thread() is self.owner
        self.out.append(" ".join(map(str, args)))
        self.transcript.append(("stdout", self.out[-1] + "\n"))

    def tempfile(self, **kwargs):
        assert self.parallel and not self.files
        stream = tempfile.TemporaryFile(dir=HERE, **kwargs)
        self.files.append(stream)
        return stream

    @contextmanager
    def temp(self, prefix):
        with tempfile.TemporaryDirectory(prefix=prefix, dir=HERE) as name:
            self.tmp = Path(name)
            self.main = self.tmp / "input"
            try:
                yield name
            finally:
                self.trace.append("cleanup")
                assert not any(t.is_alive() for t in self.workers)

    @contextmanager
    def executor(self, max_workers):
        assert max_workers == 1
        probe = self
        class Pool(ThreadPoolExecutor):
            def submit(pool, fn, root, src, *args):
                assert probe.parallel and probe.trace[:2] == ["header","scan"]
                phase = {"check_cluster_relink":"cluster","check_overlap_names":"rename"}[fn.__name__]
                assert root == probe.tmp / "independent" and src == root / "input"
                assert args[-1] is probe.files[0] and not args[-1].closed
                if phase == "rename":
                    assert "end-cluster" in probe.trace
                probe.trace.append("submit-"+phase)
                def check():
                    probe.workers.append(current_thread())
                    try:
                        assert current_thread() != probe.owner
                        if phase == "cluster":
                            paths = {f.relative_to(src) for f in src.rglob("*") if f.is_file()}
                            assert paths == {f.relative_to(probe.main) for f in probe.main.rglob("*") if f.is_file()}
                            for p in paths:
                                assert (src/p).read_bytes() == (probe.main/p).read_bytes()
                                assert not (src/p).samefile(probe.main/p)
                            probe.original_text = (src/CU).read_text()
                        else:
                            assert (src/CU).read_text() == probe.original_text
                        return fn(root, src, *args)
                    except AssertionError as exc:
                        probe.errors.append(exc)
                        raise
                    finally:
                        if not (src/CU).exists():
                            probe.errors.append("cleaned up before worker exited")
                        if probe.files[0].closed:
                            probe.errors.append("log closed before worker exited")
                        probe.trace.append("end-"+phase)
                        probe.completed[phase].set()
                return super().submit(check)
        with Pool(max_workers=max_workers) as pool:
            try:
                yield pool
            finally:
                self.trace.append("shutdown")
                for gate in self.resume.values():
                    gate.set()
        self.trace.append("drained")

    def load(self, path):
        assert current_thread() == self.owner
        self.trace.append("load")
        return dict(FULL_IR="ir", pins={"registered":lambda p:set(p.read_text().split())})

    def tail(self, base, tmp):
        self.trace.append("tail")
        if "tail" in self.faults:
            raise ValueError("tail")

    def finish(self, tmp, src):
        assert "demo<12>" in (src/CU).read_text() and "fresh" not in (src/CU).read_text()
        self.trace.append("finish")
        if "finish" in self.faults:
            raise ValueError("finish")

    def output(self, args, *, text, stderr=None):
        assert text is True and (current_thread() != self.owner) == self.parallel
        base = self.tmp / "independent" if self.parallel else self.tmp
        tools = [
            ["nm", base / "cluster-host/cf-af3-sp"],
            *[["cuobjdump", "-elf", base / p / "cf-af3-sp"] for p in ("cluster-2","cluster-host","cluster-4")],
            *[["cuobjdump", "-sass", base / "renamed/.sp" / f"p{i}.o"] for i in range(2)],
        ]
        key = TOOLS[len(self.direct)]
        assert args == tools[len(self.direct)], args
        self.direct.append(key)
        if self.parallel:
            assert stderr is self.files[0] and not stderr.closed
        else:
            assert stderr is None
        phase = "rename" if key.startswith("sass") else "cluster"
        def diagnostic(msg):
            if self.parallel:
                data = msg.encode("ascii")
                written = os.write(stderr.fileno(), data)
                assert written == len(data)
            else:
                self.err.write(msg)
        if "warn-"+phase in self.faults:
            diagnostic("warning "+key+"\n")
        if "tool-"+key in self.faults:
            diagnostic("failed "+key+"\n")
            raise CalledProcessError(17, args)
        if args[0] == "nm":
            return "0000 T host_only_sentinel_1"
        assert args[0] == "cuobjdump"
        if args[1] == "-sass":
            return "Function : _Z5freshPi"
        width = 4 if args[-1].parent.name == "cluster-4" else 2
        return f".nv.info._Z9clusteredPi\n Attribute: EIATTR_CTA_PER_CLUSTER Format: EIFMT_SVAL Value: {width} 1 1\n"

    def run(self, a, *, capture_output, text):
        assert capture_output is text is True and a[:2] == ["python","-B"]
        assert str(a[2]) == "split.py"
        args = a[3:]
        root = self.tmp if current_thread() is self.owner else self.tmp / "independent"
        folder = root / "input"
        def result(stdout="", status=0, stderr=""):
            return NS(returncode=status, stdout=stdout, stderr=stderr)
        if "--replay" in a:
            slot = args[-1]
            assert args == ["--replay", root / slot.name]
            assert slot.name in ("first","next","renamed","cast")
            assert slot.is_dir()
            self.calls.append("replay-"+slot.name)
            if "bad-replay-"+slot.name in self.faults:
                return result("out-replay", 2, "err-replay")
            return result("replay "+slot.name)
        src, slot = (a[a.index(x)+1] for x in ("--src", "--slot"))
        name = slot.name
        assert src == folder and slot == root / name
        common = ["--src", src, "--parts", "2"]
        rename = ["--src", src, "--parts", "1", "--jobs", "2"]
        host = ["--src", src, "--slot", slot, "--previous", root / "cluster-2", "--host-only"]
        if name == "invalid-budget":
            self.budgets.append(tuple(args[4:6]))
            assert args == common + list(self.budgets[-1]) + ["--slot",slot]
            if "early" in self.faults:
                raise ValueError("early")
            return result(status=1)
        self.calls.append(name)
        expected = {
            "first": common + ["--slot", slot] + ([] if slot.exists() else ["--prepare-host-only"]),
            "next": common + ["--slot", slot, "--previous", root / "first"],
            "cluster-2": common + ["--slot", slot, "--prepare-host-only"],
            "cluster-host": host, "cluster-relink": host, "cluster-wrapper": host,
            "cluster-4": common + ["--slot", slot],
            "ordinary": rename + ["--slot", slot, "--pin-hints", root / "one-pin"],
            "renamed": rename + ["--slot", slot, "--previous", root / "ordinary", "--overlap-front-end"],
            "cast": rename + ["--slot", slot, "--previous", root / "renamed", "--overlap-front-end"],
        }
        assert args == expected[name], args
        if name in ("first","next"):
            assert current_thread() == self.owner and src == self.main
            if slot.exists():
                return result(status=1)
            phase = "cluster" if name == "first" else "rename"
            if self.parallel:
                assert self.started[phase].wait(3), ("no overlap",phase,self.trace,self.errors)
                assert "end-"+phase not in self.trace
            text = (src/CU).read_text()
            assert "clustered" not in text and "fresh" not in text
            assert ("=C+1;" in text) == (name == "next")
            self.trace.append("main-"+phase)
            if name in self.faults:
                raise ValueError(name)
            if "interrupt-"+name in self.faults:
                raise KeyboardInterrupt(name)
            self.resume[phase].set()
            if "late-"+name in self.faults:
                if self.parallel:
                    assert self.completed[phase].wait(3)
                raise ValueError(name)
            if "bad-"+name in self.faults:
                return result("out-"+name, 1, "err-"+name)
            slot.mkdir()
            (slot/".sp-pin").write_text("demoILi3E")
            return result(name)
        assert (current_thread() != self.owner) == self.parallel
        if name in ("cluster-2","ordinary"):
            phase = "cluster" if name == "cluster-2" else "rename"
            assert ("clustered" if phase=="cluster" else "first") in (src/CU).read_text()
            self.started[phase].set()
            if self.parallel:
                assert self.resume[phase].wait(3), ("worker hung",phase)
            if phase in self.faults:
                raise ValueError(phase)
            if "bad-"+phase in self.faults:
                return result("out-"+phase, 2, "err-"+phase)
        if "bad-"+name in self.faults:
            return result("out-"+name, 2, "err-"+name)
        if name in ("cluster-relink", "cluster-wrapper"):
            stage = "Device" if name=="cluster-relink" else "Part 0"
            return result("", 1, f"Split stopped. {stage} PTX changed. Rebuild the split.")
        if name.startswith("cluster-"):
            slot.mkdir()
            (slot/"cf-af3-sp").touch()
            return result()
        assert name in ("ordinary","renamed","cast")
        d = slot/".sp"
        d.mkdir(parents=True)
        (d/"stub.c").write_text("_Z5firstPi" if name=="ordinary" else "_Z5freshPi")
        (slot/".sp-pin").write_text("_Z5freshPi")
        for f in ("part0.inc","part1.inc","part0.syms","part1.syms"):
            (d/f).write_text(str(name=="cast" and f=="part1.inc"))
        if name=="cast":
            (d/"discarded").mkdir()
            return result("Assignment changed")
        return result("2 registration changes outside template assignments Overlapped inventory verified Compiled part Compiled part")

class TestSmoke(unittest.TestCase):
    def run_probe(self, code, mode, *faults):
        c = Probe(code, mode, faults)
        self.assertEqual(c.errors, [], c.trace)
        self.assertFalse(c.tmp.exists())
        self.assertEqual(c.trace[-1], "cleanup")
        self.assertEqual(len(c.files), int(c.parallel))
        self.assertTrue(all(f.closed for f in c.files))
        self.assertLessEqual(len(set(c.workers)), int(c.parallel))
        if "early" not in faults:
            self.assertEqual(c.budgets, [("--jobs","0"), ("--jobs","-2"),
                                         ("--nvcc-threads","-1"), ("--split-compile","-1")])
        return c

    def compare(self, *faults):
        cases = [self.run_probe(code, mode, *faults) for code,mode in ((parent,None),(candidate,False),(candidate,True))]
        for case in cases:
            if not faults and case.exc:
                raise case.exc
            if faults:
                expected = KeyboardInterrupt if faults[0].startswith("interrupt-") else ValueError
                self.assertIsInstance(case.exc, expected, case.trace)
                self.assertEqual(str(case.exc), faults[0].split("-")[-1])
            if not any(s.startswith("bad-") for s in faults):
                self.assertEqual(case.out, cases[0].out)
        return cases[-1]

    def test_cli_opt_in(self):
        guard = ast.parse(Path(sys.argv[1]).read_bytes()).body[-1]
        self.assertIsInstance(guard, ast.If)
        for args in ([], ["--parallel"]):
            class Parser(argparse.ArgumentParser):
                def parse_args(self):
                    return super().parse_args(args)
            seen = []
            ns = dict(__name__="__main__", __doc__="test", argparse=NS(ArgumentParser=Parser),
                      test=lambda **kw: seen.append(kw))
            exec(compile(ast.Module(body=[guard],type_ignores=[]), sys.argv[1],"exec"), ns)
            self.assertEqual(seen, [{"parallel":bool(args)}])

    def test_order_and_isolation(self):
        c = self.compare()
        self.assertEqual(c.direct, list(TOOLS))
        self.assertCountEqual(c.calls, ["first","first","replay-first","next","replay-next",
                                        "cluster-2","cluster-host","cluster-relink","cluster-4","cluster-wrapper",
                                        "ordinary","renamed","replay-renamed","cast","replay-cast"])
        self.assertEqual(c.trace[:4], ["header","scan","submit-cluster","main-cluster"])
        self.assertCountEqual(c.trace[4:6], ["tail","end-cluster"])
        self.assertEqual(c.trace[6:], ["load","submit-rename","main-rename","end-rename",
                                      "finish","shutdown","drained","cleanup"])

    def test_unexpected_status_surfaces_at_join(self):
        for phase,slot in (("cluster","cluster-2"),("rename","ordinary")):
            for code,mode in ((parent,None),(candidate,False),(candidate,True)):
                with self.subTest(phase=phase, mode=mode):
                    c = self.run_probe(code, mode, "bad-"+phase)
                    self.assertIsInstance(c.exc, RuntimeError)
                    self.assertIn(slot, str(c.exc))
                    text = "out-"+phase+" err-"+phase+"\n"
                    self.assertEqual(c.transcript[-1], ("stderr" if mode else "stdout",text))
                    self.assertNotIn("err-"+phase, str(c.exc))
                    self.assertNotIn("finish", c.trace)
                    self.assertFalse(c.tmp.exists())
                    self.assertEqual(c.errors, [])

    def test_no_worker_before_preflight(self):
        self.assertFalse(self.compare("early").workers)

    def test_failed_join(self):
        for phase in ("cluster","rename"):
            with self.subTest(phase=phase):
                c = self.compare(phase)
                self.assertNotIn("finish", c.trace)
                if phase=="cluster":
                    self.assertNotIn("submit-rename", c.trace)

    def test_main_failure_priority_and_drain(self):
        for name,phase in (("first","cluster"),("next","rename")):
            for prefix in ("","interrupt-"):
                with self.subTest(name=name,prefix=prefix):
                    t = self.compare(prefix+name,phase).trace
                    self.assertLess(t.index("shutdown"),t.index("end-"+phase))
                    self.assertLess(t.index("end-"+phase),t.index("cleanup"))
        self.compare("tail","cluster")

    def test_early_foreground_error_and_background_status(self):
        for name,phase in (("first","cluster"),("next","rename")):
            c = self.compare(name,"bad-"+phase)
            self.assertNotIn("err-"+phase, str(c.transcript)+str(c.exc))

    def test_warnings_exactly_once_at_each_join(self):
        for phases in [("cluster",), ("rename",), ("cluster","rename")]:
            with self.subTest(phases=phases):
                faults = ["warn-"+phase for phase in phases]
                reference = self.run_probe(parent, None, *faults)
                requested = [key for key in TOOLS if
                             ("rename" if key.startswith("sass") else "cluster") in phases]
                expected = "".join("warning "+key+"\n" for key in requested)
                for mode in (False,True):
                    c = self.run_probe(candidate, mode, *faults)
                    self.assertIsNone(c.exc)
                    self.assertEqual(c.out, reference.out)
                    self.assertEqual(c.err.getvalue(), expected)
                    # Compare byte order, allowing adjacent diagnostics to be copied in one write.
                    self.assertEqual("".join(x for _,x in c.transcript),
                                     "".join(x for _,x in reference.transcript))

    def test_direct_tool_failures(self):
        for i,key in enumerate(TOOLS):
            for code,mode in ((parent,None),(candidate,False),(candidate,True)):
                with self.subTest(key=key,mode=mode):
                    c = self.run_probe(code, mode, "warn-cluster","warn-rename","tool-"+key)
                    self.assertIsInstance(c.exc, CalledProcessError)
                    self.assertEqual(c.exc.returncode,17)
                    self.assertEqual(c.direct, list(TOOLS[:i+1]))
                    self.assertEqual(c.err.getvalue(), "".join("warning "+k+"\n" for k in TOOLS[:i+1])
                                     + "failed "+key+"\n")
                    self.assertNotIn("finish",c.trace)
                    if i<4:
                        self.assertNotIn("submit-rename",c.trace)

    def test_tool_errors_losing_to_foreground(self):
        for i,key in enumerate(TOOLS):
            name = "first" if i<4 else "next"
            for fault in (name,"interrupt-"+name,"late-"+name):
                with self.subTest(key=key, fault=fault):
                    c = self.run_probe(candidate,True,fault,"warn-cluster","warn-rename","tool-"+key)
                    self.assertIsInstance(c.exc, KeyboardInterrupt if fault.startswith("interrupt") else ValueError)
                    self.assertEqual(str(c.exc), name)
                    self.assertEqual(c.direct[-1], key)
                    expected = "" if i<4 else "".join("warning "+k+"\n" for k in TOOLS[:4])
                    self.assertEqual(c.err.getvalue(),expected)
                    self.assertNotIn("failed "+key,str(c.transcript))

    def test_captured_status_after_tool_warning(self):
        for failed,last in (("cluster-4",1),("cast",6),("replay-renamed",6),("replay-cast",6)):
            for code,mode in ((parent,None),(candidate,False),(candidate,True)):
                with self.subTest(failed=failed,mode=mode):
                    c = self.run_probe(code,mode,"bad-"+failed,"warn-cluster","warn-rename")
                    self.assertIsInstance(c.exc,RuntimeError)
                    suffix = "replay" if failed.startswith("replay") else failed
                    diagnostic = "out-"+suffix+" err-"+suffix+"\n"
                    warnings = "".join("warning "+k+"\n" for k in TOOLS[:last])
                    self.assertEqual(c.err.getvalue(),warnings+(diagnostic if mode else ""))
                    self.assertEqual(c.out.count(diagnostic.rstrip()),int(not mode))
                    self.assertNotIn("finish",c.trace)

    def test_foreground_after_completed_worker(self):
        # A worker that finished before its join still loses to an earlier serial check.
        for name,phase in (("first","cluster"),("next","rename")):
            c = self.run_probe(candidate,True,"late-"+name,"warn-cluster","warn-rename")
            self.assertIsInstance(c.exc,ValueError)
            self.assertEqual(str(c.exc),name)
            self.assertLess(c.trace.index("end-"+phase), c.trace.index("shutdown"))
            self.assertEqual(c.direct, list(TOOLS[:4] if name=="first" else TOOLS))
            already_joined = TOOLS[:4] if name=="next" else ()
            self.assertEqual(c.err.getvalue(),"".join("warning "+k+"\n" for k in already_joined))
        # A failure after both joins must preserve all the already published warnings.
        c = self.run_probe(candidate,True,"finish","warn-cluster","warn-rename")
        self.assertIsInstance(c.exc,ValueError)
        self.assertEqual(str(c.exc),"finish")
        self.assertEqual(c.err.getvalue(),"".join("warning "+k+"\n" for k in TOOLS))

    def test_foreground_unexpected_status_preserves_stdout(self):
        for name,key in (("first","nm"),("next","sass-1")):
            for code,mode in ((parent,None),(candidate,False),(candidate,True)):
                with self.subTest(name=name,mode=mode):
                    c = self.run_probe(code,mode,"bad-"+name,"tool-"+key)
                    self.assertIsInstance(c.exc,RuntimeError)
                    self.assertIn(name,str(c.exc))
                    self.assertEqual(c.transcript[-1],("stdout","out-"+name+" err-"+name+"\n"))
                    self.assertEqual(c.err.getvalue(),"")
                    if mode:
                        self.assertEqual(c.direct[-1],key)

    def test_interrupted_pending_join_and_large_log(self):
        # Directly exercise the branch where the main thread is interrupted
        # inside result(). Never seek/truncate a log still owned by a writer.
        err = io.StringIO()
        env = dict(shutil=shutil, sys=NS(stderr=err))
        exec(candidate, env)
        class Interrupted:
            def result(self):
                raise KeyboardInterrupt
            def done(self):
                return False
        with tempfile.TemporaryFile(mode="w+", errors="replace", dir=HERE) as log:
            before = b"pending warning\n"
            after = b"later warning\n" * 12000
            self.assertEqual(os.write(log.fileno(), before), len(before))
            with self.assertRaises(KeyboardInterrupt):
                env["finish_check"](Interrupted(), log)
            self.assertEqual(err.getvalue(), "")
            self.assertEqual(os.lseek(log.fileno(), 0, os.SEEK_CUR), len(before))
            self.assertEqual(os.write(log.fileno(), after), len(after))
            ready = Future()
            ready.set_result("complete")
            self.assertEqual(env["finish_check"](ready, log), "complete")
            self.assertEqual(err.getvalue(), (before + after).decode("ascii"))
            self.assertEqual(os.fstat(log.fileno()).st_size, 0)
            self.assertEqual(log.tell(), 0)

    def test_cli_unknown_argument_does_not_run(self):
        guard = ast.parse(Path(sys.argv[1]).read_bytes()).body[-1]
        class Parser(argparse.ArgumentParser):
            def parse_args(self):
                return super().parse_args(["--parallel=unexpected"])
        ns = dict(__name__="__main__", __doc__="test", argparse=NS(ArgumentParser=Parser),
                  test=lambda **kwargs: self.fail("invalid CLI reached suite"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            exec(compile(ast.Module(body=[guard],type_ignores=[]),sys.argv[1],"exec"),ns)
        self.assertEqual(ctx.exception.code,2)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit("Use python3 -IBS test_smoke.py CANDIDATE PARENT (no -O)")
    print(sys.version, flush=True)
    candidate, parent = extract(sys.argv[1], True), extract(sys.argv[2])
    unittest.main(argv=[sys.argv[0]],verbosity=2)
