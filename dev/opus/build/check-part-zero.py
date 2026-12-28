"""Check p0 IR retention and reuse with temporary files only. No CUDA tools required."""
import hashlib
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest

split = runpy.run_path(str(Path(__file__).with_name("warp-split.py")))
save = split["save_part_zero"]
verify = split["verify_part_zero"]
MARK = "p0.gpu.sha256"
STUB = "p0.stub.c"
BODY = b"unsigned marker = 17u;\n"
DIGEST = hashlib.sha256(BODY).hexdigest()


class PartZero(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.keep, self.ref, self.child, self.next_slot = (
            Path(tmp.name) / name for name in ("keep", "ref", "child", "next"))
        for folder in (self.keep, self.ref, self.child, self.next_slot):
            folder.mkdir()
        self.stub = self.keep / "af3_sp.cudafe1.stub.c"
        self.gpu = self.keep / "af3_sp.cudafe1.gpu"
        self.stub.write_bytes(b"register(marker)\n")
        self.gpu.write_bytes(b'# 1 "old/source"\n' + BODY)
        save(self.keep, self.ref)
        self.assertEqual((self.ref / MARK).read_text().strip(), DIGEST)
        self.assertEqual((self.ref / STUB).read_bytes(), self.stub.read_bytes())

    def test_retry_replaces_both(self):
        self.stub.write_bytes(b"register(other)\n")
        self.gpu.write_bytes(b"other\n")
        save(self.keep, self.ref)
        self.assertEqual((self.ref / MARK).read_text().strip(), hashlib.sha256(b"other\n").hexdigest())
        self.assertEqual((self.ref / STUB).read_bytes(), b"register(other)\n")

    def test_incomplete_retry_clears_both(self):
        for path in (self.gpu, self.stub):
            for absent in (True, False):
                saved = path.read_bytes()
                with self.subTest(file=path.name, absent=absent):
                    save(self.keep, self.ref)
                    if absent:
                        path.unlink()
                    else:
                        path.write_bytes(b"")
                    save(self.keep, self.ref)
                    self.assertFalse((self.ref / STUB).exists())
                    self.assertFalse((self.ref / MARK).exists())
                path.write_bytes(saved)

    def test_optional_flags(self):
        flags = split["optional_flags"]
        fast = ["-Ofc=max"]
        modern = (["-diag-suppress", "20279"], fast)
        self.assertEqual(flags("unrecognized"), ([], []))
        self.assertEqual(flags("Cuda compilation tools, release 12.4, V12.4.131"), ([], []))
        for version in ("12.5", "12.6"):
            self.assertEqual(flags(f"release {version},"), ([], fast))
        for version in ("12.8", "12.10", "13.0", "13.2"):
            self.assertEqual(flags(f"release {version},"), modern)

    def test_device_outputs(self):
        # A and B share a 4 KiB prefix. Only the final byte changes, never the size.
        writer = """
import os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_DFL)
mode = sys.argv[1]
assert sys.argv.count("-Ofc=max") == (mode == "B")
a, stub, b, gpu = sys.argv[sys.argv.index("-Xcicc") + 1].split(",")
assert (a, b) == ("--stub_file_name", "--gen_device_file_name")
Path(sys.argv[sys.argv.index("-o") + 1]).write_bytes(b"" if mode == "ptx" else b"ptx")
Path(stub).write_bytes(b"" if mode == "empty" else b"stub")
with open(gpu, "wb", buffering=0) as out:
    out.write(b"x" * 4096 + b"?")
    if mode == "launcher" and os.fork() == 0:
        time.sleep(0.5)
        out.write(b"late")
        os._exit(0)
    if mode in ("A", "B"):
        # A handler can finish a buffered write. Default TERM must fail instead.
        def finish(*_):
            out.seek(4096)
            out.write(mode.encode())
            Path(stub).write_bytes(b"complete")
        signal.signal(signal.SIGTERM, finish)
        os.kill(os.getpid(), signal.SIGTERM)
if mode == "missing":
    Path(gpu).unlink()
print(mode, flush=True)
if mode == "term":
    os.kill(os.getpid(), signal.SIGTERM)
sys.exit(7 if mode == "exit" else 0)
"""
        log = self.child / "writer.log"
        for mode in ("A", "B", "term", "exit", "empty", "missing", "ptx", "launcher"):
            with self.subTest(mode=mode):
                flags = [sys.executable, "-I", "-B", "-c", writer, mode]
                ptx = ["-Ofc=max"] if mode == "B" else []
                outputs = split["device_outputs"](self.keep, flags, "sample.cu", log, ptx)
                if mode in ("A", "B"):
                    with outputs as (stub, gpu, ptx_file):
                        self.assertEqual(ptx_file.read_bytes(), b"ptx")
                        self.assertEqual(stub.read_bytes(), b"complete")
                        expected = b"x" * 4096 + mode.encode()
                        self.assertEqual(split["normalized_gpu_sha256"](gpu), hashlib.sha256(expected).hexdigest())
                else:
                    with self.assertRaises(ValueError), outputs:
                        self.fail("Incomplete output was accepted")
                self.assertEqual(log.read_text().strip(), mode)
                self.assertEqual(list(self.child.iterdir()), [log])

    def test_device_digest_batches(self):
        # A long line crosses the batch hint. Keep lone CR, CRLF and the unterminated tail.
        prefix = b"x" * (1 << 20) + b"_INTERNAL_deadbeef_42_src_0a12BCde\r"
        self.gpu.write_bytes(prefix + b"#line 10\r\nkeep 17\r\n# 44\rkeep 19")
        expected = b"x" * (1 << 20) + b"_INTERNAL_<MOD>_42_src_<MOD>\rkeep 17\r\nkeep 19"
        self.assertEqual(split["normalized_gpu_sha256"](self.gpu), hashlib.sha256(expected).hexdigest())

    def test_ptx_preserves_launch_attributes(self):
        # A fresh slot moves the internal namespace, even on a plain host edit.
        path = self.keep / "sample.ptx"

        for unit in (b"6_af3_cu", b"9_af3_sp_cu"):
            def digest(data, slot=b"aaaaaaaa"):
                path.write_bytes(data)
                (self.keep / "sample.module_id").write_bytes(b"_" + slot + b"_" + unit + b"_12345678")
                return split["ptx_sha256"](path)

            scope = b"_INTERNAL_aaaaaaaa_" + unit + b"_12345678"
            symbol = b"_ZN%d" % len(scope) + scope + b"3fooILi2EEEvv"
            other = symbol.replace(b"aaaaaaaa", b"cccccccc")
            data = other + b"\n" + symbol + b"\n.reqnctapercluster 2, 1, 1\n" + symbol
            before = digest(data)
            self.assertEqual(before, digest(data.replace(b"aaaaaaaa", b"bbbbbbbb"), b"bbbbbbbb"))
            self.assertNotEqual(before, digest(data.replace(b"aaaaaaaa", b"bbbbbbbb")))
            self.assertNotEqual(before, digest(data.replace(b"cccccccc", b"dddddddd")))
            self.assertNotEqual(before, digest(data.replace(b"12345678", b"98765432")))
            self.assertNotEqual(before, digest(data.replace(b"2, 1, 1", b"4, 1, 1")))
            self.assertNotEqual(before, digest(data.replace(b"Li2", b"Li4")))
            self.assertNotEqual(before, digest(b"# 29\n" + data))

    def test_prepared_retry_clears_old_ptx(self):
        stamp = self.ref / split["P0_PTX"]
        ptx = self.keep / "part.ptx"
        (self.keep / "af3_sp.module_id").write_bytes(b"_aabbccdd_9_af3_sp_cu_12345678")
        ptx.write_bytes(b".reqnctapercluster 2, 1, 1\n")
        save(self.keep, self.ref, prepare_host_only=True)
        self.assertEqual(stamp.read_text().strip(), hashlib.sha256(ptx.read_bytes()).hexdigest())
        ptx.unlink()
        with self.assertRaisesRegex(ValueError, "Expected one retained"):
            save(self.keep, self.ref, prepare_host_only=True)
        self.assertFalse(stamp.exists())

    def test_chained_reuse(self):
        for src, dst in ((self.ref, self.child), (self.child, self.next_slot)):
            self.gpu.write_bytes(f'#line 99 "{dst.name}/source"\n'.encode() + BODY)
            (dst / STUB).write_bytes((src / STUB).read_bytes())
            verify(src, dst, self.gpu)
            self.assertTrue((dst / MARK).is_file())
            self.assertEqual((dst / MARK).read_text().strip(), DIGEST)
            self.assertEqual((src / MARK).read_text().strip(), DIGEST)

    def test_reject_without_propagation(self):
        # The unpartitioned digest and both registration lists can still match.
        for folder in (self.ref, self.child):
            (folder / split["FULL_IR"]).write_text(DIGEST + "\n")
            (folder / STUB).write_bytes(self.stub.read_bytes())
        cases = [(bad, BODY) for bad in (None, "", DIGEST[:-1], DIGEST + "x", "g" * 64, "0" * 64)]
        cases += [(hashlib.sha256(b"").hexdigest(), b""), (DIGEST, BODY.replace(b"17u", b"29u"))]
        for previous, current in cases:
            with self.subTest(previous=previous, current=current):
                if previous is None:
                    (self.ref / MARK).unlink()
                else:
                    (self.ref / MARK).write_text(previous + "\n")
                self.gpu.write_bytes(current)
                with self.assertRaises(ValueError):
                    verify(self.ref, self.child, self.gpu)
                self.assertFalse((self.child / MARK).exists())


if __name__ == "__main__":
    unittest.main()
