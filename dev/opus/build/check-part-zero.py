"""Check p0 IR retention and reuse with temporary files only. No CUDA tools required."""
import hashlib
from pathlib import Path
import runpy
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

    def test_device_digest_batches(self):
        # A long line crosses the batch hint. Keep lone CR, CRLF and the unterminated tail.
        prefix = b"x" * (1 << 20) + b"_INTERNAL_deadbeef_42_src_0a12BCde\r"
        self.gpu.write_bytes(prefix + b"#line 10\r\nkeep 17\r\n# 44\rkeep 19")
        expected = b"x" * (1 << 20) + b"_INTERNAL_<MOD>_42_src_<MOD>\rkeep 17\r\nkeep 19"
        self.assertEqual(split["normalized_gpu_sha256"](self.gpu), hashlib.sha256(expected).hexdigest())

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
            (folder / "af3.gpu.sha256").write_text(DIGEST + "\n")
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
