"""Exercise the public archive format using synthetic data only."""
from pathlib import Path
import sys
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exhibit import checksum, decode, encode, table
from test_replay import fixture


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t4 = fixture()
        cls.blob, cls.digest = encode("T4", cls.t4)

    def test_reproducible_and_anonymous(self):
        self.assertEqual((self.blob, self.digest), encode("T4", self.t4))
        self.assertEqual(self.blob[:8], b"\x1f\x8b\x08\x00\x00\x00\x00\x00")
        self.assertEqual(self.digest, checksum("T4", self.t4))
        with self.assertRaises(ValueError):
            encode("T4", self.t4.replace(b"gpu=Tesla T4", b"gpu=Tesla T4 extra=123"))

    def test_separate_scope(self):
        t4 = table(decode("T4", self.blob, self.digest))
        h100 = table(decode("H100", *encode("H100", fixture(hopper=True, delta=-4))))
        self.assertIn("T4 preflight only", t4)
        self.assertNotIn("H100", t4)
        self.assertIn("**positive**", t4)
        self.assertIn("H100 SXM", h100)
        self.assertNotIn("T4", h100)
        self.assertIn("**negative**", h100)
        with self.assertRaises(ValueError):
            decode("H100", self.blob, checksum("H100", self.t4))

    def test_corruptions(self):
        for blob in (self.blob + b"x", self.blob + self.blob, self.blob[:-1],
                     self.blob[:4] + b"\x01" + self.blob[5:], self.blob[:-1] + b"\xff"):
            with self.assertRaises((ValueError, zlib.error)):
                decode("T4", blob, self.digest)
        with self.assertRaises(ValueError):
            decode("T4", self.blob, self.digest + b"\n")


if __name__ == "__main__":
    unittest.main()
