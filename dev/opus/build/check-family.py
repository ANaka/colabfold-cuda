"""Exercise family export, import and reassignment on synthetic split records with c++filt."""
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

exporter = runpy.run_path(str(Path(__file__).with_name("export-family.py")))
split = exporter["split"]
names = split["pins"]["names"]


def registrations(path, symbols):
    stubs = "".join(f"void __device_stub_{k}(int);\n" for k in symbols)
    lines = "".join(f"__cudaRegisterEntry(H, ((void ( *)(int))x), {k}, 0);\n" for k in symbols)
    path.write_text(stubs + lines)


class Families(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.hints = self.root / "hints.json"

    def test_buffered_launch_forms(self):
        # The second registration is still buffered. Recover it from the first wrapper.
        stub = self.root / "stub.c"
        entries = split["pins"]["entries"]
        source = """void __device_stub__Z4demoILi0EEv5Param(const struct Param&);
void __device_stub__Z4demoILi1EEv5Param(const struct Param&);
void __device_stub__Z4demoILi0EEv5Param(const struct Param& a) {
    __cudaLaunch(((char *)((void ( *)(const struct Param))demo<0> ))SUFFIX);
}
void __device_stub__Z4demoILi1EEv5Param(const struct Param& a) {
    __cudaLaunch(((char *)((void ( *)(const struct Param))demo<1> ))SUFFIX);
}
__cudaRegisterEntry(H, ((void ( *)(const struct Param))demo<1> ), _Z4demoILi1EEv5Param, (-1));
"""
        for suffix in (", 1U", ""):
            with self.subTest(suffix=suffix):
                stub.write_text(source.replace("SUFFIX", suffix))
                _, recovered = entries(stub)
                self.assertEqual(recovered, [("const struct Param", "demo<0> ", "_Z4demoILi0EEv5Param")])
        stub.write_text(source.replace("SUFFIX", ", bad"))
        with self.assertRaisesRegex(ValueError, "Unsupported kernel launch cast"):
            entries(stub)

    def test_stub_declaration_bounds(self):
        stub = self.root / "stub.c"
        key = "_Z4demoILi0EEvi"
        registrations(stub, [key])
        text = stub.read_text()
        for prefix in ("", ":", "\u0301"):
            stub.write_text(text.replace("__device_stub_", prefix + "__device_stub_")
                            + "void __device_stub__Zextra(int);\n")
            self.assertEqual(split["pins"]["registered"](stub), {key})
        for prefix in ("_", "x", "é"):
            stub.write_text(text.replace("__device_stub_", prefix + "__device_stub_"))
            with self.assertRaisesRegex(ValueError, "Registration missing its device stub"):
                split["pins"]["registered"](stub)

    def test_forward(self):
        main, side, new = [f"_Z4sameILi{i}EEvi" for i in (1, 2, 3)]
        old, fresh = [f"_Z4sideILi{i}EEvi" for i in (4, 5)]
        other = "_ZN1N4sideILi8EEEvi"
        gone = "_Z4lostILi6EEvi"
        folder = self.root / ".sp"
        folder.mkdir()
        stub = folder / "stub.c"
        registrations(stub, [main, side, old, gone])
        split["assign"](stub, folder, 2, {main, gone})
        (self.root / ".sp-pin").write_text(main + "\n" + gone + "\n")
        (self.root / "cf-af3-sp").write_bytes(b"test")
        (folder / "newpin").touch()
        for i in range(3):
            (folder / f"p{i}.o").write_bytes(b"test")
            if i:
                (folder / f"p{i}.gl").write_text("#functions 2\n")
        seed = exporter["export"](self.root)
        self.assertEqual(seed, dict(positive=sorted([main, gone]), mixed=[side], family=["side"]))
        self.hints.write_text(json.dumps(seed))
        keep, families = split["family_hints"](self.hints)
        # Omitting a previous assignment must fail export, even if the stub still contains it.
        assigned = next(p for p in folder.glob("part*.syms") if old in names(p))
        assigned.write_text(assigned.read_text().replace(old + "\n", ""))
        with self.assertRaisesRegex(ValueError, "Mismatch"):
            exporter["export"](self.root)

        registrations(stub, [main, side, new, old, fresh, other])
        split["assign"](stub, folder, 2, keep, families)
        self.assertEqual(names(folder / "part0.syms"), {main, new, other})
        self.assertEqual(names(folder / "part1.syms") | names(folder / "part2.syms"), {old, fresh, side})
        split["assign"](stub, folder, 2, keep)
        self.assertEqual(names(folder / "part0.syms"), {main})

    def test_scan_assignments(self):
        # The two same<> specializations share a CRC bucket. side<> lives in the other.
        a, b, c = "_Z4sameILi1EEvi", "_Z4sameILi2EEvi", "_Z4sideILi4EEvi"
        folder = self.root / ".sp"
        folder.mkdir()
        stub = folder / "stub.c"
        registrations(stub, [a, b, c])
        (self.root / "cf-af3-sp").write_bytes(b"test")
        (folder / "newpin").touch()
        for i in range(3):
            (folder / f"p{i}.o").write_bytes(b"test")

        def place(main):
            split["assign"](stub, folder, 2, {main})
            (self.root / ".sp-pin").write_text(main + "\n")

        def scan(i):
            with patch("subprocess.Popen") as popen:
                proc = popen.return_value.__enter__.return_value
                proc.wait.return_value = 0
                proc.stdout = [f"Function : {key}\n".encode() for key in names(folder / f"part{i}.syms")]
                self.assertEqual(split["scan"](folder, i), set())

        place(a)
        scan(1)
        scan(2)
        self.assertEqual(exporter["export"](self.root)["positive"], [a])
        place(b)  # Same counts and empty reader lists, different side 2 owner.
        for check in (split["replay"], exporter["export"]):
            with self.assertRaisesRegex(ValueError, "Scan assignment mismatch"):
                check(self.root)
        scan(2)
        self.assertEqual(exporter["export"](self.root)["positive"], [b])
        binary = self.root / "cf-af3-sp"
        chunk = 256 * 1024
        for length in (chunk - 1, chunk, chunk + 1):
            with self.subTest(length=length):
                data = b"\0" * (length - 1) + b"\xff"
                binary.write_bytes(data)
                with patch("builtins.print") as output:
                    split["pins"]["audit"](self.root, "final")
                output.assert_any_call("SHA256", hashlib.sha256(data).hexdigest(), binary.name)
        (folder / "p1.gl").write_text("#functions 1\n")
        with self.assertRaisesRegex(ValueError, "Mixed legacy"):
            exporter["export"](self.root)

    def test_invalid(self):
        for text in (
            '{"positive":[],"family":["side"],"mixed":[],"mixed":[]}',
            '{"positive":["_Zsame"],"family":[],"mixed":["_Zsame"]}',
            '{"positive":[],"family":["not a name"],"mixed":[]}',
            '{"positive":[],"family":[],"mixed":[]}',
        ):
            self.hints.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                split["family_hints"](self.hints)


if __name__ == "__main__":
    unittest.main()
