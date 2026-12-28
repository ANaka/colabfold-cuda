"""Offline contract checks for a compiler reader. No CUDA or ELF files required.

Run python3 -IBS test_indexed.py path/to/warp-indexed.py
"""
import io
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

# Keep section numbers and symbol numbers deliberately different. The example
# has an ordinary SECTION symbol and a GLOBAL FUNC for each code section.
KEYS = tuple(f"_Z5benchILi{i}EEvPf" for i in (31, 30, 29, 28))
SIZES = (1536, 1408, 1408, 1536)
EXPECTED = {key: (i+8, length) for i, (key, length) in enumerate(zip(KEYS, SIZES))}
IMAGE = 0x8000
OFFSETS = (0x1000, 0x1600, 0x1b80, 0x2100)


def inventory_text():
    headers = [
        "There are 14 section headers, starting at offset 0x3000:",
        "", "Section Headers:",
        "  [Nr] Name              Type            Address          Off    Size   ES Flg Lk Inf Al",
        "  [ 0]                   NULL            0000000000000000 000000 000000 00      0   0  0",
        "  [ 1] .shstrtab         STRTAB          0000000000000000 000040 000300 00      0   0  1",
        "  [ 2] .strtab           STRTAB          0000000000000000 000340 000300 00      0   0  1",
        "  [ 3] .symtab           SYMTAB          0000000000000000 000640 000120 18      2  12  8",
        "  [ 4] .debug_frame      PROGBITS        0000000000000000 000760 000080 00      0   0  1",
        "  [ 5] .note.nv.tkinfo   NOTE            0000000000000000 0007e0 0000a4 00   o  0   0  4",
        "  [ 6] .note.nv.cuinfo   NOTE            0000000000000000 000884 000020 00  Io  5   8  4",
        "  [ 7] .nv.info          LOPROC+0        0000000000000000 0008a4 000080 00      3   0  4",
        "  [ 8] .nv.constant4     PROGBITS        0000000000000000 000924 000004 00   A  0   0  4",
        "  [ 9] .nv.global        PROGBITS        0000000000000000 000928 000004 00  WA  0   0  4",
    ]
    symbols = [
        "", "Symbol table '.symtab' contains 12 entries:",
        "   Num:    Value          Size Type    Bind   Vis      Ndx Name",
        "     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND ",
        "     1: 0000000000000000     0 SECTION LOCAL  DEFAULT    5 .note.nv.tkinfo",
        "     2: 0000000000000000     4 OBJECT  WEAK   DEFAULT  UND .nv.reservedSmem.offset0",
        "     3: 0000000000000000     4 OBJECT  LOCAL  DEFAULT    9 io_counter",
    ]
    funcs, warnings = [], []
    for i, key in enumerate(KEYS):
        section, (symbol, length) = i+10, EXPECTED[key]
        headers.append(f"  [{section}] .text.{key} PROGBITS        0000000000000000 "
                       f"{OFFSETS[i]:06x} {length:06x} 00  AX  3 {symbol:3} 128")
        symbols.append(f"{i+4:6}: 0000000000000000     0 SECTION LOCAL  DEFAULT   {section} .text.{key}")
        funcs.append(f"{symbol:6}: 0000000000000000 {length:5} FUNC    GLOBAL DEFAULT [<other>: 10]    {section} {key}")
        warnings.append(f"readelf: Warning: [{section}]: Unexpected value ({symbol}) in info field.")
    headers.extend(["Key to Flags:", "  W (write), A (alloc), X (execute), M (merge), S (strings)"])
    return ("\n".join(headers+symbols+funcs)+"\n").encode(), ("\n".join(warnings)+"\n").encode()


DATA, WARNINGS = inventory_text()
PRE = b'\t.target\tsm_90a\n\n\t.elftype\t@"ET_EXEC"\n\n\n'
POST = (b'//--------------------- SYMBOLS --------------------------\n\n'
        b'\t.type\t\t.nv.reservedSmem.offset0,@object\n\t.size\t\t.nv.reservedSmem.offset0,0x4\n')


def instruction(pc, bank=None):
    op = "NOP;" if bank is None else f"LDC R1, c[0x{bank:x}][0x28] ;"
    word = "0000000000007918" if bank is None else "00000a00ff017b82"
    return (f"        /*{pc:04x}*/                   {op:<46}/* 0x{word} */\n"
            + " "*85 + "/* 0x000fe20000000800 */\n").encode()


def section(i):
    key = KEYS[i]
    end = f".L_x_{i+2}"
    heading = (f'//--------------------- .text.{key}  --------------------------\n'
               f'\t.section\t.text.{key},"ax",@progbits\n\t.align\t128\n'
               f'        .global         {key}\n        .type           {key},@function\n'
               f'        .size           {key},({end} - {key})\n'
               f'        .other          {key},@"STO_CUDA_ENTRY STV_DEFAULT"\n'
               f'{key}:\n.text.{key}:\n')
    banks = ({0: 3}, {0: 0}, {SIZES[i]-16: 4}, {0: 4, 16: 4, 32: 3})[i]
    body = b"".join(instruction(pc, banks.get(pc)) for pc in range(0, SIZES[i], 16))
    return heading.encode()+body+f"{end}:\n\n\n".encode()


SECTIONS = tuple(section(i) for i in range(4))
TEXT = PRE+b"".join(SECTIONS)+POST
EXPECTED_HITS = {KEYS[i] for i in (0, 2, 3)}


def replace(blob, old, new):
    if old not in blob:
        raise RuntimeError(f"test token missing: {old!r}")
    return blob.replace(old, new, 1)


class ReaderTests(unittest.TestCase):
    def refusal(self, label, call, *args):
        with self.subTest(case=label):
            with self.assertRaises(ValueError, msg=label) as raised:
                call(*args)
            message = str(raised.exception)
            print(f"{label}: {message!r}"[:170])
            self.assertTrue(message.strip(), "expected a diagnostic")

    def test_valid_inventory(self):
        for warnings in [b"", WARNINGS]:
            with self.subTest(warnings=bool(warnings)):
                self.assertEqual(api["inventory"](DATA, warnings, IMAGE), EXPECTED)

    def test_inventory_metadata(self):
        # GNU readelf may omit the CUDA-specific visibility annotation.
        plain = DATA.replace(b"[<other>: 10]    ", b"")
        self.assertEqual(api["inventory"](plain, WARNINGS, IMAGE), EXPECTED)
        first = KEYS[0].encode()
        for label, before, after in [
            ("extra function fields", b"    10 "+first, b"    10 unrelated 10 "+first),
            ("unknown function metadata", b"[<other>: 10]", b"[<other>: a0]"),
            ("extra visibility token", b"DEFAULT [<other>: 10]", b"DEFAULT extra [<other>: 10]"),
            ("wrong SECTION label", b"   10 .text."+first, b"   10 .text.unknown"),
            ("wrong SECTION binding", b"SECTION LOCAL  DEFAULT   10", b"SECTION GLOBAL DEFAULT   10"),
            # Shift only the last code section so the ranges remain disjoint and in bounds.
            ("unaligned text offset", b"002100 000600", b"002101 000600"),
        ]:
            self.refusal(label, api["inventory"], replace(DATA, before, after), b"", IMAGE)

    def test_nonfunction_aliases(self):
        # Reuse a non-code symbol slot to preserve table totals and symbol numbering.
        old = b"    4 OBJECT  LOCAL  DEFAULT    9 io_counter"
        for kind in (b"NOTYPE  GLOBAL", b"NOTYPE  LOCAL ", b"OBJECT  GLOBAL", b"NOTYPE  WEAK  "):
            alias = b"    0 "+kind+b" DEFAULT   10 visible_alias"
            self.refusal(kind.decode().strip()+" text alias", api["inventory"],
                         replace(DATA, old, alias), WARNINGS, IMAGE)

    def test_symbol_columns(self):
        old = b"    4 OBJECT  LOCAL  DEFAULT    9 io_counter"
        text = b"    0 SECTION LOCAL  DEFAULT   10 .text."+KEYS[0].encode()
        alias = b"    0 NOTYPE  GLOBAL DEFAULT "
        annotated = alias+b"[<other>: a0] "
        # The Ndx is 9 (data), so optional CUDA annotation is harmless here.
        good = b"    0 NOTYPE  WEAK   DEFAULT [<other>: a0]    9 data_alias"
        self.assertEqual(api["inventory"](replace(DATA, old, good), WARNINGS, IMAGE), EXPECTED)
        for label, candidate in [
            ("duplicate SECTION symbol", text),
            ("unnamed text alias", alias+b"10 "),
            ("multi-token text alias", alias+b"10 bad name"),
            ("annotated text alias", annotated+b"10 two tokens"),
            ("annotated unnamed alias", annotated+b"10 "),
            ("missing annotated index", annotated.rstrip()),
            ("misleading trailing index", alias+b"10 other 9 data_alias"),
            ("extra SECTION fields", text+b" extra"),
        ]:
            self.refusal(label, api["inventory"], replace(DATA, old, candidate), WARNINGS, IMAGE)

    def test_warnings(self):
        lines = WARNINGS.splitlines(keepends=True)
        for label, text in [
            ("incomplete warnings", b"".join(lines[:-1])),
            ("duplicate warning", WARNINGS+lines[-1]),
            ("unordered warnings", b"".join(reversed(lines))),
            ("wrong warning symbol", replace(WARNINGS, b"(8)", b"(10)")),
            ("unrecognized warning", b"readelf: Warning: unexpected input\n"),
        ]:
            self.refusal(label, api["inventory"], DATA, text, IMAGE)

    def test_inventory_refusals(self):
        first = KEYS[0].encode()
        row = next(t for t in DATA.splitlines(True) if t.startswith(b"  [10]"))
        symbol = next(t for t in DATA.splitlines(True) if t.startswith(b"     8:"))
        for label, data in [
            ("empty inventory", b""),
            ("second symbol table", DATA+b"Symbol table '.dynsym' contains 0 entries:\n"),
            ("mismatched section count", replace(DATA, b"14 section headers", b"15 section headers")),
            ("mismatched symbol count", replace(DATA, b"12 entries", b"11 entries")),
            ("missing section", replace(DATA, row, b"")),
            ("duplicate code section", DATA.replace(row, row*2)),
            ("missing global function", replace(DATA, symbol, b"")),
            ("duplicate global function", DATA+symbol),
            ("duplicate name", DATA.replace(KEYS[1].encode(), first)),
            ("function alias", replace(DATA, b"    4 OBJECT  LOCAL  DEFAULT    9 io_counter",
                                       b" 1536 FUNC    GLOBAL DEFAULT [<other>: 10]   10 alias")),
            ("nonzero entry offset", replace(DATA, b"0000000000000000  1536 FUNC",
                                             b"0000000000000010  1536 FUNC")),
            ("wrong section link", replace(DATA, b"AX  3   8", b"AX  2   8")),
            ("mismatched symbol name", replace(DATA, b"    10 "+first, b"    10 wrongname")),
            ("unsupported executable", replace(DATA, b".text."+first, b".unknown."+first)),
            ("unaligned text length", replace(DATA, b"001000 000600", b"001000 000601")),
            ("zero text length", replace(DATA, b"001000 000600", b"001000 000000")),
            ("malformed text name", DATA.replace(first, b"name,second")),
            ("non-ASCII symbol", DATA.replace(first, b"name\xff")),
            ("duplicate symbol index", replace(DATA, b"     9:", b"     8:")),
            ("not global", replace(DATA, b"FUNC    GLOBAL", b"FUNC    WEAK  ")),
            ("undefined function", replace(DATA, b"    10 "+first, b"   UND "+first)),
            ("wrong symbol size", replace(DATA, b" 1536 FUNC", b" 1520 FUNC")),
            ("wrong text info index", replace(DATA, b"AX  3   8", b"AX  3  10")),
            ("overlap", replace(DATA, b"001600 000580", b"001580 000580")),
            ("invalid name", DATA.replace(first, b"invalid name")),
        ]:
            self.refusal(label, api["inventory"], data, b"", IMAGE)
        self.refusal("code beyond EOF", api["inventory"], DATA, WARNINGS, OFFSETS[-1]+SIZES[-1]-1)

    def test_markers(self):
        for i, key in enumerate(KEYS):
            with self.subTest(key=key):
                self.assertEqual(api["parse"](io.BytesIO(PRE+SECTIONS[i]+POST), {key: EXPECTED[key]}),
                                 EXPECTED_HITS & {key})
        for order in [SECTIONS, SECTIONS[::-1]]:
            self.assertEqual(api["parse"](io.BytesIO(PRE+b"".join(order)+POST), EXPECTED), EXPECTED_HITS)

    def test_parse_refusals(self):
        pair = instruction(16)
        for label, stream in [
            ("empty listing", b""),
            ("wrong target", replace(TEXT, b"sm_90a", b"sm_80")),
            ("second target", PRE+TEXT),
            ("orphan instruction", PRE+instruction(0)+b"".join(SECTIONS)+POST),
            ("orphan marker", TEXT+b"c[0x3]\n"),
            ("unexpected plain row", TEXT+b"unexpected data\n"),
            ("missing half-pair", replace(TEXT, b"/* 0x000fe20000000800 */", b"")),
            ("truncated tail word", TEXT[:TEXT.rindex(b"/* 0x000fe20000000800 */")+10]),
            ("invalid section flags", replace(TEXT, b'"ax",@progbits', b'"a",@progbits')),
            ("duplicate terminal pair", replace(TEXT, instruction(SIZES[0]-16),
                                               instruction(SIZES[0]-16)*2)),
            ("swapped addresses", replace(TEXT, instruction(16)+instruction(32),
                                          instruction(32)+instruction(16))),
            ("unassigned name", TEXT.replace(KEYS[0].encode(),b"_Zother")),
            ("missing section", replace(TEXT, SECTIONS[0], b"")),
            ("duplicate section", replace(TEXT, SECTIONS[0], SECTIONS[0]*2)),
            ("missing full pair", replace(TEXT, pair, b"")),
            ("duplicate full pair", replace(TEXT, pair, pair*2)),
            ("bad offset", replace(TEXT, b"/*0010*/", b"/*0000*/")),
            ("incomplete word", replace(TEXT, b"0x00000a00ff017b82", b"0x00000a00ff01")),
            ("truncate last function", TEXT[:TEXT.rindex(b"/*0570*/")]),
        ]:
            self.refusal(label, api["parse"], io.BytesIO(stream), EXPECTED)

    def test_groups(self):
        self.refusal("too few entries", api["groups"], {KEYS[0]: EXPECTED[KEYS[0]]}, 2)
        for jobs in (1, 2, 4):
            with self.subTest(jobs=jobs):
                original = dict(EXPECTED)
                result = api["groups"](original, jobs)
                self.assertIsInstance(result, list)
                self.assertTrue(1 <= len(result) <= jobs)
                merged = {}
                for part in result:
                    self.assertIsInstance(part, dict)
                    self.assertTrue(part)
                    self.assertTrue(merged.keys().isdisjoint(part))
                    merged.update(part)
                self.assertEqual(merged, EXPECTED)


if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise SystemExit("pass path to warp-indexed.py")
    with patch("subprocess.Popen", side_effect=AssertionError("no external tools")):
        api = runpy.run_path(str(Path(sys.argv[1])))
        unittest.main(argv=[sys.argv[0]], verbosity=2)
