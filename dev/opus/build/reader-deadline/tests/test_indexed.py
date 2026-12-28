"""Offline contract checks for a compiler reader. No CUDA or ELF files required.

Run python3 -IBS test_indexed.py path/to/warp-indexed.py
"""
from contextlib import nullcontext
import io
from pathlib import Path
import runpy
import sys
import unittest
from types import SimpleNamespace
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



# Expand the last code section while keeping host file ranges disjoint.
# Main symbols retain their original sh_info-selected IDs 8, 9, 10, 11.
LARGE = 0x1580
MAIN = {**EXPECTED, KEYS[3]: (11, LARGE)}


def function_row(number, start, size, binding, ndx, name):
    return (f"{number:6}: {start:016x} {size:5} FUNC    {binding:<6} DEFAULT"
            f"   {ndx:>3} {name}\n").encode()


def helper_inventory(undefined="GLOBAL", secondary_start=0x1000, secondary_length=224):
    blob = replace(DATA, b"offset 0x3000", b"offset 0x5000")
    blob = replace(blob, b"000640 000120 18      2  12", b"000a00 000180 18      2  16")
    blob = replace(blob, b"contains 12 entries", b"contains 16 entries")
    blob = replace(blob, b"002100 000600", b"002100 001580")
    blob = replace(blob, b"    11: 0000000000000000  1536 FUNC    GLOBAL",
                   b"    11: 0000000000000000  5504 FUNC    LOCAL ")
    # The first two helpers intentionally occur in reverse address order and
    # meet at exactly 0x10e0. The first ends at the containing section's end.
    blob += function_row(12, 0x10e0, 1184, "WEAK", 13, "_Z4taili")
    blob += function_row(13, secondary_start, secondary_length, "WEAK", 13, "_Z4mulhi")
    blob += function_row(14, 0x80, 64, "WEAK", 10, "_Z4biasi")
    blob += function_row(15, 0, 0, undefined, "UND", "_Z4extfi")
    return blob


# Two synthetic 0x480-byte sections mirror the recorded LOCAL helper spans.
# One helper precedes its main symbol, and two follow theirs.
LOCAL_NAME = "$"+KEYS[0]+"$_Z6muladdILi1EEfffi"
LOCAL_MAIN = {**MAIN, KEYS[0]: (8, 0x480), KEYS[1]: (9, 0x480)}


def nested_inventory():
    blob = helper_inventory()
    for i in (0, 1):
        blob = replace(blob, f"{OFFSETS[i]:06x} {SIZES[i]:06x}".encode(),
                       f"{OFFSETS[i]:06x} 000480".encode())
        blob = replace(blob, f"{i+8}: 0000000000000000 {SIZES[i]:5} FUNC".encode(),
                       f"{i+8}: 0000000000000000  1152 FUNC".encode())
    for num, start, length, section_id, helper in (
        (3, 0x130, 848, 10, LOCAL_NAME),
        (14, 0x150, 480, 11, "$"+KEYS[1]+"$_Z6muladdILi0EEfffi"),
        (15, 0x330, 336, 11, "$"+KEYS[1]+"$_Z9secondaryILi9EEffi"),
    ):
        row = next(line for line in blob.splitlines(True) if line.startswith(f"{num:6}:".encode()))
        blob = replace(blob, row, function_row(num, start, length, "LOCAL", section_id, helper))
    return blob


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


    def test_contained_helpers(self):
        for undefined in ("GLOBAL", "WEAK"):
            for warnings in (WARNINGS, b""):
                with self.subTest(undefined=undefined, warnings=bool(warnings)):
                    records = api["inventory"](helper_inventory(undefined), warnings, IMAGE)
                    self.assertEqual(records, MAIN)
                    for jobs in (1, 2, 4):
                        parts = api["groups"](records, jobs)
                        ids = [number for g in parts for number, length in g.values()]
                        self.assertEqual(sorted(ids), [8, 9, 10, 11])
                        self.assertEqual(sum(n for g in parts for _, n in g.values()), 9856)
        # Equal relative offsets are harmless in different sections.
        different = helper_inventory(secondary_start=0x80, secondary_length=64)
        self.assertEqual(api["inventory"](different, WARNINGS, IMAGE), MAIN)

    def test_nested_local_helpers(self):
        local = replace(helper_inventory(), b"1184 FUNC    WEAK  ", b"1184 FUNC    LOCAL ")
        self.assertEqual(api["inventory"](local, WARNINGS, IMAGE), MAIN)
        data = nested_inventory()
        self.assertEqual(api["inventory"](data, WARNINGS, IMAGE), LOCAL_MAIN)
        for label, old, new in [
            ("local zero-offset alias", b"0130   848 FUNC", b"0000   848 FUNC"),
            ("local unaligned start", b"0130   848 FUNC", b"012f   848 FUNC"),
            ("local beyond section", b"0130   848 FUNC", b"0130   864 FUNC"),
            ("local helper overlap", b"0150   480 FUNC", b"0150   496 FUNC"),
            ("local unaligned size", b"0150   480 FUNC", b"0150   479 FUNC"),
            ("local helper name collision", LOCAL_NAME.encode(), KEYS[0].encode()),
        ]:
            self.refusal(label, api["inventory"], replace(data, old, new), b"", IMAGE)
        head = SECTIONS[0].split(instruction(0, 3), 1)[0]
        chunks = [PRE, head]
        for pc in range(0, 0x480, 16):
            if pc == 0x130:
                chunks.append((f"        .type           {LOCAL_NAME},@function\n"
                               f"        .size           {LOCAL_NAME},(.L_x_2 - {LOCAL_NAME})\n"
                               f"{LOCAL_NAME}:\n").encode())
            chunks.append(instruction(pc, 4 if pc == 0x130 else None))
        chunks.extend([b".L_x_2:\n", POST])
        key = KEYS[0]
        self.assertEqual(api["parse"](io.BytesIO(b"".join(chunks)), {key: LOCAL_MAIN[key]}), {key})

    def test_decorated_main_names(self):
        old = KEYS[0]
        for key in ("$entry", "entry.42", "$entry.42$sub"):
            with self.subTest(name=key):
                data = DATA.replace(old.encode(), key.encode())
                names = api["inventory"](data, WARNINGS, IMAGE)
                self.assertEqual(names, {(key if k == old else k): v for k,v in EXPECTED.items()})
                listing = TEXT.replace(old.encode(), key.encode())
                self.assertEqual(api["parse"](io.BytesIO(listing), names), (EXPECTED_HITS-{old})|{key})
        for bad in (b"bad+symbol", b"bad identifier"):
            self.refusal("unsafe main name "+bad.decode(), api["inventory"],
                         DATA.replace(old.encode(), bad), b"", IMAGE)
            self.refusal("unsafe section name "+bad.decode(), api["parse"],
                         io.BytesIO(TEXT.replace(old.encode(), bad)), EXPECTED)

    def test_helper_refusals(self):
        data = helper_inventory()
        for label, before, after in [
            ("duplicate helper index", b"    13: 0000000000001000", b"    12: 0000000000001000"),
            ("entry/helper index collision", b"    12: 00000000000010e0", b"    11: 00000000000010e0"),
            ("helper selected by sh_info", b"AX  3  11", b"AX  3  12"),
            ("undefined selected by sh_info", b"AX  3  11", b"AX  3  15"),
            ("WEAK zero-offset entry", b"5504 FUNC    LOCAL ", b"5504 FUNC    WEAK  "),
            ("helper same name as entry", b"_Z4taili", KEYS[0].encode()),
            ("undefined same name as entry", b"_Z4extfi", KEYS[3].encode()),
            ("global nonentry", b"1184 FUNC    WEAK  ", b"1184 FUNC    GLOBAL"),
            ("helper with entry annotation", b"13 _Z4taili", b"[<other>: 10] 13 _Z4taili"),
            ("helper at entry offset", b"00000000000010e0", b"0000000000000000"),
            ("helper outside section", b"10e0  1184 FUNC", b"10e0  1200 FUNC"),
            ("misaligned helper offset", b"0000000000001000   224", b"0000000000000ff1   224"),
            ("misaligned helper length", b"1000   224 FUNC", b"1000   223 FUNC"),
            ("zero-length helper", b"1000   224 FUNC", b"1000     0 FUNC"),
            ("helper in metadata", b"13 _Z4taili", b" 7 _Z4taili"),
            ("helper unowned", b"13 _Z4taili", b"99 _Z4taili"),
            ("short local entry", b"5504 FUNC    LOCAL", b"5488 FUNC    LOCAL"),
            ("shifted local entry", b"0000000000000000  5504", b"0000000000000010  5488"),
            ("short global entry", b"1408 FUNC    GLOBAL", b"1392 FUNC    GLOBAL"),
            ("undefined nonzero offset", b"15: 0000000000000000", b"15: 0000000000000010"),
            ("undefined nonzero size", b"0000     0 FUNC    GLOBAL", b"0000    16 FUNC    GLOBAL"),
            ("undefined annotated entry", b"UND _Z4extfi", b"[<other>: 10] UND _Z4extfi"),
        ]:
            self.refusal(label, api["inventory"], replace(data, before, after), b"", IMAGE)
        self.refusal("overlapping helpers", api["inventory"],
                     helper_inventory(secondary_length=240), WARNINGS, IMAGE)
        self.refusal("local undefined function", api["inventory"],
                     helper_inventory("LOCAL"), WARNINGS, IMAGE)
        weak = helper_inventory("WEAK")
        for label, token, changed in [
            ("weak undefined offset", b"15: 0000000000000000", b"15: 0000000000000010"),
            ("weak undefined size", b"0000     0 FUNC    WEAK", b"0000    16 FUNC    WEAK"),
        ]:
            self.refusal(label, api["inventory"], replace(weak, token, changed), b"", IMAGE)

    def test_command_indices(self):
        for fixture in (helper_inventory, nested_inventory):
            with self.subTest(layout=fixture.__name__):
                self.check_command_indices(fixture())

    def check_command_indices(self, data):
        # Model one larger section to reach scan_main. No files or processes.
        # The command probe uses the real inventory and grouping functions.
        data = replace(data, b"offset 0x5000", b"offset 0x204000")
        data = replace(data, b"002100 001580", b"002100 200000")
        data = replace(data, b"5504 FUNC    LOCAL", b"0x200000 FUNC    LOCAL")
        image = SimpleNamespace(name="mock.1.sm_90a.cubin", is_file=lambda: True,
                                is_symlink=lambda: False, stat=lambda: SimpleNamespace(st_size=0x210000))
        directory = SimpleNamespace(iterdir=lambda: iter((image,)))
        scratch = SimpleNamespace(TemporaryDirectory=lambda: nullcontext(directory), TemporaryFile=io.BytesIO)
        requests = []

        def run(cmd, **kwargs):
            if cmd[0] == "cuobjdump":
                return SimpleNamespace(stdout=b"Extracting ELF file    1: mock.1.sm_90a.cubin\n", stderr=b"")
            self.assertEqual(cmd, ["readelf", "-sSW", image])
            return SimpleNamespace(stdout=data, stderr=WARNINGS)

        def popen(cmd, **kwargs):
            self.assertEqual(cmd[0], "nvdisasm")
            ids = [int(token) for token in cmd[cmd.index("-fun")+1].split(",")]
            requests.append(ids)
            return nullcontext(SimpleNamespace(stdout=ids, wait=lambda: 0, kill=lambda: None))

        def check_request(ids, part):
            self.assertEqual(sorted(ids), sorted(number for number, _ in part.values()))
            return set(part)

        scan = api["scan_main"]
        tools = SimpleNamespace(run=run, Popen=popen, DEVNULL=None, PIPE=None)
        with patch.dict(scan.__globals__, {"sp": tools, "Path": lambda p: p,
                                          "tempfile": scratch, "parse": check_request}):
            model = SimpleNamespace(resolve=lambda: "mock.o")
            self.assertEqual(scan(model, set(KEYS), 2), set(KEYS))
        self.assertEqual(len(requests), 2)
        self.assertEqual(sorted(i for request in requests for i in request), [8, 9, 10, 11])

    def test_helper_marker_attribution(self):
        # Inline helper labels do not start another section. Only a helper
        # instruction carries a direct bank tag, attributed to its owner.
        key = KEYS[3]
        heading = SECTIONS[3].split(instruction(0, 4), 1)[0]
        heading = heading.replace(b".global", b".local")
        chunks = [PRE, heading]
        for pc in range(0, LARGE, 16):
            if pc in (0x1000, 0x10e0):
                chunks.append(b"_Z4mulhi:\n" if pc == 0x1000 else b"_Z4taili:\n")
            chunks.append(instruction(pc, 3 if pc == 0x10e0 else None))
        raw = b"".join(chunks)+b".L_x_5:\n"+POST
        self.assertEqual(api["parse"](io.BytesIO(raw), {key: MAIN[key]}), {key})
        self.refusal("truncated helper body", api["parse"],
                     io.BytesIO(replace(raw, instruction(LARGE-16), b"")), {key: MAIN[key]})
        extra = SECTIONS[0].replace(KEYS[0].encode(), b"_Z4taili")
        self.refusal("extra standalone helper", api["parse"],
                     io.BytesIO(raw+extra), {key: MAIN[key]})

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
