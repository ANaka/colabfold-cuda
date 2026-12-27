"""Check the inert toy's GNU x86-64 text reports. No objects or executables are opened."""
import argparse
import itertools
import re
import sys
from pathlib import Path

CONFIG = "__cudaPushCallConfiguration"
CALLERS = ("submit_old", "submit_new", "submit_target")
# Host stub spellings emitted by nvcc for this toy's three unsigned-pointer functions.
STUB = {"mark_old": "_Z27__device_stub__Z8mark_oldPjPj",
        "mark_new": "_Z27__device_stub__Z8mark_newPjPj",
        "mark_peer": "_Z28__device_stub__Z9mark_peerPjPj"}
NAMES = {**{s: k for k, s in STUB.items()}, CONFIG: CONFIG}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def image(reg, sass, arch):
    pairs = re.findall(r"__cudaRegisterEntry\(\w+,\s*\(\(void \( \*\)\(unsigned \*\)\)(\w+)\),\s*(\w+),\s*\(-1\)\);", reg)
    require(reg.count("__cudaRegisterEntry(") == 3 and sorted(pairs) == sorted((n, n) for n in STUB),
            "registration names")
    for name, stub in STUB.items():
        body = re.findall(r"void " + stub[4:-2] + r"\([^;{}]+\)\s*\{([^{}]+)\}", reg)
        require(len(body) == 1 and re.findall(r"__cudaLaunch\(.*?\)(mark_\w+)\)", body[0]) == [name],
                "stub mapping for " + name)
    require(re.findall(r"(?m)^arch = (\S+)", sass) == [arch], "unexpected device image")
    names = re.split(r"Function\s*:\s*(\S+)", sass)
    require(sorted(names[1::2]) == sorted(STUB) and all("STG" in b and "EXIT" in b for b in names[2::2]),
            "device entry names or missing code")


def symbols(text, linked, filtered=False):
    if filtered:  # Explicit opt-in for a linked symbol excerpt. No claims about other symbols.
        require(linked and all(re.fullmatch(r"\s*\d+: .*(?:submit_|mark_old|mark_peer|mark_new|__cudaPushCallConfiguration).*",
                                       line) for line in text.splitlines()), "unexpected filtered row")
    else:
        kind = r"(EXEC|DYN)" if linked else "REL"
        require("ELF64" in text and "little endian" in text and "X86-64" in text and
                re.search(r"Type:\s+" + kind + r"\b", text), "expected x86-64 ELF")
        table = text.split("Symbol table '.symtab' contains ")
        require(len(table) == 2, "need a single .symtab")
        text = table[1]
    rows = re.findall(r"(?m)^ *([0-9]+): +([0-9a-f]+) +(\d+) +(\w+) +(\w+) +\w+ +(\w+) +(\S+)", text)
    require(len({r[0] for r in rows}) == len(rows), "duplicate symbol number")
    result = {}
    for name in set(CALLERS) | set(STUB) | set(NAMES):
        hits = [row for row in rows if row[-1] == name]
        require(len(hits) == 1, "missing or duplicate " + name)
        num, val, size, typ, bind, sec, _ = hits[0]
        if not linked and name == CONFIG:
            require(sec == "UND", "expected external configuration call")
        else:
            require(typ == "FUNC" and sec.isdigit() and int(size) > 0 and
                    (bind == "GLOBAL" or linked and bind == "LOCAL"), "unexpected definition " + name)
            lo, hi = int(val, 16), int(val, 16) + int(size)
            for _, v, n, t, _, s, other in rows:
                if t == "FUNC" and sec == s and name != other:
                    require(int(v, 16) >= hi or int(v, 16) + int(n) <= lo, "overlapping " + name)
        result[name] = (int(num), int(val, 16), int(size), sec)
    return result


def relocations(elf, obj, caller):
    _, start, size, index = obj[caller]
    sections = {n: row.split() for n, row in re.findall(r"(?m)^\s*\[\s*(\d+)\]\s+(.+)$", elf)}
    section = sections[index]
    if caller == "submit_target":
        require(section[0] == ".text.fixture", "unexpected toy caller section")
    require(section[1] == "PROGBITS" and "X" in section[6] and start + size <= int(section[4], 16),
            "caller section extent")
    tables = [r for r in sections.values() if r[1] in ("REL", "RELA") and r[-2] == index]
    require(len(tables) == 1 and tables[0][1] == "RELA" and sections[tables[0][-3]][0] == ".symtab",
            "caller relocation section")
    heads = elf.split("Relocation section '" + tables[0][0] + "'")
    require(len(heads) == 2, "caller relocation report")
    lines = heads[1].split("\n\n")[0].splitlines()[2:]
    require(len(lines) * 24 == int(tables[0][4], 16), "relocation count")
    refs = {}
    for line in lines:
        off, info, kind, val, name, sign, add = line.split()
        site = int(off, 16) - start
        if 0 <= site < size:
            require(name in NAMES and kind == "R_X86_64_PLT32" and (sign, add) == ("-", "4")
                    and int(info, 16) == (obj[name][0] << 32 | 4) and int(val, 16) == obj[name][1]
                    and site not in refs, "unexpected caller relocation")
            refs[site] = name
    return section[0], refs


def instructions(text, caller, symbol, section=None):
    _, start, size, _ = symbol
    block = text.split(f" <{caller}>:\n")
    require(len(block) == 2 and int(block[0].split()[-1], 16) == start, "caller label")
    if section:
        require(block[0].rsplit("Disassembly of section ", 1)[-1].startswith(section + ":"), "caller section")
    code = {}
    offset = 0
    for line in block[1].split("\n\n")[0].splitlines():
        addr, raw, asm = line.split("\t", 2)
        data = bytes.fromhex(raw)
        require(int(addr.strip().rstrip(":"), 16) == start + offset and data, "disassembly gap")
        code[offset] = (data, asm.strip())
        offset += len(data)
    require(offset == size, "incomplete caller")
    return code


def calls(caller, before, after, refs, linked):
    # Only call displacement fields may change when linking the three small launchers.
    require(before.keys() == after.keys(), "instruction boundaries")
    sites = {}
    for pc, (raw, asm) in after.items():
        old, op = before[pc]
        if asm.split()[0] in ("call", "callq"):
            require(old == b"\xe8\0\0\0\0" and op.split()[0] == asm.split()[0] and len(raw) == 5 and
                    raw[0] == 0xe8 and pc + 1 in refs, "expected E8 with direct relocation")
            target = refs[pc + 1]
            dest = linked[caller][1] + pc + 5 + int.from_bytes(raw[1:], "little", signed=True)
            require(dest == linked[target][1] and asm.split()[1:] == [f"{dest:x}", f"<{target}>"],
                    "linked destination")
            sites[pc] = NAMES[target]
        else:
            require(raw == old and op.split()[0] == asm.split()[0], "unexpected linker change")
    require(len(sites) == len(refs), "non-call relocation")

    # Enumerate the toy's configuration-success/failure branches from the linked bytes.
    count = list(sites.values()).count(CONFIG)
    require(1 <= count <= 3 and len(sites) == count * 2, "configuration count")
    seen = set()
    for success in itertools.product((True, False), repeat=count):
        pc, path, trace, guards = 0, set(), [], 0
        while True:
            require(pc in after and pc not in path, "branch escapes caller or loops")
            path.add(pc)
            raw, asm = after[pc]
            step = pc + len(raw)
            if pc in sites:
                trace.append(sites[pc])
                if sites[pc] == CONFIG:
                    require(after[step][0] == b"\x85\xc0", "expected configuration test")
            elif raw == b"\xf3\x0f\x1e\xfa" and pc == 0 and asm == "endbr64":
                pass
            elif raw == b"\xc3":
                break
            elif raw[:1] in (b"\x74", b"\xeb", b"\xe9") or raw[:2] == b"\x0f\x84":
                conditional = raw[0] in (0x74, 0x0f)
                require(len(raw) == {0x74: 2, 0xeb: 2, 0xe9: 5, 0x0f: 6}[raw[0]] and
                        asm.split()[0] == ("je" if conditional else "jmp"), "branch coding")
                if conditional:
                    require(sites.get(pc - 7) == CONFIG and guards < count, "unexpected conditional")
                    guards += 1
                if not conditional or success[guards - 1]:
                    step += int.from_bytes(raw[2 if raw[0] == 0x0f else 1:], "little", signed=True)
            else:
                require(asm.split()[0] in ("mov", "movl", "push", "pop", "add", "sub", "test", "lea"),
                        "unsupported instruction")
            pc = step
        seen.update(path)
        if all(success):
            order = trace[1::2]
        expected = [name for ok, stub in zip(success, order) for name in ([CONFIG, stub] if ok else [CONFIG])]
        require(trace == expected and guards == count, "unexpected launch path")
    require(seen == after.keys(), "unreachable code")
    return order


def route(read, arch, filtered=False):
    image(read("registration.txt"), read("toy.sass.txt"), arch)
    elf = read("toy.elf.txt")
    obj, linked = symbols(elf, False), symbols(read("linked.txt"), True, filtered)
    dis = read("toy.dis.txt")
    for caller in CALLERS:
        section, refs = relocations(elf, obj, caller)
        pre = instructions(dis, caller, obj[caller], section)
        post = instructions(read("target.txt" if caller == "submit_target" else caller + ".txt"), caller, linked[caller])
        order = calls(caller, pre, post, refs, linked)
        if caller == "submit_target":
            return order
        require(order == [caller.replace("submit_", "mark_")], "outside caller changed")


def check(root, filtered=False):
    require(root.name in ("sm_75", "sm_90a"), "pass one sm_75 or sm_90a directory")
    results = [route(lambda file: (root / f"r{i}" / file).read_text(), root.name, filtered) for i in range(3)]
    validate(results)
    print(root.name, "(filtered linked symbols)" if filtered else "(full linked report)",
          "r0 peer+old, r1 peer+new, r2 rejected because both selected stubs are called")


def validate(results):
    require(results[:2] == [["mark_peer", "mark_old"], ["mark_peer", "mark_new"]], "wrong valid routes")
    require(results[2] == ["mark_peer", "mark_old", "mark_new"], "r2 did not isolate the extra selected call")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--filtered-linked", action="store_true", help="linked.txt is a toy symbol excerpt")
    args = parser.parse_args()
    try:
        check(args.directory, args.filtered_linked)
    except (ValueError, KeyError, OSError, IndexError) as exc:
        sys.exit(f"Inconclusive toy reports: {exc}")
