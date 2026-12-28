"""Optional main-pin review for large, trusted single-image CUDA objects.

Only a narrow GNU readelf / CUDA 13 sm_90a format is supported. Any mismatch
discards the whole attempt. The caller still has the original cuobjdump scan.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess as sp
import tempfile
import threading
import time


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inventory(data, warnings, image_bytes):
    """Return entry names with their numeric -fun index and code size."""
    headers = re.findall(rb"^There are (\d+) section headers,", data, re.M)
    tables = re.findall(rb"^Symbol table (.+)$", data, re.M)
    require(len(headers) == len(tables) == 1, "unexpected ELF tables")
    table = re.fullmatch(rb"'\.symtab' contains (\d+) entries:", tables[0])
    require(table, "unsupported symbol table")
    sections = {}
    labels = set()
    functions = {}
    helpers = {}
    other_names = set()
    ranges = []
    nsec = nsym = 0
    symtab = None
    for line in data.splitlines():
        section = re.match(rb"\s*\[\s*(\d+)\]\s+", line)
        if section:
            i = int(section[1])
            require(i == nsec, "section order")
            nsec += 1
            if i == 0:
                continue
            fields = line[section.end():].split()
            require(len(fields) in (9, 10), "unrecognized section")
            name, kind, address, offset, size, _, *flags, link, info, _ = fields
            if kind == b"SYMTAB":
                require(name == b".symtab" and symtab is None, "symbol tables")
                symtab = i
            if not name.startswith(b".text") and not (flags and b"X" in flags[0]):
                continue
            require(kind == b"PROGBITS" and flags == [b"AX"] and name.startswith(b".text."),
                    "unexpected executable section")
            start, length = int(offset, 16), int(size, 16)
            require(int(address, 16) == 0 and 0 < length and length % 16 == start % 16 == 0
                    and 0 < start < start + length <= image_bytes, "invalid text range")
            ranges.append((start, start + length))
            sections[i] = (name[6:], int(info), length, int(link))
            continue
        fields = line.split()
        if not fields or not fields[0].endswith(b":") or not fields[0][:-1].isdigit():
            continue
        require(len(fields) >= 7 and int(fields[0][:-1]) == nsym, "symbol order")
        nsym += 1
        column = 8 if fields[6] == b"[<other>:" else 6
        require(len(fields) > column, "missing symbol section")
        ndx = fields[column]
        if fields[3] != b"FUNC":
            if ndx.isdigit() and (i := int(ndx)) in sections:
                require(fields[3:6] == [b"SECTION", b"LOCAL", b"DEFAULT"] and i not in labels
                        and fields[column + 1:] == [b".text." + sections[i][0]], "unexpected text symbol")
                labels.add(i)
            continue
        name = fields[-1]
        number, start, size = nsym - 1, int(fields[1], 16), int(fields[2], 0)
        require(number and fields[5] == b"DEFAULT" and len(fields) == column + 2
                and re.fullmatch(rb"[a-zA-Z_$][\w.$]*", name), "unexpected function")
        if ndx == b"UND":
            require(fields[4] in (b"GLOBAL", b"WEAK") and column == 6 and start == size == 0,
                    "invalid undefined function")
            other_names.add(name)
            continue
        i = int(ndx)
        require(i in sections, "function outside code")
        if number == sections[i][1]:
            # Only sh_info names the entry. It owns the entire section, including helpers.
            require(fields[4] in (b"GLOBAL", b"LOCAL") and start == 0
                    and (column == 6 or fields[7] == b"10]"), "unexpected entry")
            functions[i] = (name, number, size, symtab)
        else:
            require(fields[4] in (b"WEAK", b"LOCAL") and column == 6 and start % 16 == size % 16 == 0
                    and 0 < start < start + size <= sections[i][2], "unexpected helper")
            helpers.setdefault(i, []).append((start, start + size))
            other_names.add(name)
    require(nsec == int(headers[0]) and nsym == int(table[1]), "incomplete ELF tables")
    require(symtab and functions and functions == sections, "inconsistent function inventory")
    require(other_names.isdisjoint(k for k, _, _, _ in functions.values()), "ambiguous entry name")
    for spans in [ranges, *helpers.values()]:
        spans.sort()
        require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "overlapping code ranges")
    # binutils 2.42 warns on CUDA's use of sh_info for the function symbol.
    if warnings:
        expected = [f"readelf: Warning: [{i}]: Unexpected value ({s}) in info field.".encode()
                    for i, (_, s, _, _) in sections.items()]
        require(warnings.splitlines() == expected, "unexpected readelf diagnostics")
    result = {k.decode("ascii"): (s, n) for k, s, n, _ in functions.values()}
    require(len(result) == len(functions), "duplicate function names")
    return result


def groups(symbols, jobs):
    loads = [0] * jobs
    parts = [{} for _ in loads]
    for name in sorted(symbols, key=lambda k: (-symbols[k][1], k)):
        i = loads.index(min(loads))
        parts[i][name] = symbols[name]
        loads[i] += symbols[name][1]
    require(all(parts), "too few functions")
    return parts


SECTION = re.compile(rb'\.section\s+\.text\.([a-zA-Z_$][\w.$]*),"ax",@progbits')
FIRST = re.compile(rb"/\*([0-9a-fA-F]+)\*/\s+[^/]+/\* 0x[0-9a-fA-F]{16} \*/")
SECOND = re.compile(rb"/\* 0x[0-9a-fA-F]{16} \*/")


def parse(lines, expected):
    """Check every section and instruction pair before accepting any markers."""
    refs = set()
    pending = expected.copy()
    current = None
    offset = size = 0
    require(next(lines, b"").split() == [b".target", b"sm_90a"], "unexpected target")
    for line in lines:
        row = line.strip()
        if row.startswith(b".section"):
            section = SECTION.fullmatch(row)
            require(section and offset == size, "unexpected or incomplete section")
            current = section[1].decode("ascii")
            require(current in pending, "unassigned or duplicate section")
            _, size = pending.pop(current)
            offset = 0
        elif row.startswith(b"/*"):
            word = FIRST.fullmatch(row)
            require(current and word and int(word[1], 16) == offset and offset < size
                    and SECOND.fullmatch(next(lines, b"").strip()), "incomplete instruction")
            offset += 16
            # Validate all words, but stop searching a section after its first hit.
            if current not in refs and row.find(b"[") >= 0:
                if row.find(b"c[0x3]") >= 0 or row.find(b"c[0x4]") >= 0:
                    refs.add(current)
        else:
            require((not row or row.startswith((b".", b"//")) or row.endswith(b":"))
                    and b"/*" not in row and b"c[0x3]" not in row and b"c[0x4]" not in row
                    and not row.startswith(b".target"), "unexpected disassembly")
    require(offset == size and not pending, "incomplete disassembly")
    return refs


def read_group(cmd, env, part, timeout=60):
    """Keep a timeout active during both streamed parsing and the final wait."""
    with tempfile.TemporaryFile() as log, sp.Popen(
        cmd, env=env, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=log
    ) as proc:
        timer = None
        try:
            deadline = time.monotonic() + timeout
            timer = threading.Timer(timeout, proc.kill)
            try:
                timer.start()
            except RuntimeError as exc:
                raise ValueError("cannot start nvdisasm timer") from exc
            refs = parse(proc.stdout, part)
            status = proc.wait()
        except BaseException as exc:
            proc.kill()
            proc.wait()
            if isinstance(exc, ValueError) and time.monotonic() >= deadline:
                raise ValueError("nvdisasm timed out") from exc
            raise
        finally:
            if timer is not None and timer.ident is not None:
                timer.cancel()
                timer.join()
        require(time.monotonic() < deadline, "nvdisasm timed out")
        require(status == 0 and not log.tell(), "nvdisasm failed")
        return refs


def scan_main(raw, active, jobs):
    """No writes to the source or split. All child processes exit before fallback."""
    require(2 <= jobs <= 8, "invalid number of readers")
    env = dict(os.environ, LC_ALL="C")
    with tempfile.TemporaryDirectory() as tmp:
        run = sp.run(["cuobjdump", "-xelf", "all", raw.resolve()], cwd=tmp, env=env,
                     capture_output=True, check=True, timeout=60)
        files = list(Path(tmp).iterdir())
        require(len(files) == 1 and not run.stderr, "need a single image")
        image = files[0]
        require(image.is_file() and not image.is_symlink() and image.name.endswith(".sm_90a.cubin")
                and run.stdout.split() == [b"Extracting", b"ELF", b"file", b"1:", os.fsencode(image.name)],
                "unexpected image")
        elf = sp.run(["readelf", "-sSW", image], env=env, capture_output=True, check=True, timeout=60)
        symbols = inventory(elf.stdout, elf.stderr, image.stat().st_size)
        require(active <= symbols.keys(), "missing main entries")
        require(sum(n for _, n in symbols.values()) >= 2 * 1024**2, "small text sections")

        def read(part):
            indices = ",".join(map(str, sorted(s for s, _ in part.values())))
            cmd = ["nvdisasm", "-c", "-hex", "-fun", indices, image]
            return read_group(cmd, env, part)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            return set.union(*pool.map(read, groups(symbols, jobs))) & active
