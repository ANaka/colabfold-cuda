#!/usr/bin/env python3
"""Build a fresh Hopper CUDA split from trusted local sources. Never runs the target."""

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import time
import threading
import zlib

HERE = Path(__file__).resolve().parent
pins = runpy.run_path(str(HERE / "warp-pins.py"))
stage = runpy.run_path(str(HERE / "warp-stage.py"))
ensure = pins["ensure"]


def split_args(args):
    result, start, depth = [], 0, 0
    for i, c in enumerate(args):
        depth += (c in "<(") - (c in ">)")
        if c == "," and not depth:
            result.append(args[start:i].strip())
            start = i + 1
    if args[start:].strip():
        result.append(args[start:].strip())
    return result


def family_hints(path):
    """Read a portable first-pass prediction, never declarations or objects."""
    def unique(items):
        obj = dict(items)
        ensure(len(obj) == len(items), "Duplicate family hint field")
        return obj

    return validate_family(json.loads(pins["text"](path), object_pairs_hook=unique))


def validate_family(seed):
    ensure(isinstance(seed, dict) and set(seed) == {"positive", "family", "mixed"}, "Invalid family hints")
    for key, values in seed.items():
        pattern = r"(?:\w+::)*\w+" if key == "family" else r"_Z[A-Za-z_0-9]+"
        ensure(isinstance(values, list) and all(isinstance(v, str) and re.fullmatch(pattern, v) for v in values),
               "Invalid family hints for " + key)
        ensure(len(values) == len(set(values)), "Duplicate family hints for " + key)
    keep, side, mixed = (set(seed[k]) for k in ("positive", "family", "mixed"))
    ensure(side or mixed, "Missing side hints")
    ensure(keep.isdisjoint(mixed), "Conflicting ownership hints")
    return keep, (side, mixed)


def template_rows(stub, n, keep, families):
    """Fable's extern-template partition. Keep CUDA's by-value const attribute."""
    ready, recovered = pins["entries"](stub)
    if recovered:
        print(f"Recovered {len(recovered)} buffered registrations from launch wrappers", flush=True)
    matches = ready + recovered
    names = [entry[2] for entry in matches]
    plain = sp.run(
        ["c++filt", "--no-strip-underscore"], input="\n".join(names) + "\n", check=True, capture_output=True, text=True
    ).stdout.splitlines()
    ensure(len(plain) == len(names), "Demangler count differs")

    # Template specializations often share both the demangled parameters and
    # the original cast. Reuse the rendered string only within this assignment.
    @lru_cache(maxsize=256)
    def parameters(types, sig):
        args, original = split_args(types), split_args(sig)
        if len(args) != len(original):
            return None
        ps = [
            ("const __grid_constant__ " if s.startswith("const ") and "*" not in s and "&" not in s else "")
            + p
            for p, s in zip(args, original)
        ]
        return ", ".join(ps)

    rows = []
    seen = set()
    for (sig, _, name), desc in zip(matches, plain):
        if name in seen:
            continue
        seen.add(name)
        m = re.fullmatch(r"void ([^(]*<.*>)\((.*)\)", desc)
        if not m:
            continue
        ps = parameters(m[2], sig)
        if ps is None:
            continue
        decl = "extern template __global__ void " + m[1] + "(" + ps + ");\n"
        pin = name in keep
        if families is not None:
            # New specializations go to main unless their entire family previously lived on the side.
            # Keep exact side names for families that previously had mixed ownership.
            side, mixed = families
            pin |= name not in mixed and m[1].partition("<")[0] not in side
        rows.append((decl, name, 0 if pin else 1 + zlib.crc32(name.encode()) % n))
    ensure(rows, "No template declarations")
    return len(names), rows


def assign(stub, out, n, keep, families=None):
    # Release the demangler output and parameter cache before building includes.
    registrations, rows = template_rows(stub, n, keep, families)
    rows.sort(key=lambda t: t[0])
    # Group indices once in declaration order. Each include omits its own
    # definitions, while its symbol file lists just those definitions.
    owned = [[] for _ in range(n + 1)]
    declarations = []
    for idx, (decl, _, owner) in enumerate(rows):
        owned[owner].append(idx)
        declarations.append(decl)
    for part, indices in enumerate(owned):
        lines = declarations.copy()
        for idx in indices:
            lines[idx] = ""
        (out / f"part{part}.inc").write_text("".join(lines))
        (out / f"part{part}.syms").write_text("".join(rows[idx][1] + "\n" for idx in indices))
    print(
        registrations,
        "registrations,",
        len(rows),
        "template declarations,",
        len(owned[0]),
        "assigned to main",
        flush=True,
    )


def replay(root):
    root = root.resolve(strict=True)
    folder, owners, _, _, keep = pins["inventory"](root)
    with tempfile.TemporaryDirectory(prefix="warp-assignment-") as tmp:
        out = Path(tmp)
        assign(folder / "stub.c", out, len(owners) - 1, keep)
        generated = list(out.iterdir())
        for part in generated:
            ensure(part.read_bytes() == (folder / part.name).read_bytes(), "Mismatch in " + part.name)
        print(len(generated), "partition files match")
    pins["audit"](root, "final")


def prepare(src, root, previous):
    src = src.resolve(strict=True)
    ensure(
        re.fullmatch(r"/[0-9A-Za-z_./+-]+", str(root)) and root.name not in ("", ".", ".."),
        "Use a simple absolute slot path",
    )
    ensure(not os.path.lexists(root) and src not in root.parents, "Need a new slot outside the source")
    if previous:
        pins["audit"](previous, "final")
        stage["stage"](previous, src, root)
        return
    initial = stage["snapshot"](src)
    root.mkdir(mode=0o700)
    for name, data in initial.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
    ensure(stage["snapshot"](root) == initial == stage["snapshot"](src), "Source changed during copy")
    return len(initial)


def build_host(root, count):
    host = root / stage["HOST"]
    sp.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-c",
            str(host.with_suffix(".cpp")),
            "-o",
            str(host),
        ],
        check=True,
    )
    return f"{count} source files, host SHA256 {hashlib.sha256(host.read_bytes()).hexdigest()}"


_INTERNAL_MOD_RE = re.compile(rb"_INTERNAL_[0-9a-fA-F]{8}_(\d+_[A-Za-z0-9_]+_)[0-9a-fA-F]{8}")


def normalized_gpu_sha256(path, *, ptx_module=None):
    """Hash a .gpu dump or PTX, excluding only slot-dependent names in PTX."""
    from io import BytesIO

    h = hashlib.sha256()
    if ptx_module is not None:
        # Use nvcc's exact internal namespace. Only its first ID varies by slot.
        module = b"_INTERNAL" + ptx_module
        prefix = b"_ZN%d_INTERNAL_" % len(module)
        old = prefix + ptx_module[1:]
        new = prefix + b"<PATH>" + ptx_module[9:]
    # Batch on LF boundaries. The module pattern cannot span a line.
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        while block := stream.read(1 << 20):
            if not block.endswith(b"\n"):
                block += stream.readline()
            if ptx_module is not None:
                h.update(block.replace(old, new))
                continue
            if b"#" in block:
                # BytesIO yields LF records lazily. Keep splitlines for bare CR and CRLF.
                lines = block.splitlines(keepends=True) if b"\r" in block else BytesIO(block)
                block = b"".join([line for line in lines if not line.startswith((b"# ", b"#line "))])
                del lines
            h.update(_INTERNAL_MOD_RE.sub(rb"_INTERNAL_<MOD>_\1<MOD>", block))
        after = os.fstat(stream.fileno())
        ensure(
            (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            "Device IR changed while hashing " + str(path),
        )
    return h.hexdigest()


def ptx_sha256(path):
    # The .gpu dump can omit launch attributes.
    ensure(path.is_file() and not path.is_symlink() and path.stat().st_size, f"Missing or empty {path}")
    ids = list(path.parent.glob("*.module_id"))
    ensure(len(ids) == 1 and not ids[0].is_symlink(), f"Expected one module ID for {path}")
    module = ids[0].read_bytes().strip()
    ensure(re.fullmatch(rb"_[0-9a-fA-F]{8}_(6_af3_cu|9_af3_sp_cu)_[0-9a-fA-F]{8}", module),
           f"Unrecognized module ID for {path}")
    return normalized_gpu_sha256(path, ptx_module=module)


def save_part_zero(keep_dir, folder, *, prepare_host_only=False):
    # Never pair a retry's object with an earlier attempt's metadata.
    stub, stamp = folder / "p0.stub.c", folder / "p0.gpu.sha256"
    stub.unlink(missing_ok=True)
    stamp.unlink(missing_ok=True)
    (folder / P0_PTX).unlink(missing_ok=True)
    registration = keep_dir / "af3_sp.cudafe1.stub.c"
    ir = keep_dir / "af3_sp.cudafe1.gpu"
    if all(p.is_file() and p.stat().st_size for p in (registration, ir)):
        shutil.copyfile(registration, stub)
        stamp.write_text(normalized_gpu_sha256(ir) + "\n")
        if prepare_host_only:
            # The private keep directory is emptied for every single-target p0 attempt.
            files = list(keep_dir.glob("*.ptx"))
            ensure(len(files) == 1, "Expected one retained part 0 PTX file")
            (folder / P0_PTX).write_text(ptx_sha256(files[0]) + "\n")


def verify_part_zero(prev_sp, folder, gpu_out):
    # The split wrapper adds a header search path and defines SP_LIST. Its device
    # code can change without changing the standalone IR or any kernel names.
    saved = pins["text"](prev_sp / "p0.gpu.sha256")
    ensure(re.fullmatch(r"[0-9a-f]{64}\n?", saved), "Invalid part 0 digest. Rebuild the split.")
    ensure(gpu_out.is_file() and gpu_out.stat().st_size, "Missing part 0 device IR")
    current = normalized_gpu_sha256(gpu_out)
    ensure(current == saved.strip(), "Part 0 device IR changed. Rebuild the split.")
    (folder / "p0.gpu.sha256").write_text(current + "\n")


def run(cmd, cwd, log):
    with log.open("wb") as stream:
        r = sp.run(cmd, cwd=cwd, stdout=stream, stderr=sp.STDOUT)
    ensure(r.returncode == 0, f"{cmd[0]} returned {r.returncode}. See {log}")


@contextmanager
def compiler(cmd, cwd, log, env=None):
    """Stop only the compiler session that this invocation starts."""
    with log.open("wb") as stream:
        proc = sp.Popen(cmd, cwd=cwd, env=env, start_new_session=True, stdout=stream, stderr=sp.STDOUT)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                proc.wait()


# Older slots could contain a live prefix even when the registration list was complete.
FULL_IR = "af3.complete.gpu.sha256"
FULL_PTX = "af3.complete.ptx.sha256"
P0_PTX = "p0.ptx.sha256"


def prepared_digest(path):
    text = pins["text"](path) if path.is_file() and not path.is_symlink() else ""
    ensure(
        re.fullmatch(r"[0-9a-f]{64}\n?", text),
        "Reference split lacks a complete device digest. Rebuild it with --prepare-host-only.",
    )
    return text.strip()


def publish_complete(folder, digests):
    # The standalone IR stamp still commits the slot only after a successful link and audit.
    gpu, ptx = digests
    (folder / FULL_PTX).write_text(ptx + "\n")
    (folder / FULL_IR).write_text(gpu + "\n")


def optional_flags(version):
    # Older nvcc rejects unknown diagnostic numbers and parses -Ofc as a numeric -O.
    # Some releases accept -Ofc without listing it in --help.
    match = re.search(r"\brelease (\d+)\.(\d+)\b", version)
    release = tuple(map(int, match.groups())) if match else (0, 0)
    diagnostics = ["-diag-suppress", "20279"] if release >= (12, 8) else []
    ptx = ["-Ofc=max"] if release >= (12, 5) else []
    return diagnostics, ptx


@contextmanager
def device_outputs(work, flags, source, log, ptx_flags):
    """Wait for the writer. Stable sizes can hide the last buffer of compiler outputs."""
    with tempfile.TemporaryDirectory(dir=log.parent) as tmp:
        keep = Path(tmp).resolve()
        stub, gpu, ptx = keep / "device.stub.c", keep / "device.gpu", keep / "device.ptx"
        ensure("," not in str(keep), "Comma in compiler option path")
        cmd = [
            *flags, "--keep", "--keep-dir", str(keep), "--ptx", *ptx_flags,
            "-Xcicc", f"--stub_file_name,{stub},--gen_device_file_name,{gpu}",
            str(source), "-o", str(ptx),
        ]
        with compiler(cmd, work, log) as proc:
            ensure(proc.wait() == 0, f"Device front end failed. See {log}")
            # A wrapper that exits ahead of its worker cannot certify the files.
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise ValueError(f"Device front end left a running process. See {log}")
        for path in (stub, gpu, ptx):
            ensure(path.is_file() and not path.is_symlink() and path.stat().st_size,
                   f"Missing or empty {path.name}. See {log}")
        yield stub, gpu, ptx


def frontend(work, flags, folder):
    """Registration discovery only. The live device file must never issue a reuse key."""
    fe = folder / "fe"
    fe.mkdir()
    cmd = [*flags, "--keep", "--keep-dir", str(fe), "-c", "src/af3.cu", "-o", str(fe / "x.o")]
    stub = fe / "af3.cudafe1.stub.c"
    gpu = fe / "af3.cudafe1.gpu"
    prev = None
    same = 0
    with compiler(cmd, work, folder / "fe.log") as proc:
        while proc.poll() is None:
            if stub.is_file() and gpu.is_file():
                sizes = (stub.stat().st_size, gpu.stat().st_size)
                same = same + 1 if sizes == prev and min(sizes) > 0 else 0
                prev = sizes
                if same == 4:
                    # Both files can pause while cicc is still writing launch wrappers.
                    # Buffered-tail recovery needs at least one complete registration.
                    data = stub.read_bytes()
                    first = data.find(b"__cudaRegisterEntry(")
                    if first >= 0 and data.find(b";", first) >= 0:
                        break
            try:
                proc.wait(timeout=1)
            except sp.TimeoutExpired:
                pass
        ensure(proc.poll() in (None, 0), "Front end failed. See " + str(folder / "fe.log"))
        shutil.copyfile(stub, folder / "stub.c")
    pins["registered"](folder / "stub.c")


def complete_names(stub):
    """Only the fast inventory path may reconstruct missing registrations."""
    ready, recovered = pins["entries"](stub)
    text = pins["text"](stub)
    # A variable registration and the binary callback can follow the last kernel.
    tail = text[text.rfind("__cudaRegisterEntry("):]
    ensure(
        not recovered and re.search(r"\b__cudaRegisterBinary\s*\([^;{}]+\)\s*;\s*}", tail),
        f"Incomplete registration stub {stub}",
    )
    return {name for _, _, name in ready}


def complete_frontend(work, flags, folder, ptx_flags):
    with device_outputs(work, flags, "src/af3.cu", folder / "fe.log", ptx_flags) as (stub, gpu, ptx):
        names = complete_names(stub)
        shutil.copyfile(stub, folder / "stub.c")
        return (normalized_gpu_sha256(gpu), ptx_sha256(ptx)), names


def scan(folder, i, probe=False):
    raw = folder / (f"p{i}.cubin" if probe else f"p{i}.raw.o")
    refs = set()
    seen = set()
    count = 0
    current = None
    with (
        (folder / f"p{i}.sasserr").open("wb") as log,
        sp.Popen(["cuobjdump", "-sass", str(raw)], stdout=sp.PIPE, stderr=log) as proc,
    ):
        for line in proc.stdout:
            # Cheap single-byte misses avoid full substring searches on most SASS lines.
            if line.find(b":") >= 0 and line.find(b"Function :") >= 0:
                current = line.split()[2].rstrip(b":").decode()
                seen.add(current)
                count += 1
            # sm_90a can read __constant__ data directly from bank 3.
            # Pin these readers too so host updates reach the same module.
            if line.find(b"[") >= 0 and (line.find(b"c[0x4]") >= 0 or line.find(b"c[0x3]") >= 0):
                ensure(current, "Unattributed device-global reference")
                refs.add(current)
        ensure(proc.wait() == 0 and count > 0, f"Failed disassembly scan of part {i}")
    # Other entries in the image can hide a missing template in the count.
    owners = pins["names"](folder / f"part{i}.syms")
    missing = owners - seen
    if missing:
        image = "discovery image" if probe else "object disassembly"
        raise ValueError(f"Incomplete {image} for part {i}. Missing assigned name {min(missing)}")
    report = [f"#functions {count}", pins["owner_tag"](owners), *sorted(refs)]
    (folder / f"p{i}.gl").write_text("\n".join(report) + "\n")
    return refs & owners


def compile_and_scan(pool, rebuild, sides, compile_part, read_part, *, submitted=None):
    """Use spare compiler slots for required reads of completed objects."""
    builds, reads = {}, {}
    try:
        for i in rebuild:
            job = pool.submit(compile_part, i) if submitted is None else submitted[i]
            builds[job] = i
        # Unchanged sides on a retry still need a fresh scan.
        for i in sides:
            if i not in rebuild:
                reads[i] = pool.submit(read_part, i)
        for job in as_completed(builds):
            if job.exception() is not None:
                break
            i = builds[job]
            if i in sides:
                reads[i] = pool.submit(read_part, i)
        # Report compiler failures first, then scan failures, both in part order.
        for job in builds:
            job.result()
        return [reads[i].result() for i in sides]
    except BaseException:
        # Like Executor.map, cancel queued tasks. The caller joins running jobs.
        for job in builds:
            job.cancel()
        for job in reads.values():
            job.cancel()
        raise


def checked_overlap(collect, folder, previous, n, compile_part, build_extra, workers, audit_front):
    """Compile with the old assignments while independently producing new ones."""
    old = previous / ".sp" / "stub.c"
    stub = folder / "stub.c"
    keep = pins["names"](previous / ".sp-pin")
    assign(old, folder, n, keep)
    stop = threading.Event()
    started = time.monotonic()

    def validate():
        # Keep this slot until queued compilers know whether the old layout is usable.
        try:
            collect()
            current = pins["preflight"](previous, stub, True)
            with tempfile.TemporaryDirectory(dir=folder, prefix="validate-") as path:
                expected = Path(path)
                assign(stub, expected, n, current)
                # Provisional objects use current sources. Allow registration changes
                # only outside both assignments and with byte-identical compiler inputs.
                _, _, old_assigned, known, _ = pins["inventory"](previous)
                changed = known ^ pins["registered"](stub)
                same = changed.isdisjoint(old_assigned)
                for i in range(n + 1):
                    for suffix in ("inc", "syms"):
                        name = f"part{i}.{suffix}"
                        if (expected / name).read_bytes() != (folder / name).read_bytes():
                            same = False
                    if changed and not changed.isdisjoint(pins["names"](expected / f"part{i}.syms")):
                        same = False
                if same and changed:
                    print(f"{len(changed)} registration changes outside template assignments", flush=True)
            if not same:
                stop.set()
            return current, same
        except BaseException:
            stop.set()
            raise

    def auxiliary():
        try:
            build_extra()
        except BaseException:
            stop.set()
            raise

    # Only the caller waits for futures. A serial worker validates the old layout
    # first and leaves all compilation of parts to the regular path.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = []
        try:
            front = pool.submit(validate)
            pair = pool.submit(auxiliary)
            if workers > 1:
                for i in range(n + 1):
                    parts.append(pool.submit(compile_part, i, stop))
            current, same = front.result()
            pair.result()
            elapsed = time.monotonic() - started
            if same:
                print(
                    f"Overlapped inventory verified after {elapsed:.1f} s, {2 * (n + 1)} files match",
                    flush=True,
                )
                if not parts:
                    return current, None
                ensure(not stop.is_set(), "Stopped provisional build")
                # If the front end ran last, surface any build error before starting reads.
                if all(part.done() for part in parts):
                    for part in parts:
                        part.result()
                try:
                    audit_front(current)
                except Exception:
                    # Preserve part failures ahead of any front audit error.
                    for part in parts:
                        part.result()
                    raise
                # Only now do the provisional producers own the accepted assignment.
                return current, compile_and_scan(
                    pool, range(n + 1), range(1, n + 1), compile_part,
                    lambda i: scan(folder, i), submitted=parts,
                )
            print(f"Assignment changed after {elapsed:.1f} s, discarding provisional objects", flush=True)
        except BaseException:
            for part in parts:
                part.cancel()
            raise
        finally:
            stop.set()
    # Workers have exited. Move only files from this fresh invocation out of the link directory.
    retired = folder / "discarded"
    retired.mkdir()
    for i in range(n + 1):
        for suffix in ("raw.o", "log", "csv"):
            old_file = folder / f"p{i}.{suffix}"
            if old_file.exists():
                old_file.rename(retired / old_file.name)
    return current, None


def split_build(
    src, root, previous, n, overlap=False, *, jobs=None, nvcc_threads=0, split_compile=4,
    discover=False, pin_hints=None, family_seed=None, prepare_host_only=False,
):
    ensure(not discover or previous is None, "Discovery is only for cold splits")
    ensure(pin_hints is None or (previous is None and not discover), "Pin hints need a separate cold split")
    hints = pins["names"](pin_hints) if pin_hints is not None else None
    families = None
    if family_seed is not None:
        ensure(previous is None and not discover and hints is None, "Family hints need a separate cold split")
        hints, families = family_hints(family_seed)
    workers = n + 3 if jobs is None else min(jobs, n + 3)
    ensure(workers >= 1, "Use at least one worker")
    ensure(nvcc_threads >= 0 and split_compile >= 0, "CUDA compiler thread counts cannot be negative")
    if previous is None:
        ensure(shutil.which("g++"), "Put g++ on PATH for a cold split")
    nvcc = shutil.which("nvcc")
    ensure(
        nvcc and shutil.which("cuobjdump") and shutil.which("objcopy"),
        "Put the CUDA toolkit and binutils on PATH",
    )
    ensure(
        not any(os.environ.get(k) for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")),
        "Clear implicit nvcc flags first",
    )
    nvcc = Path(nvcc).resolve()
    target = ["-gencode", "arch=compute_90a,code=sm_90a"]
    base = [
        str(nvcc),
        "-O1",
        "-std=c++17",
        "--threads",
        str(nvcc_threads),
        *target,
        "--split-compile",
        str(split_compile),
        "--default-stream",
        "per-thread",
        "--use_fast_math",
        "-I" + str(nvcc.parent.parent / "extras/CUPTI/include"),
    ]
    flags = base.copy()
    if "--static-global-template-stub" in sp.check_output([nvcc, "--help"], text=True):
        flags.append("-static-global-template-stub=false")
    diagnostics, ptx_flags = optional_flags(sp.check_output([nvcc, "--version"], text=True))
    flags += diagnostics
    source_count = prepare(src, root, previous)
    # A previous slot already supplied the host object. Keep small cold builds serial here.
    if source_count is not None and workers < 3:
        print(build_host(root, source_count), flush=True)
        source_count = None
    start = time.monotonic()
    work = root / "af3"
    folder = root / ".sp"
    folder.mkdir()
    wrapper = folder / "af3_sp.cu"
    wrapper.write_text(f'#include "{root}/af3/src/af3.cu"\n#include SP_LIST\n')
    pair = folder / "fp8pair.o"
    ids = range(n + 1)

    def compile_part(i, stop=None, *, probe=False):
        out = folder / "discovery" if probe else folder
        inc = out / f"part{i}.inc"
        keep_dir = (folder / "p0keep") if (i == 0 and not probe) else None
        if keep_dir is not None:
            shutil.rmtree(keep_dir, ignore_errors=True)
            keep_dir.mkdir()
        cmd = [
            *flags,
            *(["--keep", "--keep-dir", str(keep_dir)] if keep_dir is not None else []),
            "--time",
            str(out / f"p{i}.csv"),
            "-I" + str(work / "src"),
            f'-DSP_LIST="{inc}"',
            "--cubin" if probe else "-c",
            str(wrapper),
            "-o",
            str(out / (f"p{i}.cubin" if probe else f"p{i}.raw.o")),
        ]
        log = out / f"p{i}.log"
        if stop is None:
            run(cmd, work, log)
        else:
            if stop.is_set():
                return
            with compiler(cmd, work, log) as proc:
                while proc.poll() is None:
                    if stop.wait(0.1):
                        return
                ensure(proc.returncode == 0, f"Part {i} failed. See {log}")
        if keep_dir is not None:
            save_part_zero(keep_dir, folder, prepare_host_only=prepare_host_only)
            shutil.rmtree(keep_dir, ignore_errors=True)
        print("Probed part" if probe else "Compiled part", i, flush=True)

    def build_extra():
        run([*base, "-c", "src/fp8pair.cu", "-o", str(pair)], work, folder / "fp8.log")

    print(f"Using {n} side parts, at most {workers} jobs, --threads {nvcc_threads} --split-compile {split_compile}", flush=True)
    full_digests = None

    def collect():
        nonlocal full_digests
        if prepare_host_only:
            full_digests, _ = complete_frontend(work, flags, folder, ptx_flags)
        else:
            frontend(work, flags, folder)

    def audit_front(keep):
        (root / ".sp-pin").write_text("".join(k + "\n" for k in sorted(keep)))
        pins["audit"](root, "front")

    adopted = None
    if overlap:
        ensure(previous is not None, "Overlap needs a previous complete split")
        keep, adopted = checked_overlap(
            collect, folder, previous, n, compile_part, build_extra, workers, audit_front,
        )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            front = pool.submit(collect)
            extra = pool.submit(build_extra)
            host = pool.submit(build_host, root, source_count) if source_count is not None else None
            front.result()
            print(f"Front end {time.monotonic() - start:.1f} s", flush=True)
            keep = pins["preflight"](previous, folder / "stub.c", True) if previous else (hints or set())
            extra.result()
            if host is not None:
                print(host.result(), flush=True)

    # Use device images only to suggest initial pins. Never link them.
    # The ordinary object builds, scans and validation below are mandatory.
    if discover:
        probes = folder / "discovery"
        probes.mkdir()
        assign(folder / "stub.c", probes, n, keep)
        sides = range(1, n + 1)
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                keep.update(*compile_and_scan(
                    pool, sides, sides, lambda i: compile_part(i, probe=True),
                    lambda i: scan(probes, i, probe=True),
                ))
        finally:
            for i in sides:
                (probes / f"p{i}.cubin").unlink(missing_ok=True)
        (probes / "pins").write_text("".join(k + "\n" for k in sorted(keep)))
        print("Device-only discovery found", len(keep), "pins", flush=True)

    def layout(i):
        return tuple(
            hashlib.sha256((folder / f"part{i}.{ext}").read_bytes()).digest()
            for ext in ("inc", "syms")
        )

    # The staged source, wrapper and flags stay fixed within this invocation.
    # On a retry, only reuse clean side parts with identical generated inputs.
    clean = {}
    producer = {i: 1 for i in ids}
    for attempt in range(1, 4):
        if attempt == 1 and adopted is not None:
            results = adopted
        else:
            assign(folder / "stub.c", folder, n, keep, families if attempt == 1 else None)
            if hints is not None and attempt == 1:
                # Freeze actual main ownership for retries, dropping stale hints.
                keep = pins["names"](folder / "part0.syms")
                if families is None:
                    print("Using", len(keep), "of", len(hints), "pin hints", flush=True)
                else:
                    print(len(keep & hints), "matching pins and", len(keep - hints), "family predictions", flush=True)
            audit_front(keep)
            rebuild = [i for i in ids if i not in clean or layout(i) != clean[i]]
            if attempt > 1:
                print(f"Recompiling {len(rebuild)} of {len(ids)} parts", flush=True)
                for i in rebuild:
                    for ext in ("csv", "log"):
                        (folder / f"p{i}.{ext}").rename(folder / f"pass{producer[i]}.p{i}.{ext}")
                    producer[i] = attempt
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = compile_and_scan(pool, rebuild, range(1, n + 1), compile_part, lambda i: scan(folder, i))
        new = set().union(*results)
        (folder / "newpin").write_text("".join(k + "\n" for k in sorted(new)))
        if not new:
            break
        ensure(attempt < 3, "Device-global ownership did not settle")
        keep.update(new)
        print("Repeating with", len(new), "more kernels assigned to the main module.", flush=True)
        clean = {i: layout(i) for i, refs in enumerate(results, 1) if not refs}
    objects = [folder / f"p{i}.o" for i in ids]
    shutil.copyfile(folder / "p0.raw.o", objects[0])
    for i in range(1, n + 1):
        obj = folder / f"p{i}.raw.o"
        loc = folder / f"p{i}.loc"
        syms = sp.check_output(["nm", str(obj)], text=True).splitlines()
        local = [v[2] for s in syms if len(v := s.split()) >= 3 and v[1] in set("TDBRSGC")]
        ensure(local, f"No strong symbols in part {i}")
        loc.write_text("".join(t + "\n" for t in local))
        sp.run(["objcopy", "--localize-symbols=" + str(loc), obj, objects[i]], check=True)
    target_file = root / "cf-af3-sp"
    cmd = [
        str(nvcc),
        *target,
        *objects,
        pair,
        root / stage["HOST"],
        "-lcublas",
        "-lcublasLt",
        "-ldl",
        "-o",
        target_file,
    ]
    run(cmd, work, folder / "link.log")
    pins["audit"](root, "final")
    if prepare_host_only:
        # Publish the new marker only after the final part-zero compile and the link succeeded.
        ensure(full_digests and (folder / "p0.gpu.sha256").is_file() and (folder / P0_PTX).is_file(),
               "Missing prepared device metadata")
        complete_names(folder / "p0.stub.c")
        publish_complete(folder, full_digests)
    print(f"Built {target_file} in {time.monotonic() - start:.1f} s. No GPU execution.")


def host_only_build(src, root, previous, *, nvcc_threads=0, split_compile=4):
    """Relink only when both checked views match their prepared IR and PTX."""
    ensure(previous is not None, "--host-only requires --previous")
    prev_full_sha = prepared_digest(previous / ".sp" / FULL_IR)
    prev_ptx = prepared_digest(previous / ".sp" / FULL_PTX)
    prev_p0_ptx = prepared_digest(previous / ".sp" / P0_PTX)
    nvcc = shutil.which("nvcc")
    ensure(nvcc and shutil.which("objcopy"), "Put the CUDA toolkit and binutils on PATH")
    ensure(
        not any(os.environ.get(k) for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")),
        "Clear implicit nvcc flags first",
    )
    nvcc = Path(nvcc).resolve()
    pins["audit"](previous, "final")
    prev_sp, owners, _, _, _ = pins["inventory"](previous)
    n = len(owners) - 1
    prev_p0_stub = prev_sp / "p0.stub.c"
    ensure(
        prev_p0_stub.is_file() and (prev_sp / "p0.gpu.sha256").is_file(),
        "Missing part 0 metadata. Rebuild with --prepare-host-only.",
    )
    target = ["-gencode", "arch=compute_90a,code=sm_90a"]
    diagnostics, ptx_flags = optional_flags(sp.check_output([nvcc, "--version"], text=True))
    base_nvcc = [
        str(nvcc),
        "-O1",
        "-std=c++17",
        *target,
        "--default-stream",
        "per-thread",
        "--use_fast_math",
        "-I" + str(nvcc.parent.parent / "extras/CUPTI/include"),
        *diagnostics,
    ]

    prepare(src, root, previous)
    start = time.monotonic()
    work = root / "af3"
    folder = root / ".sp"
    folder.mkdir()

    # Reject standalone changes before copying side objects or extracting the fatbin.
    flags = [*base_nvcc]
    if "--static-global-template-stub" in sp.check_output([nvcc, "--help"], text=True):
        flags.append("-static-global-template-stub=false")
    t_fe0 = time.monotonic()
    parallel = ["--threads", str(nvcc_threads), "--split-compile", str(split_compile)]
    digests, names = complete_frontend(work, flags + parallel, folder, ptx_flags)
    t_fe = time.monotonic() - t_fe0

    ensure(digests, "Missing fresh standalone device digest")
    cur_full_sha, cur_ptx = digests
    ensure(
        cur_full_sha == prev_full_sha,
        f"Device IR changed ({prev_full_sha[:12]} -> {cur_full_sha[:12]}); run a full split or warp-quick.py instead",
    )
    ensure(cur_ptx == prev_ptx, "Device PTX changed. Rebuild the split.")
    ensure(
        names == complete_names(prev_sp / "stub.c"),
        "Registered kernel set changed; run a full split build instead of --host-only",
    )

    hr = folder / "host_relink"
    hr.mkdir()

    # Copy split metadata and side objects from the verified previous split (fp8pair.o is rebuilt fresh).
    shutil.copyfile(previous / ".sp-pin", root / ".sp-pin")
    for name in ("p0.stub.c", "newpin"):
        shutil.copyfile(prev_sp / name, folder / name)
    for i in range(n + 1):
        for ext in ("inc", "syms"):
            shutil.copyfile(prev_sp / f"part{i}.{ext}", folder / f"part{i}.{ext}")
        if i > 0:
            shutil.copyfile(prev_sp / f"p{i}.o", folder / f"p{i}.o")
            shutil.copyfile(prev_sp / f"p{i}.gl", folder / f"p{i}.gl")

    # Extract cached .nv_fatbin from previous p0.o without modifying previous/.sp/p0.o.
    fatbin_raw = hr / "p0.fatbin"
    discard_obj = hr / "p0.discard.o"
    sp.run(
        ["objcopy", "--dump-section", f".nv_fatbin={fatbin_raw}", str(prev_sp / "p0.o"), str(discard_obj)],
        check=True,
    )
    discard_obj.unlink(missing_ok=True)
    fatbin_c = hr / "p0.fatbin.c"
    fatbin_c.write_text(
        '#include "fatbinary_section.h"\n'
        '__asm__(\n'
        '".section .nv_fatbin,\\"a\\"\\n"\n'
        '".balign 8\\n"\n'
        '"fatbinData:\\n"\n'
        f'".incbin \\"{fatbin_raw}\\"\\n"\n'
        '".text\\n"\n'
        ');\n'
        '#ifdef __cplusplus\nextern "C" {\n#endif\n'
        'extern const unsigned long long fatbinData[];\n'
        'static const __fatBinC_Wrapper_t __fatDeviceText __attribute__ ((aligned (8))) '
        '__attribute__ ((section (".nvFatBinSegment"))) = { 0x466243b1, 1, fatbinData, 0 };\n'
        '#ifdef __cplusplus\n}\n#endif\n'
    )

    wrapper = folder / "af3_sp.cu"
    wrapper.write_text(f'#include "{root}/af3/src/af3.cu"\n#include SP_LIST\n')
    p0_flags = [*flags, "-I" + str(work / "src"), f'-DSP_LIST="{folder / "part0.inc"}"']

    p0_obj = folder / "p0.o"
    keep_tmp = hr / "tmp"
    keep_tmp.mkdir()
    try:
        dry = sp.run(
            [*p0_flags, "--keep", "--keep-dir", str(keep_tmp), "--dryrun", "-c", str(wrapper), "-o", str(p0_obj)],
            cwd=work, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, check=True,
        )
        dry_cmds = [ln[3:].strip() for ln in dry.stdout.splitlines() if ln.startswith("#$ ")]
        env_exports = {}
        pre_host = cudafe_host = gxx_cmd = None
        for c in dry_cmds:
            if "=" in c and not c.startswith(("gcc", "g++", "cudafe++", "nvcc", '"')):
                k, v = c.split("=", 1)
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                    env_exports[k] = v.strip('"')
            elif pre_host is None and (" -E " in c) and ("cpp4.ii" in c):
                pre_host = c
            elif cudafe_host is None and c.startswith("cudafe++ ") and ("cpp4.ii" in c):
                cudafe_host = c
            elif (" -c " in c) and (str(p0_obj) in c):
                gxx_cmd = c
        ensure(
            pre_host and cudafe_host and gxx_cmd,
            "Failed to parse nvcc --dryrun host commands",
        )

        stub_c = hr / "af3_sp.cudafe1.stub.c"
        cudafe_host = re.sub(r'--stub_file_name\s+"[^"]+"', f'--stub_file_name "{stub_c}"', cudafe_host)
        ensure(str(stub_c) in cudafe_host, "Failed to redirect host stub")
        run_env = dict(os.environ)
        run_env.update(env_exports)

        def run_stage(label, cmd_str):
            t0 = time.monotonic()
            r = sp.run(["bash", "-lc", cmd_str], cwd=work, env=run_env, stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
            (folder / f"host_{label}.log").write_text(r.stdout)
            if r.returncode != 0:
                tail = "\n".join(r.stdout.splitlines()[-20:])
                ensure(False, f"Host-only {label} failed (rc={r.returncode}). See {folder / f'host_{label}.log'}\n{tail}")
            return time.monotonic() - t0

        def run_host_pass():
            run_stage("pre_host", pre_host)
            run_stage("cudafe_host", cudafe_host)

        # Also verify the wrapper view. Split-only code exclusive to a side part remains out of scope.
        t_fe0 = time.monotonic()
        # Host preprocessing and the wrapper check read the same staged source
        # but write to separate keep directories. Join before touching either stub.
        with ExitStack() as stack:
            with ThreadPoolExecutor(max_workers=1) as pool:
                host = pool.submit(run_host_pass)
                # The saved PTX comes from the object build, which did not use -Ofc=max.
                try:
                    outputs = device_outputs(work, p0_flags + parallel, wrapper, folder / "host_cicc.log", [])
                    dev_stub, gpu_out, ptx = stack.enter_context(outputs)
                except Exception:
                    host.result()  # Preserve host errors first if both passes fail.
                    raise
                host.result()
            t_fe += time.monotonic() - t_fe0
            ensure(
                complete_names(dev_stub) == complete_names(prev_p0_stub),
                "Part 0 registered kernel set changed; run a full split build instead of --host-only",
            )
            ensure(ptx_sha256(ptx) == prev_p0_ptx, "Part 0 PTX changed. Rebuild the split.")
            verify_part_zero(prev_sp, folder, gpu_out)
            stub_txt = dev_stub.read_text()

        # Splice the cached .nv_fatbin wrapper into the verified stub and compile host C++ only.
        stub_txt = re.sub(r'#include\s+"[^"]*fatbin\.c"', f'#include "{fatbin_c}"', stub_txt)
        if str(fatbin_c) not in stub_txt:
            stub_txt = f'#include "{fatbin_c}"\n' + stub_txt
        stub_c.write_text(stub_txt)

        # Rebuild fp8pair.o fresh from staged sources in parallel with host g++ so host/device
        # edits in fp8pair.cu or its included headers (including #ifndef __CUDA_ARCH__) never go stale.
        def build_fp8pair():
            run([*base_nvcc, "-c", "src/fp8pair.cu", "-o", str(folder / "fp8pair.o")], work, folder / "fp8.log")

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_fp8 = pool.submit(build_fp8pair)
            f_gxx = pool.submit(run_stage, "gxx", gxx_cmd)
            f_fp8.result()
            t_gxx = f_gxx.result()
    finally:
        shutil.rmtree(keep_tmp, ignore_errors=True)
    objects = [folder / f"p{i}.o" for i in range(n + 1)]
    target_file = root / "cf-af3-sp"
    t_link0 = time.monotonic()
    run(
        [
            str(nvcc),
            *target,
            *objects,
            folder / "fp8pair.o",
            root / stage["HOST"],
            "-lcublas",
            "-lcublasLt",
            "-ldl",
            "-o",
            target_file,
        ],
        work,
        folder / "link.log",
    )
    t_link = time.monotonic() - t_link0
    pins["audit"](root, "final")
    (folder / P0_PTX).write_text(prev_p0_ptx + "\n")
    publish_complete(folder, digests)
    print(
        f"Host-only built {target_file} in {time.monotonic() - start:.1f} s "
        f"(front-end {t_fe:.1f}s, g++ {t_gxx:.1f}s, link {t_link:.1f}s; "
        f"unpartitioned device IR SHA256 {cur_full_sha[:12]} verified). No GPU execution.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", type=Path, help="Verify assignment files and scan reports in an existing split"
    )
    parser.add_argument("--src", type=Path, help="Root of a trusted source tree")
    parser.add_argument("--slot", type=Path, help="New directory for all build artifacts")
    parser.add_argument("--previous", type=Path, help="Previously checked split on this host")
    parser.add_argument("--parts", type=int, default=10, help="Number of side units in the layout (default 10)")
    parser.add_argument("--jobs", type=int, help="Concurrent build tasks, including the front end, fp8pair and cold host compile (default parts + 3)")
    parser.add_argument("--nvcc-threads", type=int, default=0, help="Pass --threads to nvcc (default 0)")
    parser.add_argument("--split-compile", type=int, default=4, help="Pass --split-compile to nvcc (default 4)")
    parser.add_argument(
        "--overlap-front-end",
        action="store_true",
        help="Compile using a previous assignment while regenerating and comparing every assignment file",
    )
    parser.add_argument(
        "--prepare-host-only",
        action="store_true",
        help="Save device IR and PTX digests for later --host-only reuse",
    )
    parser.add_argument(
        "--host-only",
        action="store_true",
        help="Reuse device fatbins from --previous after comparing registrations, device IR and PTX",
    )
    cold = parser.add_mutually_exclusive_group()
    cold.add_argument(
        "--pin-hints", type=Path, help="Cold builds only. Seed ownership with a text file of template names",
    )
    cold.add_argument(
        "--family-hints", type=Path, help="Cold builds only. Predict main ownership from a prior split's family hints",
    )
    cold.add_argument(
        "--discover-pins", action="store_true",
        help="Cold builds only. Scan device images before compiling the objects for linking",
    )
    args = parser.parse_args()
    if (args.discover_pins or args.pin_hints or args.family_hints) and (args.previous or args.replay):
        parser.error("--discover-pins, --pin-hints and --family-hints are only for cold splits")
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be positive")
    if min(args.nvcc_threads, args.split_compile) < 0:
        parser.error("--nvcc-threads and --split-compile must be nonnegative")
    if args.overlap_front_end and not args.previous:
        parser.error("--overlap-front-end requires --previous")
    if args.prepare_host_only and (args.host_only or args.replay):
        parser.error("--prepare-host-only is for a split build, not --host-only or --replay")
    if args.host_only and not args.previous:
        parser.error("--host-only requires --previous")
    if args.host_only and (args.overlap_front_end or args.discover_pins or args.pin_hints or args.family_hints or args.replay):
        parser.error("--host-only cannot be combined with --overlap-front-end, --discover-pins, --pin-hints, --family-hints, or --replay")
    if args.replay:
        if args.src or args.slot or args.previous:
            parser.error("--replay is a separate read-only check")
        replay(args.replay)
        return
    if not (args.src and args.slot and 1 <= args.parts <= 64):
        parser.error("Use --src and --slot, with 1 to 64 parts")
    root = args.slot.parent.resolve(strict=True) / args.slot.name
    prev = args.previous.resolve(strict=True) if args.previous else None
    if args.host_only:
        host_only_build(args.src, root, prev, nvcc_threads=args.nvcc_threads, split_compile=args.split_compile)
        return
    split_build(
        args.src, root, prev, args.parts, args.overlap_front_end,
        jobs=args.jobs, nvcc_threads=args.nvcc_threads, split_compile=args.split_compile,
        prepare_host_only=args.prepare_host_only,
        discover=args.discover_pins, pin_hints=args.pin_hints, family_seed=args.family_hints,
    )


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (ValueError, OSError, sp.SubprocessError) as exc:
        sys.exit(f"Split stopped. {exc}")
