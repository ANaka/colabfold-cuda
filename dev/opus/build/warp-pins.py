#!/usr/bin/env python3
"""Read-only preflight and pin review for Fable-style CUDA splits."""

import argparse
from contextlib import redirect_stdout
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import runpy
import shutil
import subprocess as sp
import sys
import tempfile


def ensure(b, text):
    if not b:
        raise ValueError(text)


def text(path):
    ensure(path.is_file() and not path.is_symlink(), f"Missing or symlinked input {path}")
    return path.read_text(errors="replace")


def names(path):
    lines = text(path).split()
    ensure(all(re.fullmatch(r"_Z[A-Za-z_0-9]+", s) for s in lines), f"Invalid symbol list {path}")
    return set(lines)


def entries(p):
    """Match the registration list to the launch wrappers, including any buffered tail."""
    # Recheck the file on every call. Only the parse of identical text is reusable.
    data = text(p)
    # Keep at most the previous and current stub. Avoid retaining very large keys.
    parse = _parse_entries if len(data) <= 8 * 1024**2 and data.isascii() else _parse_entries.__wrapped__
    ready, recovered = parse(data)
    return list(ready), list(recovered)


@lru_cache(maxsize=2)
def _parse_entries(data):
    marker = "__cudaRegisterEntry("
    ready = re.findall(
        r"__cudaRegisterEntry\(\w+, \(\(void \( \*\)\(([^;\n]*?)\)\)([^;\n]*?)\), (_Z\w+), \(?-?\d+\)?\);",
        data,
    )
    count = data.count(marker)
    ensure(ready and len(ready) <= count <= len(ready) + 1, "Unsupported registration list")
    if len(ready) < count:
        ensure(data.find(";", data.rfind(marker)) < 0, "Malformed registration")
    names = {name for _, _, name in ready}
    ensure(len(names) == len(ready), "Duplicate kernel registration")

    # The front end can retain several registrations in its last output buffer.
    # Prototypes may pass a grid constant by reference. Use the launch cast, which
    # carries the original by-value type, and check every available registration.
    end = data.index(marker)

    def matches(prefix, suffix):
        # Skip to the literal, then let the original regex check the word boundary.
        pattern = re.compile(r"\b" + re.escape(prefix) + suffix)
        pos = 0
        while (pos := data.find(prefix, pos, end)) >= 0:
            if match := pattern.match(data, pos, end):
                yield match.groups()
                pos = match.end()
            else:
                pos += 1

    declared = {name for (name,) in matches("__device_stub_", r"(_Z\w+)\(")}
    ensure(names <= declared, "Registration missing its device stub")
    if names == declared:
        return tuple(ready), ()

    prototypes = dict(matches("void __device_stub_", r"(_Z\w+)\(([^;{}]*)\);"))
    ensure(set(prototypes) == declared, "Incomplete kernel prototype list")

    ignored = re.compile(r"[\s&]")

    @lru_cache(maxsize=256)
    def same_args(args, prototype):
        # A repeated prototype may take a reference to a by-value argument.
        return ignored.sub("", args) == ignored.sub("", prototype)

    launch = re.compile(r"__cudaLaunch\(\(\(char \*\)\(\(void \( \*\)\(([^;\n]*?)\)\)([^;\n]*?)\)\)(?:, \d+U)?\);")
    wrappers = matches("void __device_stub_", r"(_Z\w+)\([^;{}]*\)\s*\{([^{}]*)\}")
    order = []
    for name, body in wrappers:
        # CUDA 13.2 emits __cudaLaunch(pointer) without the trailing unsigned argument.
        cast = launch.findall(body)
        ensure(len(cast) == 1, "Unsupported kernel launch cast in " + name)
        args, prototype = cast[0][0], prototypes[name]
        ensure(
            args == prototype or same_args(args, prototype),
            "Launch and prototype disagree for " + name,
        )
        order.append((*cast[0], name))
    ensure(
        len(order) == len(declared) == data.count("__cudaLaunch(", 0, end)
        and {k for _, _, k in order} == declared,
        "Incomplete kernel wrapper list",
    )
    order.reverse()
    ensure(order[: len(ready)] == ready, "Registration prefix disagrees with launch wrappers")
    return tuple(ready), tuple(order[len(ready) :])


def registered(p):
    ready, recovered = entries(p)
    return {name for _, _, name in ready + recovered}


def inventory(root):
    folder = root / ".sp"
    parts = sorted(folder.glob("part*.syms"))
    count = len(parts) - 1
    ensure(
        0 < count <= 256 and {p.name for p in parts} == {f"part{k}.syms" for k in range(count + 1)},
        "Missing split parts",
    )
    owned = [names(folder / f"part{k}.syms") for k in range(count + 1)]
    templates = set.union(*owned)
    ensure(len(templates) == sum(map(len, owned)), "Template assigned to multiple parts")
    allregs = registered(folder / "stub.c")
    ensure(templates <= allregs, "Part symbols disagree with front-end registrations")
    pins = names(root / ".sp-pin")
    ensure(pins & templates == owned[0], "Main object does not contain exactly the active pins")
    return folder, owned, templates, allregs, pins


def preflight(root, stub, include):
    folder, owners, templates, known, pins = inventory(root)
    ensure(not text(folder / "newpin").strip(), "The reference split has unresolved pins")
    ensure(
        (root / "cf-af3-sp").is_file() and (root / "cf-af3-sp").stat().st_size > 0,
        "Reference split is incomplete",
    )
    current = registered(stub)
    safe_previously = templates - owners[0]
    _, tail = entries(folder / "stub.c")
    unassigned = {k for _, _, k in tail} - templates
    extra = (current - (known - unassigned)) - pins
    print(
        f"{len(current)} registrations. {len(pins)} old pins. {len(safe_previously & current)} previous side entries. {len(extra)} new names to pin conservatively.",
        file=sys.stderr,
    )
    print(
        "New non-template names are harmless. Keep the final scan for changed kernels with the same name.",
        file=sys.stderr,
    )
    return (extra | pins) if include else extra


def owner_tag(kernels):
    data = "\n".join(sorted(kernels)).encode("ascii")
    return "#owners-sha256 " + hashlib.sha256(data).hexdigest()


def audit(root, stage):
    folder, owners, templates, current, pins = inventory(root)
    parts = len(owners) - 1
    if stage == "final":
        ensure(not text(folder / "newpin").strip(), "Unresolved pins")
        ensure(not list(folder.glob("*.glfail")), "At least one device-global scan failed")
        tagged = 0
        for i, kernels in enumerate(owners):
            obj = folder / f"p{i}.o"
            ensure(obj.is_file() and obj.stat().st_size > 0, f"Missing object {i}")
            if i:
                gl = text(folder / f"p{i}.gl").splitlines()
                size = re.fullmatch(r"#functions (\d+)", gl[0]) if gl else None
                ensure(size and int(size[1]) >= len(kernels), f"Bad disassembly inventory {i}")
                tags = [line for line in gl[1:] if line.startswith("#")]
                if tags:
                    ensure(tags == [owner_tag(kernels)], f"Scan assignment mismatch in part {i}")
                    tagged += 1
                ensure(not kernels.intersection(gl), f"Live reference outside main in {i}")
        ensure(tagged in (0, parts), "Mixed legacy and tagged split scans")
        if not tagged:
            print("Legacy scans lack assignment digests.", file=sys.stderr)
        binary = root / "cf-af3-sp"
        ensure(
            binary.is_file() and not binary.is_symlink() and binary.stat().st_size > 0, "Missing executable"
        )
        digest = hashlib.sha256()
        with binary.open("rb") as stream:
            while block := stream.read(256 * 1024):
                digest.update(block)
        print("SHA256", digest.hexdigest(), binary.name)
    print(
        f"{stage} checked {len(current)} front-end names, {len(templates)} template assignments, {len(owners[0])} live pins in {len(pins)} list entries, {parts} side parts"
    )
    return folder, owners[0], pins


def review_references(scratch, active, jobs):
    raw = scratch / "p0.raw.o"
    if jobs > 1:
        try:
            ensure(raw.stat().st_size >= 2 * 1024**2, "small object")
            reader = runpy.run_path(str(Path(__file__).resolve().with_name("warp-indexed.py")))
            refs = reader["scan_main"](raw, active, jobs)
            ensure(isinstance(refs, set) and refs <= active, "unexpected main owners")
        except (OSError, ValueError, sp.SubprocessError) as e:
            print(f"Indexed review unavailable ({e}). Retrying with cuobjdump.", file=sys.stderr)
        else:
            print(f"Indexed main review with {jobs} readers.", file=sys.stderr)
            return refs
    scan = runpy.run_path(str(Path(__file__).resolve().with_name("warp-split.py")))["scan"]
    try:
        return scan(scratch, 0)
    except IndexError as e:
        raise ValueError("Malformed main disassembly") from e


def review_main(root, output, jobs=1):
    """Inspect a trusted, completed slot. Never change its pins or scan reports."""
    with redirect_stdout(sys.stderr):
        folder, active, pins = audit(root, "final")
    obj = folder / "p0.o"
    ensure(not folder.is_symlink() and not obj.is_symlink(), "Symlinked main object or folder")
    direct = set()
    if active:
        # The existing scanner writes its reports next to its inputs. Use a private
        # copy of the final object, even if a raw object remains in the slot.
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            shutil.copyfile(obj, scratch / "p0.raw.o")
            (scratch / "part0.syms").write_text("".join(k + "\n" for k in sorted(active)))
            direct = review_references(scratch, active, jobs)
    candidates = active - direct
    noun = "pin" if len(candidates) == 1 else "pins"
    print(
        f"{len(candidates)} main {noun} without a direct marker. Hints only. "
        "Keep the side scans and re-pin retry enabled.",
        file=sys.stderr,
    )
    if output == "report":
        report = {
            "active": len(active),
            "direct": len(direct),
            "unmatched": len(pins - active),
            "no_direct_marker": sorted(candidates),
        }
        print(json.dumps(report))
    else:
        for name in sorted(pins - candidates):
            print(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Previous complete split when seeding or the split to inspect"
    )
    parser.add_argument(
        "--stub", type=Path, help="New stub.c from front end. Print additional names, one per line."
    )
    parser.add_argument(
        "--include-existing", action="store_true", help="Include all previous pins with the new names"
    )
    parser.add_argument(
        "--stage",
        choices=["front", "final"],
        help="Check the assignment or the completed scan and print a summary.",
    )
    parser.add_argument(
        "--review-main", choices=["report", "hints"],
        help="Audit a completed split. Print JSON about main pins lacking a direct device-global "
        "marker or print candidate --pin-hints including unmatched names. Save stdout separately "
        "and check for success. A valid list can be empty.",
    )
    parser.add_argument(
        "--review-jobs", type=int, choices=range(1, 5),
        help="Readers for --review-main (default 1). With spare CPU and RAM, try parallel "
        "nvdisasm on large single-image sm_90a objects. Falls back to cuobjdump.",
    )
    a = parser.parse_args()
    if a.review_jobs is not None and not a.review_main:
        parser.error("--review-jobs requires --review-main")
    if sum(map(bool, (a.stub, a.stage, a.review_main))) != 1 or (a.include_existing and not a.stub):
        parser.error("Choose one of --stub, --stage and --review-main. --include-existing needs --stub.")
    try:
        if a.review_main:
            review_main(a.root, a.review_main, a.review_jobs or 1)
        elif a.stage:
            audit(a.root, a.stage)
        else:
            for name in sorted(preflight(a.root, a.stub, a.include_existing)):
                print(name)
    except (OSError, ValueError) as e:
        print("Split check failed.", e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
