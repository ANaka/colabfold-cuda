#!/usr/bin/env python3
"""Export a checked split's kernel-family assignments, for cold builds on nearby revisions."""
import argparse
import contextlib
import json
from pathlib import Path
import re
import runpy
import subprocess as sp
import sys

split = runpy.run_path(str(Path(__file__).resolve().with_name("warp-split.py")))
pins = split["pins"]
ensure = pins["ensure"]


def export(root):
    with contextlib.redirect_stdout(sys.stderr):
        split["replay"](root)
    folder, owners, templates, _, _ = pins["inventory"](root)
    positive = pins["preflight"](root, folder / "stub.c", True)
    names = sorted(templates)
    text = sp.run(["c++filt", "--no-strip-underscore"], input="\n".join(names) + "\n", capture_output=True, text=True, check=True).stdout
    demangled = text.splitlines()
    ensure(len(demangled) == len(names), "Demangler count differs")
    families = {}
    for key, label in zip(names, demangled):
        match = re.fullmatch(r"void ((?:\w+::)*\w+)<.*>\(.*\)", label)
        ensure(match, "Unexpected template name " + label)
        families[key] = match[1]
    main = {families[k] for k in owners[0]}
    side = set(families.values()) - main
    mixed = {k for k in templates - owners[0] if families[k] in main}
    seed = dict(positive=sorted(positive), family=sorted(side), mixed=sorted(mixed))
    split["validate_family"](seed)
    return seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="Write stdout to a file and pass it to warp-split.py --family-hints on a nearby revision.")
    parser.add_argument("slot", type=Path, help="Completed local split to replay before exporting")
    args = parser.parse_args()
    try:
        print(json.dumps(export(args.slot), separators=(",", ":")))
    except (ValueError, OSError, sp.SubprocessError) as exc:
        sys.exit(f"Family export failed. {exc}")
